//! Perceptual re-quantization ("JPEGtrim" core).
//!
//! Pipeline (per image):
//!  1. dequantize the source coefficients, reconstruct the luma plane;
//!  2. split luma into adaptive tiles; for every tile search the lowest
//!     quality factor (MQF) whose perceptual score stays above threshold;
//!  3. derive the image MQF (max over tiles), a smoothed per-block MQF map
//!     and a chroma MQF boosted by the image's colour saturation;
//!  4. synthesize new quantization tables and re-quantize the coefficients
//!     (luma blocks with a lower local MQF get extra zeroing).

pub mod edge;
pub mod idct;
pub mod mqf;
pub mod qmat;
pub mod saturation;
pub mod score;

use crate::jpeg::planes::Plane;
use crate::jpeg::{Block, JpegImage};
use mqf::MqfLogic;
use qmat::{STD_CHROMA, STD_LUMA, calc_quant_mat, round_div, weight};

const TOLERANCE: f64 = 0.05;
const MAX_ITER: usize = 15;
const LMC: i32 = 2;

/// Per-component working data.
struct CompData {
    /// dequantized coefficients (`coef * Qorig`, 16-bit), logical blocks only
    deq: Vec<[i16; 64]>,
    bw: usize,
    bh: usize,
    min_iq: i32,
    plane: Plane,
}

fn dequantize(img: &JpegImage, ci: usize) -> CompData {
    let c = &img.components[ci];
    let q = img.qtables[c.tq].expect("qtable");
    let (bw, bh) = (c.width_in_blocks, c.height_in_blocks);
    let mut deq = Vec::with_capacity(bw * bh);
    let mut min_iq: i32 = 0;
    for by in 0..bh {
        for bx in 0..bw {
            let b = c.block(bx, by);
            let mut o = [0i16; 64];
            for i in 0..64 {
                let v = (b[i] as i32).wrapping_mul(q[i] as i32) as i16;
                o[i] = v;
                if v != 0 {
                    let a = (v as i32).abs();
                    if min_iq == 0 || a < min_iq.abs() {
                        min_iq = a;
                    }
                }
            }
            deq.push(o);
        }
    }
    // pixel plane via the evaluation IDCT
    let (w, h) = (c.width_px, c.height_px);
    let mut data = vec![0u8; w * h];
    let mut px = [0u8; 64];
    for by in 0..bh {
        for bx in 0..bw {
            idct::idct(&deq[by * bw + bx], &mut px);
            for y in 0..8 {
                let yy = by * 8 + y;
                if yy >= h {
                    break;
                }
                for x in 0..8 {
                    let xx = bx * 8 + x;
                    if xx >= w {
                        break;
                    }
                    data[yy * w + xx] = px[y * 8 + x];
                }
            }
        }
    }
    CompData {
        deq,
        bw,
        bh,
        min_iq,
        plane: Plane {
            width: w,
            height: h,
            data,
        },
    }
}

struct TileCtx {
    thr: f64,
    stp: bool,
    gradient: Option<f64>,
    classified: bool,
}

/// Synthetic-content score of a tile (histogram sparsity/peakiness and the
/// share of perfectly flat gradients). Values above 0.6 indicate graphics.
fn synthetic(px: &[u8], stride: usize, w: usize, h: usize) -> f64 {
    let mut hist = [0u32; 256];
    for y in 0..h {
        for x in 0..w {
            hist[px[y * stride + x] as usize] += 1;
        }
    }
    let total: u32 = hist.iter().sum();
    let mut sum2 = 0u32;
    let mut n2 = 0u32;
    let mut maxc = 0u32;
    let mut minc = 0x0fff_ffffu32;
    for &c in &hist {
        if 1 < c {
            sum2 += c;
            n2 += 1;
        }
        maxc = maxc.max(c);
        minc = minc.min(c);
    }
    let t = if n2 != 0 {
        sum2 / n2 + (sum2 % n2 != 0) as u32
    } else {
        minc
    };
    let below = hist.iter().filter(|&&c| c < t).count() as i32;
    let above = 256 - below;
    // local gradient: max abs difference to the 4 neighbours (interior)
    let (gw, gh) = (w - 2, h - 2);
    let mut n0 = 0i32;
    let mut n5 = 0i32;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let c = px[y * stride + x] as i32;
            let d = (c - px[(y + 1) * stride + x] as i32).abs();
            let u = (c - px[(y - 1) * stride + x] as i32).abs();
            let r = (c - px[y * stride + x + 1] as i32).abs();
            let l = (c - px[y * stride + x - 1] as i32).abs();
            let g = d.max(u).max(r).max(l);
            if g == 0 {
                n0 += 1;
            }
            if g <= 5 {
                n5 += 1;
            }
        }
    }
    let _ = (gw, gh);
    let scale = total as f64 * 0.00390625;
    let r3 = if n5 != 0 { n0 as f64 / n5 as f64 } else { 0.0 };
    let mut x1 = below as f64 / above as f64 - 1.5;
    if x1 < 0.0 {
        x1 = 0.0;
    }
    let mut x5 = maxc as f64 / scale - 20.0;
    let mut x3 = r3 - 0.5;
    if x3 < 0.0 {
        x3 = 0.0;
    }
    if x5 < 0.0 {
        x5 = 0.0;
    }
    if 0.5 < x3 {
        x3 = 0.5;
    }
    if 60.0 < x5 {
        x5 = 60.0;
    }
    x3 += x3;
    x5 /= 60.0;
    if 40.0 < x1 {
        x1 = 40.0;
    }
    x1 /= 40.0;
    x1 += x5;
    x1 + x3
}

/// Gradient (banding) measure of a tile: steps between flat neighbouring 8x8 blocks.
fn gradient(px: &[u8], stride: usize, w: usize, h: usize) -> f64 {
    let bw = w / 8;
    let bh = h / 8;
    let n = bw * bh;
    let mut mn = vec![0u8; n];
    let mut mx = vec![0u8; n];
    let mut range = vec![0i32; n];
    let mut contrast = vec![0f64; n];
    for by in 0..bh {
        for bx in 0..bw {
            let (mut lo, mut hi) = (255u8, 0u8);
            for y in 0..8 {
                for x in 0..8 {
                    let v = px[(by * 8 + y) * stride + bx * 8 + x];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            let k = by * bw + bx;
            mn[k] = lo;
            mx[k] = hi;
            range[k] = hi as i32 - lo as i32;
            contrast[k] = (range[k] as f64 + 0.0001) / ((lo as i32 + hi as i32) as f64 + 0.0001);
        }
    }
    let step = |k: usize, j: usize| -> i32 {
        let a = (mn[k] as i32 - mx[j] as i32).abs();
        let b = (mx[k] as i32 - mn[j] as i32).abs();
        if a > b { a } else { b }
    };
    let mut maxd = 0.0f64;
    let mut sum = 0.0f64;
    for r in 0..bh.saturating_sub(1) {
        for c in 0..bw.saturating_sub(1) {
            let k = r * bw + c;
            if !(contrast[k] < 0.02) {
                continue;
            }
            let mut d = 0.0f64;
            if contrast[k + bw] < 0.02 {
                let m = step(k, k + bw);
                if m > range[k] {
                    d = 0.75;
                    if m >= range[k] * 2 + 10 {
                        d = 0.0;
                    }
                }
            }
            if contrast[k + 1] < 0.02 {
                let m = step(k, k + 1);
                if range[k] < m && m < range[k] * 2 + 10 {
                    d += 0.75;
                    if 1.0 <= d {
                        d = 1.0;
                    }
                }
            }
            if maxd < d {
                maxd = d;
            }
            sum += d;
        }
    }
    let cnt = ((bw as i32 - 1) * (bh as i32 - 1)) as f64;
    let mut v = maxd * 0.3 - 0.25;
    v += sum / cnt * 3.0;
    if 1.0 < v {
        v = 1.0;
    }
    if v < 0.0 {
        v = 0.0;
    }
    v
}

struct Tile {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

fn tile_size(pw: usize, ph: usize) -> usize {
    let (mx, mn) = (pw.max(ph) as f64, pw.min(ph) as f64);
    let mut s = mx / 5.0;
    if mn * 0.25 <= s {
        s = mn * 0.25;
    }
    let s = (s * 0.125).floor() * 8.0;
    (s as i32).clamp(32, 256) as usize
}

fn layout_tiles(im_w: usize, im_h: usize, tile: usize) -> (Vec<Tile>, usize, usize) {
    let wt = (im_w as f64 / tile as f64).ceil() as usize;
    let ht = (im_h as f64 / tile as f64).ceil() as usize;
    let mut v = Vec::new();
    for mi in 0..wt {
        let x = mi * tile;
        let mut w = tile;
        if im_w < x + tile {
            w = w.min((im_w - x) & !7);
        }
        for ni in 0..ht {
            let y = ni * tile;
            let mut h = tile;
            if im_h < y + tile {
                h = h.min((im_h - y) & !7);
            }
            if w != 0 && h != 0 {
                v.push(Tile { x, y, w, h });
            }
        }
    }
    (v, wt, ht)
}

pub fn optimize(img: &JpegImage, threshold: f64) -> Option<JpegImage> {
    // Container offsets must be resolved against the original byte stream in
    // the file pipeline before a caller can requantize the primary image.
    if !img.trailer.is_empty()
        || img
            .segments
            .iter()
            .any(|s| s.marker == 0xe2 && s.data.starts_with(b"MPF\0"))
    {
        return None;
    }
    let ncomp = img.components.len();
    if ncomp != 1 && ncomp != 3 {
        return None;
    }
    if img.width < 32 || img.height < 32 {
        return None;
    }

    let comps: Vec<CompData> = (0..ncomp).map(|ci| dequantize(img, ci)).collect();
    let luma = &comps[0];
    let qorig: Vec<[i32; 64]> = img
        .components
        .iter()
        .map(|c| {
            let t = img.qtables[c.tq].unwrap();
            std::array::from_fn(|i| t[i] as i32)
        })
        .collect();

    // A source with coarse quantization is
    // left alone unless its finest luma step is < 7 and a chroma step is < 11.
    {
        let m: [i32; 3] =
            std::array::from_fn(|c| comps.get(c).map_or(0, |d| d.min_iq as i16 as i32));
        if !(m[0] < 7 && (m[1] < 11 || m[2] < 11)) {
            return None;
        }
    }

    // ---- tiles
    let im_w = luma.plane.width;
    let im_h = luma.plane.height;
    let tile = tile_size(luma.bw * 8, luma.bh * 8);
    let (tiles, wt, ht) = layout_tiles(im_w, im_h, tile);

    // original 4x4 MAD map (image coordinates / 4)
    let mad_w = im_w.div_ceil(4);
    let mad_h = im_h.div_ceil(4);
    let mut mad = vec![0f32; mad_w * mad_h];
    for t in &tiles {
        for r in 0..t.h / 4 {
            for c in 0..t.w / 4 {
                let off = (t.y + r * 4) * im_w + t.x + c * 4;
                mad[(t.y / 4 + r) * mad_w + t.x / 4 + c] =
                    score::mad_orig4(&luma.plane.data[off..], im_w);
            }
        }
    }

    // smoothness (share of very flat 64x64 regions), from the MAD map
    let smooth_v = smoothness(&luma.plane.data, im_w, im_h, &mad, mad_w);

    // edge map for very smooth images
    let edges = if smooth_v > 0.6 {
        Some(edge::edge_mask(&luma.plane.data, im_w, im_h))
    } else {
        None
    };

    // saturation
    let sat_m = if ncomp == 3 {
        saturation::saturation_measure(&luma.plane, &comps[1].plane, &comps[2].plane, LMC)
    } else {
        0.0
    };

    let thr = threshold;
    // per-tile contexts: synthetic-content classifier raises the threshold and
    // marks tiles for the stricter (sub-block) PSNR ("STP")
    let stp_thr = {
        let mut v = (im_w as f64 * im_h as f64) / 750000.0;
        v *= v;
        if 5.0 <= v {
            v = 5.0;
        }
        if v <= 0.05 {
            v = 0.05;
        }
        v * 0.1
    };
    let mut tctx: Vec<TileCtx> = tiles
        .iter()
        .map(|t| {
            let classified = t.w.min(t.h) >= 32;
            let mut c = TileCtx {
                thr,
                stp: false,
                gradient: None,
                classified,
            };
            if classified {
                let v = synthetic(&luma.plane.data[t.y * im_w + t.x..], im_w, t.w, t.h);
                let mut pen = 0.0;
                if 0.6 < v {
                    let v = if 2.0 <= v { 2.0 } else { v };
                    let d = (v - 0.6) / 1.4;
                    pen = d * 0.2 * d;
                }
                let t2 = pen + thr;
                c.thr = if t2 <= 0.9 { t2 } else { 0.9 };
                c.stp = !(v < stp_thr || v == stp_thr);
            }
            c
        })
        .collect();
    if smooth_v > 0.1 {
        for (t, c) in tiles.iter().zip(tctx.iter_mut()) {
            if !c.classified {
                continue;
            }
            let g = gradient(&luma.plane.data[t.y * im_w + t.x..], im_w, t.w, t.h);
            c.gradient = Some(g);
            if g > 0.2 {
                c.stp = true;
                let mut add = (0.5 * g) * (0.5 * g);
                if add <= 0.0 {
                    add = 0.0;
                }
                if 0.15 <= add {
                    add = 0.15;
                }
                let v = add + c.thr;
                c.thr = if 0.9 <= v { 0.9 } else { v };
            }
        }
    }
    // unclassified (small) tiles inherit the STP flag of the previous tile
    let mut cur_stp = false;
    for c in tctx.iter_mut() {
        if c.classified {
            cur_stp = c.stp;
        } else {
            c.stp = cur_stp;
        }
    }
    let mut mq = MqfLogic::new(luma.min_iq.min(10000), wt, ht, MAX_ITER);
    let mut image_mqf = 0.0f64;
    let mut recon = vec![0u8; tile * tile];
    let mut px = [0u8; 64];
    for (ti, t) in tiles.iter().enumerate() {
        let tc = &tctx[ti];
        if t.w * t.h <= 64 {
            continue;
        }
        let n = t.y / tile;
        let m = t.x / tile;
        if m != 0 || n != 0 {
            mq.set_tile(m, n);
        }
        mq.set_min_max();
        let mut evals = 0usize;
        let mut mqf;
        let mut iter = 0usize;
        loop {
            if iter >= MAX_ITER {
                mqf = mq.cur;
                break;
            }
            mqf = mq.cur;
            let visited = mq.visited(mqf, iter);
            let s = if !visited {
                evals += 1;
                let a = weight(mqf, mq.qmin, mq.qmax, true);
                let q = calc_quant_mat(&qorig[0], &STD_LUMA, mqf, a);
                // requantize + reconstruct the tile
                let (bx0, by0) = (t.x / 8, t.y / 8);
                for by in 0..t.h / 8 {
                    for bx in 0..t.w / 8 {
                        let src = &luma.deq[(by0 + by) * luma.bw + bx0 + bx];
                        let mut b = [0i16; 64];
                        for i in 0..64 {
                            let v = round_div(src[i] as i32, q[i]);
                            b[i] = (v.wrapping_mul(q[i])) as i16;
                        }
                        idct::idct(&b, &mut px);
                        for y in 0..8 {
                            let o = (by * 8 + y) * t.w + bx * 8;
                            recon[o..o + 8].copy_from_slice(&px[y * 8..y * 8 + 8]);
                        }
                    }
                }
                let mad_ref = &mad;
                let getter = move |r: usize, c: usize| mad_ref[(t.y / 4 + r) * mad_w + t.x / 4 + c];
                let inp = score::TileScoreInput {
                    orig: &luma.plane.data[t.y * im_w + t.x..],
                    orig_stride: im_w,
                    recon: &recon[..t.w * t.h],
                    w: t.w,
                    h: t.h,
                    orig_mad: &getter,
                    stp: tc.stp,
                    gradient: tc.gradient,
                    edge: edges.as_ref().map(|e| &e[t.y * im_w + t.x..]),
                    edge_stride: im_w,
                };
                score::score(&inp)
            } else {
                -1.0
            };
            let fin = mq.update(s, tc.thr, TOLERANCE, iter, &mut mqf);
            if fin {
                break;
            }
            iter += 1;
        }
        mq.adapt(m, n, evals, mqf);
        mq.cur = mqf;
        mq.grid[n][m] = mqf;
        if image_mqf < mqf {
            image_mqf = mqf;
        }
    }
    mq.handle_last_row_col();
    mq.smooth(image_mqf);

    // ---- final tables
    let qmin = mq.qmin;
    let qmax = mq.qmax;
    let ntables = if ncomp >= 3 {
        if img.components[1].tq != img.components[2].tq {
            3
        } else {
            2
        }
    } else {
        1
    };
    let mut qnew: Vec<[i32; 64]> = Vec::new();
    for k in 0..ntables {
        let mut m = image_mqf;
        if k != 0 {
            let a = if sat_m < 0.15 {
                0.0
            } else if LMC == 2 {
                sat_m * 0.5
            } else {
                sat_m
            };
            m = image_mqf + (qmax - image_mqf) * a;
        }
        let al = weight(m, qmin, qmax, true);
        let std = if k == 0 { &STD_LUMA } else { &STD_CHROMA };
        qnew.push(calc_quant_mat(&qorig[k.min(ncomp - 1)], std, m, al));
    }

    // local luma tables per distinct smoothed MQF
    let mut locals: Vec<(f64, [i32; 64])> = Vec::new();
    for row in &mq.smooth {
        for &v in row {
            if !locals.iter().any(|(k, _)| *k == v) {
                let al = weight(v, qmin, qmax, true);
                locals.push((v, calc_quant_mat(&qorig[0], &STD_LUMA, v, al)));
            }
        }
    }

    // ---- output image
    let mut out = img.clone();
    // normalize sampling factors
    let gh = out.components.iter().fold(0, |g, c| gcd(g, c.h));
    let gv = out.components.iter().fold(0, |g, c| gcd(g, c.v));
    for c in &mut out.components {
        c.h /= gh;
        c.v /= gv;
    }
    out.qtables = [None; 4];
    for (k, t) in qnew.iter().enumerate() {
        let mut u = [0u16; 64];
        for i in 0..64 {
            u[i] = t[i].clamp(1, 32767) as u16;
        }
        out.qtables[k] = Some(u);
    }
    for (ci, c) in out.components.iter_mut().enumerate() {
        c.tq = if ci == 0 {
            0
        } else if ntables == 3 {
            ci
        } else {
            1
        };
    }
    out.setup_geometry();
    for ci in 0..ncomp {
        let cd = &comps[ci];
        let tq = out.components[ci].tq;
        let q = &qnew[tq];
        for by in 0..cd.bh {
            for bx in 0..cd.bw {
                let src = &cd.deq[by * cd.bw + bx];
                let mut b: Block = [0; 64];
                let local = if ci == 0 {
                    let bm = mq.smooth[(by * 8) / tile][(bx * 8) / tile];
                    if bm != image_mqf {
                        locals.iter().find(|(k, _)| *k == bm).map(|(_, t)| t)
                    } else {
                        None
                    }
                } else {
                    None
                };
                for i in 0..64 {
                    let c = src[i] as i32;
                    let v = match local {
                        Some(lq) if round_div(c, lq[i]) == 0 => 0,
                        _ => round_div(c, q[i]),
                    };
                    b[i] = v as i16;
                }
                *out.components[ci].block_mut(bx, by) = b;
            }
        }
    }
    Some(out)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Global smoothness: groups of 16x16 MAD cells (64x64 px); s = 1 - mean MAD
/// clamped to [0,1]; result = max*0.25 + mean over groups, remapped (x-0.25)*2.
fn smoothness(px: &[u8], w: usize, h: usize, mad: &[f32], mad_w: usize) -> f64 {
    const CELL: f64 = 4.0;
    const G: usize = 16;
    const DARK: u8 = 30;
    let mw = (w as f64 / CELL) as usize;
    let mh = (h as f64 / CELL) as usize;
    let groups = (mh / G) * (mw / G);
    let mut res = 0.0f64;
    if groups != 0 {
        let mut fmax = 0.0f32;
        let mut total = 0.0f64;
        if mh + 1 > G {
            for gr in 0..mh / G {
                let cell_row0 = gr * G;
                // skip the group row if any of its cell rows is a fully dark band
                let mut dark_band = false;
                for cr in 0..G {
                    let prow = ((cell_row0 + cr) as f64 * CELL) as usize;
                    let mut k = 0;
                    while k < 4 {
                        let row = &px[(prow + k) * w..(prow + k) * w + w];
                        if row.iter().any(|&v| v >= DARK) {
                            break;
                        }
                        k += 1;
                    }
                    if k == 4 {
                        dark_band = true;
                        break;
                    }
                }
                if dark_band {
                    continue;
                }
                let mut rsum = 0.0f64;
                let mut rmax = 0.0f32;
                if mw + 1 > G {
                    for gc in 0..mw / G {
                        let mut t = 0.0f64;
                        for r in 0..G {
                            for c in 0..G {
                                t += mad[(cell_row0 + r) * mad_w + gc * G + c] as f64;
                            }
                        }
                        let mut v = 1.0 - t / (G * G) as f64;
                        if 1.0 <= v {
                            v = 1.0;
                        }
                        if v <= 0.0 {
                            v = 0.0;
                        }
                        rsum += v;
                        if (rmax as f64) < v {
                            rmax = v as f32;
                        }
                    }
                }
                total += rsum;
                if fmax < rmax {
                    fmax = rmax;
                }
            }
        }
        res = fmax as f64 * 0.25 + total / groups as f64;
    }
    if 1.0 <= res {
        res = 1.0;
    }
    res = (res - 0.25) * 2.0;
    res.clamp(0.0, 1.0)
}
