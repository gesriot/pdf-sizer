//! Per-tile perceptual quality score.

/// Mean absolute deviation of an `n`x`n` block (recon path: double precision,
/// two interleaved accumulators per row, result rounded to f32).
pub fn mad_recon(p: &[u8], stride: usize, n: usize) -> f32 {
    let mut sum = 0.0f64;
    // the sum of bytes is exact in any order
    for y in 0..n {
        for x in 0..n {
            sum += p[y * stride + x] as f64;
        }
    }
    let mean = sum / (n * n) as f64;
    let mut acc = 0.0f64;
    for y in 0..n {
        let row = &p[y * stride..y * stride + n];
        let mut a = acc;
        let mut b = 0.0f64;
        let pairs = n / 2;
        for i in 0..pairs {
            a += (row[2 * i] as f64 - mean).abs();
            b += (row[2 * i + 1] as f64 - mean).abs();
        }
        if pairs > 0 {
            a += b;
        }
        if n % 2 == 1 {
            a += (row[n - 1] as f64 - mean).abs();
        }
        acc = a;
    }
    (acc / (n * n) as f64) as f32
}

/// MAD of a 4x4 original block (single precision, row-major sums).
pub fn mad_orig4(p: &[u8], stride: usize) -> f32 {
    let mut s = 0.0f32;
    for y in 0..4 {
        for x in 0..4 {
            s += p[y * stride + x] as f32;
        }
    }
    let m = s * 0.0625f32;
    let mut d = 0.0f32;
    for y in 0..4 {
        for x in 0..4 {
            d += (p[y * stride + x] as f32 - m).abs();
        }
    }
    d * 0.0625f32
}

pub struct TileScoreInput<'a> {
    /// original pixels (tile origin), stride `orig_stride`
    pub orig: &'a [u8],
    pub orig_stride: usize,
    /// reconstructed pixels, `w` x `h`, stride `w`
    pub recon: &'a [u8],
    pub w: usize,
    pub h: usize,
    /// original 4x4 MAD map for this tile (rows h/4, cols w/4)
    pub orig_mad: &'a dyn Fn(usize, usize) -> f32,
    pub stp: bool,
    /// Gradient context value (None if the context does not exist)
    pub gradient: Option<f64>,
    /// Edge mask at the tile origin (stride `edge_stride`), if the edge context exists
    pub edge: Option<&'a [u8]>,
    pub edge_stride: usize,
}

pub fn score(inp: &TileScoreInput) -> f64 {
    let (w, h) = (inp.w, inp.h);
    let mut diff = vec![0i16; w * h];
    // sub-block PSNRs
    let sw = w / 4;
    let sh = h / 4;
    let mut psnrs: Vec<f64> = Vec::new();
    let mut min_psnr = 100000.0f64;
    let mut total_sse = 0.0f64;
    let rows = if sh > 0 { (sh - 1 + h) / sh } else { 0 };
    let cols = if sw > 0 { (sw - 1 + w) / sw } else { 0 };
    for br in 0..rows {
        for bc in 0..cols {
            let mut sse: i32 = 0;
            for y in br * sh..(br * sh + sh) {
                for x in bc * sw..(bc * sw + sw) {
                    let d = inp.orig[y * inp.orig_stride + x] as i32 - inp.recon[y * w + x] as i32;
                    diff[y * w + x] = d as i16;
                    sse += d * d;
                }
            }
            let p = if sse == 0 {
                1000.0
            } else {
                (256.0 / ((sse as f64) / ((sh * sw) as i32 as f64)).sqrt()).log10() * 20.0
            };
            psnrs.push(p);
            if p < min_psnr {
                min_psnr = p;
            }
            total_sse += sse as f64;
        }
    }
    if total_sse == 0.0 {
        return 1.0;
    }

    // blockiness
    let f = match inp.gradient {
        Some(v) if 0.0 < v => (1.0 - v) * 0.4 + 1.1,
        _ => 1.5,
    };
    let d = |x: usize, y: usize| diff[y * w + x] as i32;
    let mut cnt = 0i32;
    if 8 < h {
        let nb = (h - 1) / 8;
        for k in 0..nb {
            let r = 8 * k + 8;
            for x in 0..w {
                let a = d(x, r);
                let b = d(x, r - 1);
                let c = d(x, r - 2);
                let e = d(x, r + 1);
                let jump = (a - b).abs();
                let nbr = (b - c).abs() + (e - a).abs();
                if (nbr as f64) * f < jump as f64 {
                    cnt += 1;
                }
            }
        }
    }
    let mut c = 7usize;
    while c + 1 < w {
        for y in 0..h {
            let p = d(c, y);
            let q = d(c + 1, y);
            let r1 = d(c - 1, y);
            let r2 = d(c + 2, y);
            let jump = (q - p).abs();
            let nbr = (p - r1).abs() + (r2 - q).abs();
            if (nbr as f64) * f < jump as f64 {
                cnt += 1;
            }
        }
        c += 8;
    }
    let denom = (((h as i32 - 1) / 8) * w as i32 + ((w as i32 - 1) / 8) * h as i32) as f64;
    let mut blk = 1.0f64;
    if denom != 0.0 {
        blk = 1.0 - cnt as f64 / denom;
    }

    // PSNR part
    let p = if let Some(mask) = inp.edge {
        if h < 3 {
            100.0
        } else {
            let mut sum = 0.0f64;
            let mut cnt = 0i32;
            for r in 1..h - 1 {
                for x in 1..w.saturating_sub(1) {
                    if mask[r * inp.edge_stride + x] != 0 {
                        cnt += 9;
                        for yy in r - 1..=r + 1 {
                            for xx in x - 1..=x + 1 {
                                let v = diff[yy * w + xx] as i32;
                                sum += (v * v) as f64;
                            }
                        }
                    }
                }
            }
            if cnt == 0 {
                100.0
            } else {
                (256.0 / (sum / cnt as f64).sqrt()).log10() * 20.0
            }
        }
    } else if inp.stp {
        let thr = {
            let t = min_psnr * 2.5;
            if 47.5 <= t { 47.5 } else { t }
        };
        if thr <= min_psnr {
            min_psnr
        } else {
            let mut n = 0i32;
            let mut s = 0.0f64;
            for &v in &psnrs {
                if v < thr {
                    n += 1;
                    s += v;
                }
            }
            (min_psnr + s / n as f64) * 0.5
        }
    } else {
        let rms = (total_sse / ((h * w) as i32 as f64)).sqrt();
        (256.0 / rms).log10() * 20.0
    };
    let pq = if 50.0 < p { 1.0 } else { p / 50.0 };

    // texture preservation
    let (lo, hi) = if pq <= 0.9 {
        (0.8f32, 1.1f32)
    } else {
        (0.6f32, 1.4f32)
    };
    let nr = h >> 2;
    let nc = w >> 2;
    let mut tex = 0i32;
    for r in 0..nr {
        for c in 0..nc {
            let vo = (inp.orig_mad)(r, c);
            let vr = mad_recon(&inp.recon[r * 4 * w + c * 4..], w, 4);
            let ratio = (vr + 0.0001f32) / (vo + 0.0001f32);
            if lo < ratio && ratio < hi {
                tex += 1;
            }
        }
    }
    pq.sqrt() * pq * blk * ((tex as f64) / ((nr * nc) as i32 as f64)).sqrt()
}
