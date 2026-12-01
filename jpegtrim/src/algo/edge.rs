//! Edge map (Sobel + Canny) used by the quality score on very smooth images:
//! the PSNR is then measured only around edges, where artifacts show first.

/// 3x3 Sobel derivatives with replicated borders (16-bit results).
fn sobel(px: &[u8], w: usize, h: usize) -> (Vec<i16>, Vec<i16>) {
    let at = |x: isize, y: isize| -> i32 {
        let xx = x.clamp(0, w as isize - 1) as usize;
        let yy = y.clamp(0, h as isize - 1) as usize;
        px[yy * w + xx] as i32
    };
    let mut dx = vec![0i16; w * h];
    let mut dy = vec![0i16; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let gx = (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1))
                - (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1));
            let gy = (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1))
                - (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1));
            let i = y as usize * w + x as usize;
            dx[i] = gx as i16;
            dy[i] = gy as i16;
        }
    }
    (dx, dy)
}

/// Suppress non-maximal gradients and track connected strong edges.
fn canny_cv(dx: &[i16], dy: &[i16], w: usize, h: usize, low: f64, high: f64, l2: bool) -> Vec<u8> {
    let (mut lo_t, mut hi_t) = (low, high);
    if lo_t > hi_t {
        std::mem::swap(&mut lo_t, &mut hi_t);
    }
    if l2 {
        lo_t = lo_t.min(32767.0);
        hi_t = hi_t.min(32767.0);
        if lo_t > 0.0 {
            lo_t *= lo_t;
        }
        if hi_t > 0.0 {
            hi_t *= hi_t;
        }
    }
    let low = lo_t.floor() as i32;
    let high = hi_t.floor() as i32;
    let w2 = w + 2;
    // magnitudes with a zero frame
    let mut mag = vec![0i32; w2 * (h + 2)];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (a, b) = (dx[i] as i32, dy[i] as i32);
            mag[(y + 1) * w2 + x + 1] = if l2 { a * a + b * b } else { a.abs() + b.abs() };
        }
    }
    const TG22: i32 = 13573;
    let mut map = vec![1u8; w2 * (h + 2)];
    let mut stack: Vec<usize> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let idx = (y + 1) * w2 + x + 1;
            let m = mag[idx];
            if m <= low {
                continue;
            }
            let i = y * w + x;
            let (xs, ys) = (dx[i], dy[i]);
            let xa = (xs as i32).abs();
            let ya = (ys as i32).abs() << 15;
            let tg22x = xa * TG22;
            let keep = if ya < tg22x {
                m > mag[idx - 1] && m >= mag[idx + 1]
            } else {
                let tg67x = tg22x + (xa << 16);
                if ya > tg67x {
                    m > mag[idx - w2] && m >= mag[idx + w2]
                } else {
                    let s: isize = if (xs ^ ys) < 0 { -1 } else { 1 };
                    m > mag[(idx as isize - w2 as isize - s) as usize]
                        && m > mag[(idx as isize + w2 as isize + s) as usize]
                }
            };
            if keep {
                if m > high {
                    map[idx] = 2;
                    stack.push(idx);
                } else {
                    map[idx] = 0;
                }
            }
        }
    }
    let nb = [w2 + 1, w2, w2 - 1, 1];
    while let Some(m) = stack.pop() {
        for &o in &nb {
            for q in [m - o, m + o] {
                if map[q] == 0 {
                    map[q] = 2;
                    stack.push(q);
                }
            }
        }
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            if map[(y + 1) * w2 + x + 1] == 2 {
                dst[y * w + x] = 255;
            }
        }
    }
    dst
}

/// Rounded 3-by-3 box average with reflected edges.
fn blur3(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    let refl = |i: isize, n: usize| -> usize {
        if n == 1 {
            0
        } else if i < 0 {
            (-i) as usize
        } else if i as usize >= n {
            2 * (n - 1) - i as usize
        } else {
            i as usize
        }
    };
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let rows = [refl(y as isize - 1, h), y, refl(y as isize + 1, h)];
        for x in 0..w {
            let cols = [refl(x as isize - 1, w), x, refl(x as isize + 1, w)];
            let mut s = 0u32;
            for &r in &rows {
                for &c in &cols {
                    s += px[r * w + c] as u32;
                }
            }
            out[y * w + x] = (((s + 4) * 932068) >> 23) as u8;
        }
    }
    out
}

pub fn edge_mask(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    let blurred = blur3(px, w, h);
    let (dx, dy) = sobel(&blurred, w, h);
    canny_cv(&dx, &dy, w, h, 12.0, 30.0, true)
}
