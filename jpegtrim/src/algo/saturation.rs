//! Colour saturation measure: share of strongly saturated chroma regions.
//! A high value raises the chroma quality (lmc mode 2: by satM/2).

use crate::jpeg::planes::Plane;

const KY: f64 = f64::from_bits(0x3f70101010101027); // ~1/255
const R_CB: f64 = f64::from_bits(0xbe3487a3ea2d37cc);
const R_CR: f64 = f64::from_bits(0x3f76851c3b1fbf42);
const G_CB: f64 = f64::from_bits(0xbf561c6e14dbb7a9);
const G_CR: f64 = f64::from_bits(0xbf66f125365a07c0);
const B_CB: f64 = f64::from_bits(0x3f7c76935115d537);
const B_CR: f64 = f64::from_bits(0x3e1b5f85984ff30b);
const R_OFF: f64 = f64::from_bits(0xbfe66e95d7b2d94e);
const G_OFF: f64 = f64::from_bits(0x3fe0eeae72438d24);
const B_OFF: f64 = f64::from_bits(0xbfec5a1d2ad5571d);

const YII: f64 = 20.0;

pub fn saturation_measure(y: &Plane, cb: &Plane, cr: &Plane, lmc: i32) -> f64 {
    let (wy, hy) = (y.width, y.height);
    let (wuv, huv) = (cb.width, cb.height);
    let ds1 = if wy != wuv { 2 } else { 1 };
    let ds2 = if hy != huv { 2 } else { 1 };
    let mut flags = vec![0u8; wuv * huv];
    for j in 0..huv {
        let r0 = (j * ds2).min(hy - 1);
        let r1 = (j * ds2 + ds2 - 1).min(hy - 1);
        for i in 0..wuv {
            let c0 = (i * ds1).min(wy - 1);
            let c1 = (i * ds1 + ds1 - 1).min(wy - 1);
            let mut ymin = y.at(c1, r1) as f64;
            let a = y.at(c1, r0) as f64;
            let b = y.at(c0, r0) as f64;
            let mut t = if b <= a { b } else { a };
            let c = y.at(c0, r1) as f64;
            if c <= t {
                t = c;
            }
            if t <= ymin {
                ymin = t;
            }
            let vb = cb.at(i, j) as f64;
            let vr = cr.at(i, j) as f64;
            let r = KY * ymin + R_OFF + R_CB * vb + R_CR * vr;
            let g = KY * ymin + G_OFF + G_CB * vb + G_CR * vr;
            let bl = KY * ymin + B_OFF + B_CB * vb + B_CR * vr;
            let mut mx = if g <= r { r } else { g };
            if bl > mx {
                mx = bl;
            }
            if 1.0 <= mx {
                mx = 1.0;
            }
            let s = if mx != 0.0 {
                let mut mn = if r <= g { r } else { g };
                if bl <= mn {
                    mn = bl;
                }
                if mn <= 0.0 {
                    mn = 0.0;
                }
                (mx - mn) / mx
            } else {
                0.0
            };
            flags[j * wuv + i] = if ymin < YII {
                (0.99999 < s) as u8
            } else if s <= 0.99 {
                0
            } else {
                2
            };
        }
    }
    let mut sum: i64 = 0;
    if huv > 1 && wuv > 1 {
        for j in 0..huv / 2 {
            for i in 0..wuv / 2 {
                let a = flags[2 * j * wuv + 2 * i];
                let b = flags[2 * j * wuv + 2 * i + 1];
                let c = flags[(2 * j + 1) * wuv + 2 * i];
                let d = flags[(2 * j + 1) * wuv + 2 * i + 1];
                sum += a.min(b).min(c).min(d) as i64;
            }
        }
    }
    let n = (wuv * huv) as i32 as f64;
    let d1 = n * 0.125;
    let div = if lmc == 3 {
        let mut v = if 500000.0 <= d1 { d1 } else { 500000.0 };
        if n <= v {
            v = n;
        }
        v * 0.125
    } else {
        let mut v = 2500000.0 / n;
        if v <= 0.2 {
            v = 0.2;
        }
        if 1.0 <= v {
            v = 1.0;
        }
        v * d1
    };
    let s = sum as f64 / div;
    if 1.0 <= s { 1.0 } else { s }
}
