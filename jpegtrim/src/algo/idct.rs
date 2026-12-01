//! Integer 8x8 IDCT used by the quality evaluation.
//!
//! This is the classic Chen–Wang fast IDCT (ISO/IEC 13818 reference decoder),
//! producing level-shifted samples clamped to 0..=255. The evaluation must use
//! exactly this transform so that the pixel values (and therefore the scores
//! and decisions) match bit for bit.

const W1: i32 = 2841;
const W2: i32 = 2676;
const W3: i32 = 2408;
const W5: i32 = 1609;
const W6: i32 = 1108;
const W7: i32 = 565;

#[inline]
fn clip(x: i32) -> u8 {
    (x + 128).clamp(0, 255) as u8
}

#[inline]
fn row(b: &mut [i32; 64], r: usize) {
    let o = r * 8;
    let x1 = b[o + 4] << 11;
    let x2 = b[o + 6];
    let x3 = b[o + 2];
    let x4 = b[o + 1];
    let x5 = b[o + 7];
    let x6 = b[o + 5];
    let x7 = b[o + 3];
    if (x1 | x2 | x3 | x4 | x5 | x6 | x7) == 0 {
        let v = ((b[o] << 3) as i16) as i32;
        for i in 0..8 {
            b[o + i] = v;
        }
        return;
    }
    let mut x0 = (b[o] << 11) + 128;
    let (mut x1, mut x2, mut x3, mut x4, mut x5, mut x6, mut x7) = (x1, x2, x3, x4, x5, x6, x7);
    // first stage
    let mut x8 = W7 * (x4 + x5);
    x4 = x8 + (W1 - W7) * x4;
    x5 = x8 - (W1 + W7) * x5;
    x8 = W3 * (x6 + x7);
    x6 = x8 - (W3 - W5) * x6;
    x7 = x8 - (W3 + W5) * x7;
    // second stage
    x8 = x0 + x1;
    x0 -= x1;
    x1 = W6 * (x3 + x2);
    x2 = x1 - (W2 + W6) * x2;
    x3 = x1 + (W2 - W6) * x3;
    x1 = x4 + x6;
    x4 -= x6;
    x6 = x5 + x7;
    x5 -= x7;
    // third stage
    x7 = x8 + x3;
    x8 -= x3;
    x3 = x0 + x2;
    x0 -= x2;
    x2 = (181 * (x4 + x5) + 128) >> 8;
    x4 = (181 * (x4 - x5) + 128) >> 8;
    // fourth stage (results are stored as 16-bit in the reference)
    b[o] = (((x7 + x1) >> 8) as i16) as i32;
    b[o + 1] = (((x3 + x2) >> 8) as i16) as i32;
    b[o + 2] = (((x0 + x4) >> 8) as i16) as i32;
    b[o + 3] = (((x8 + x6) >> 8) as i16) as i32;
    b[o + 4] = (((x8 - x6) >> 8) as i16) as i32;
    b[o + 5] = (((x0 - x4) >> 8) as i16) as i32;
    b[o + 6] = (((x3 - x2) >> 8) as i16) as i32;
    b[o + 7] = (((x7 - x1) >> 8) as i16) as i32;
}

#[inline]
fn col(b: &[i32; 64], c: usize, out: &mut [u8; 64]) {
    let x1 = b[32 + c] << 8;
    let x2 = b[48 + c];
    let x3 = b[16 + c];
    let x4 = b[8 + c];
    let x5 = b[56 + c];
    let x6 = b[40 + c];
    let x7 = b[24 + c];
    if (x1 | x2 | x3 | x4 | x5 | x6 | x7) == 0 {
        let v = clip((((b[c] + 32) >> 6) as i16) as i32);
        for r in 0..8 {
            out[r * 8 + c] = v;
        }
        return;
    }
    let mut x0 = (b[c] << 8) + 8192;
    let (mut x1, mut x2, mut x3, mut x4, mut x5, mut x6, mut x7) = (x1, x2, x3, x4, x5, x6, x7);
    let mut x8 = W7 * (x4 + x5) + 4;
    x4 = (x8 + (W1 - W7) * x4) >> 3;
    x5 = (x8 - (W1 + W7) * x5) >> 3;
    x8 = W3 * (x6 + x7) + 4;
    x6 = (x8 - (W3 - W5) * x6) >> 3;
    x7 = (x8 - (W3 + W5) * x7) >> 3;
    x8 = x0 + x1;
    x0 -= x1;
    x1 = W6 * (x3 + x2) + 4;
    x2 = (x1 - (W2 + W6) * x2) >> 3;
    x3 = (x1 + (W2 - W6) * x3) >> 3;
    x1 = x4 + x6;
    x4 -= x6;
    x6 = x5 + x7;
    x5 -= x7;
    x7 = x8 + x3;
    x8 -= x3;
    x3 = x0 + x2;
    x0 -= x2;
    x2 = (181 * (x4 + x5) + 128) >> 8;
    x4 = (181 * (x4 - x5) + 128) >> 8;
    out[c] = clip((x7 + x1) >> 14);
    out[8 + c] = clip((x3 + x2) >> 14);
    out[16 + c] = clip((x0 + x4) >> 14);
    out[24 + c] = clip((x8 + x6) >> 14);
    out[32 + c] = clip((x8 - x6) >> 14);
    out[40 + c] = clip((x0 - x4) >> 14);
    out[48 + c] = clip((x3 - x2) >> 14);
    out[56 + c] = clip((x7 - x1) >> 14);
}

/// IDCT of dequantized coefficients (natural order, 16-bit) to 8-bit samples.
pub fn idct(coefs: &[i16; 64], out: &mut [u8; 64]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = coefs[i] as i32;
    }
    for r in 0..8 {
        row(&mut b, r);
    }
    for c in 0..8 {
        col(&b, c, out);
    }
}
