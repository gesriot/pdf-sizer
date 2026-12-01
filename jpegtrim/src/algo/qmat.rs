//! Quantization matrix synthesis from an "MQF" (quality factor on the IJG scale).

/// IJG Annex K luminance table (natural order).
pub const STD_LUMA: [i32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// IJG Annex K chrominance table (natural order).
pub const STD_CHROMA: [i32; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Weight of the original table versus the scaled standard table
/// (a smooth-step of the normalized MQF).
pub fn weight(mqf: f64, min_mqf: f64, max_mqf: f64, nqm: bool) -> f64 {
    if !nqm || max_mqf <= min_mqf {
        return 0.5;
    }
    let t = (mqf - min_mqf) / (max_mqf - min_mqf);
    let a = if 0.5 < t {
        let s = (1.0 - t) * 2.0;
        1.0 - ((s * 3.5 - 8.5) * s + 7.0) * s * 0.25
    } else {
        let s = t + t;
        ((s * 3.5 - 8.5) * s + 7.0) * s * 0.25
    };
    if !(0.0..=1.0).contains(&a) { 0.5 } else { a }
}

#[inline]
fn round_half_away(v: f64) -> i32 {
    let r = (v.abs() + 0.5) as i32;
    if v < 0.0 { -r } else { r }
}

/// Build a quantization matrix for quality `mqf`.
pub fn calc_quant_mat(qorig: &[i32; 64], std: &[i32; 64], mqf: f64, alpha: f64) -> [i32; 64] {
    if !(0.0..=100.0).contains(&mqf) {
        return *qorig;
    }
    let m = if mqf == 0.0 { 1.0 } else { mqf };
    let scale = if m >= 50.0 {
        (200.0 - m) - m
    } else {
        5000.0 / m
    };
    let mut q = [0i32; 64];
    for i in 0..64 {
        let v = qorig[i] as f64 * alpha + std[i] as f64 * (1.0 - alpha) * (scale / 100.0);
        q[i] = round_half_away(v).max(qorig[i]);
    }
    for i in 0..64 {
        let o = qorig[i] as f64;
        if (q[i] as f64) <= o * 2.0 {
            let d = o / 0.9;
            if d < q[i] as f64 {
                q[i] = d as i32;
            }
        }
    }
    q
}

pub fn round_div(c: i32, q: i32) -> i32 {
    round_half_away(c as f64 / q as f64)
}
