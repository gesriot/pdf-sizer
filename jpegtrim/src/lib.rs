//! Perceptual requantization of grayscale and YCbCr JPEG image streams.

mod algo;
mod jpeg;

/// Return a smaller baseline JPEG if the original coefficients can be optimized.
pub fn optimize(bytes: &[u8], threshold: f64) -> Option<Vec<u8>> {
    let image = jpeg::decode::decode(bytes).ok()?;
    let y = image.components.first()?;
    if y.h != image.max_h
        || y.v != image.max_v
        || image
            .components
            .iter()
            .any(|c| image.qtables[c.tq].is_none_or(|q| q.contains(&0)))
    {
        return None;
    }
    if let [_, cb, cr] = image.components.as_slice() {
        if (cb.h, cb.v) != (cr.h, cr.v)
            || y.h % cb.h != 0
            || y.v % cb.v != 0
            || image.components.iter().map(|c| c.id).ne([1, 2, 3])
        {
            return None;
        }
    }
    let optimized = algo::optimize(&image, threshold)?;
    let encoded = jpeg::encode::encode(&optimized, &jpeg::encode::EncodeOptions::default());
    (encoded.len() < bytes.len()).then_some(encoded)
}
