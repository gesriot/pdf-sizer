//! Decode simple PDF image XObjects while retaining their PDF colour semantics.
use std::{
    borrow::Cow,
    collections::HashSet,
    io::{Cursor, Read, Write},
};

use flate2::read::ZlibDecoder;
use image::{DynamicImage, GrayImage, ImageDecoder, RgbImage, codecs::jpeg::JpegDecoder};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream, dictionary};

use super::super::encode::jpeg_component_count;

fn visit_refs(
    obj: &Object,
    is_map: bool,
    maps: &mut HashSet<ObjectId>,
    draws: &mut HashSet<ObjectId>,
    others: &mut HashSet<ObjectId>,
) {
    let dict = match obj {
        Object::Dictionary(d) => d,
        Object::Stream(s) => &s.dict,
        Object::Array(items) => {
            for item in items {
                visit_refs(item, false, maps, draws, others);
            }
            return;
        }
        Object::Reference(id) => {
            others.insert(*id);
            return;
        }
        _ => return,
    };
    for (key, value) in dict.iter() {
        if is_map {
            if let Ok(id) = value.as_reference() {
                draws.insert(id);
            }
        } else if key == b"XObject" {
            if let Ok(id) = value.as_reference() {
                maps.insert(id);
            } else {
                visit_refs(value, true, maps, draws, others);
            }
        } else {
            visit_refs(value, false, maps, draws, others);
        }
    }
}

/// A form may replace a drawn image, but a thumbnail, soft mask or other image-only
/// reference must keep its image object, including when shared with page resources.
pub(super) fn drawn_images(doc: &Document) -> HashSet<ObjectId> {
    let (mut maps, mut draws, mut others) = Default::default();
    for obj in doc.objects.values() {
        visit_refs(obj, false, &mut maps, &mut draws, &mut others);
    }
    let known_maps = maps.clone();
    others.clear();
    for (id, obj) in &doc.objects {
        visit_refs(
            obj,
            known_maps.contains(id),
            &mut maps,
            &mut draws,
            &mut others,
        );
    }
    draws.retain(|id| !others.contains(id));
    draws
}

pub(super) struct Raster<'a> {
    pub pixels: DynamicImage,
    pub jpeg: Option<Cow<'a, [u8]>>,
    pub icc: bool,
}

fn paeth(left: u8, up: u8, corner: u8) -> u8 {
    let p = i32::from(left) + i32::from(up) - i32::from(corner);
    [left, up, corner]
        .into_iter()
        .min_by_key(|&v| (p - i32::from(v)).abs())
        .unwrap()
}

fn inflate(
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    predictor: i64,
) -> Option<Vec<u8>> {
    let stride = width * channels;
    let png = (10..=15).contains(&predictor);
    let row_size = stride + usize::from(png);
    let expected = row_size * height;
    let mut rows = Vec::new();
    ZlibDecoder::new(data)
        .take(expected as u64 + 1)
        .read_to_end(&mut rows)
        .ok()?;
    if rows.len() != expected {
        return None;
    }
    if predictor == 1 {
        return Some(rows);
    }
    if predictor == 2 {
        for row in rows.chunks_exact_mut(stride) {
            for i in channels..stride {
                row[i] = row[i].wrapping_add(row[i - channels]);
            }
        }
        return Some(rows);
    }
    if !png {
        return None;
    }
    let mut out = Vec::with_capacity(stride * height);
    for row in rows.chunks_exact(row_size) {
        let filter = row[0];
        for (i, &v) in row[1..].iter().enumerate() {
            let n = out.len();
            let left = if i >= channels {
                out[n - channels]
            } else {
                0u8
            };
            let up = if n >= stride { out[n - stride] } else { 0 };
            let corner = if n >= stride && i >= channels {
                out[n - stride - channels]
            } else {
                0
            };
            let delta = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                4 => paeth(left, up, corner),
                _ => return None,
            };
            out.push(v.wrapping_add(delta));
        }
    }
    Some(out)
}

/// OpenJPEG's safe reader accepts a seekable file. Keep at most one temporary
/// codestream open while reading the independent component planes.
fn decode_jpx(
    data: &[u8],
    width: u32,
    height: u32,
    expected: Option<usize>,
) -> Option<DynamicImage> {
    use openjp2::{
        Codec, J2KFormat, OPJ_CLRSPC_GRAY, OPJ_CLRSPC_SRGB, OPJ_CLRSPC_UNKNOWN,
        OPJ_CLRSPC_UNSPECIFIED, OPJ_CODEC_J2K, OPJ_CODEC_JP2, Stream as JpxStream,
    };
    let format = match openjp2::detect_format(data).ok()? {
        J2KFormat::JP2 => OPJ_CODEC_JP2,
        J2KFormat::J2K => OPJ_CODEC_J2K,
        _ => return None,
    };
    let mut file = tempfile::NamedTempFile::new().ok()?;
    file.write_all(data).ok()?;
    let mut stream = JpxStream::new_file(file.path(), 65536, true).ok()?;
    let mut codec = Codec::new_decoder(format)?;
    if codec.setup_decoder(&mut Default::default()) == 0 {
        return None;
    }
    let mut image = codec.read_header(&mut stream)?;
    let valid = |im: &openjp2::opj_image| {
        im.x0 == 0
            && im.y0 == 0
            && (im.x1, im.y1) == (width, height)
            && im.comps().is_some_and(|comps| {
                matches!(comps.len(), 1 | 3)
                    && expected.is_none_or(|n| n == comps.len())
                    && comps.iter().all(|c| {
                        (c.w, c.h) == (width, height)
                            && c.prec == 8
                            && c.sgnd == 0
                            && c.alpha == 0
                            && c.dx == 1
                            && c.dy == 1
                    })
            })
    };
    if !valid(&image)
        || codec.decode(&mut stream, &mut image) == 0
        || codec.end_decompress(&mut stream) == 0
        || !valid(&image)
        || image.icc_profile().is_some()
    {
        return None;
    }
    let comps = image.comps()?;
    if !matches!(
        (image.color_space, comps.len()),
        (OPJ_CLRSPC_GRAY, 1) | (OPJ_CLRSPC_SRGB, 3)
    ) && !(expected.is_some()
        && matches!(
            image.color_space,
            OPJ_CLRSPC_UNKNOWN | OPJ_CLRSPC_UNSPECIFIED
        ))
    {
        return None;
    }
    let planes: Vec<_> = comps.iter().map(|c| c.data()).collect::<Option<_>>()?;
    let mut bytes = Vec::with_capacity(width as usize * height as usize * planes.len());
    for i in 0..planes[0].len() {
        for plane in &planes {
            bytes.push(plane[i].clamp(0, 255) as u8);
        }
    }
    if planes.len() == 1 {
        Some(DynamicImage::ImageLuma8(GrayImage::from_raw(
            width, height, bytes,
        )?))
    } else {
        Some(DynamicImage::ImageRgb8(RgbImage::from_raw(
            width, height, bytes,
        )?))
    }
}

fn integer(d: &Dictionary, key: &[u8], doc: &Document) -> Option<i64> {
    d.get_deref(key, doc).ok()?.as_i64().ok()
}

pub(super) fn read_image<'a>(doc: &'a Document, id: ObjectId) -> Option<Raster<'a>> {
    let stream = doc.get_object(id).ok()?.as_stream().ok()?;
    let d = &stream.dict;
    if d.get(b"Subtype").ok()?.as_name().ok()? != b"Image"
        || d.iter().any(|(key, _)| {
            !matches!(
                key.as_slice(),
                b"Type"
                    | b"Subtype"
                    | b"Name"
                    | b"Width"
                    | b"Height"
                    | b"ColorSpace"
                    | b"BitsPerComponent"
                    | b"Filter"
                    | b"Length"
                    | b"DecodeParms"
                    | b"Interpolate"
                    | b"Decode"
                    | b"ImageMask"
            )
        })
    {
        return None;
    }
    if d.has(b"ImageMask") && d.get_deref(b"ImageMask", doc).ok()?.as_bool().ok()? {
        return None;
    }
    let width = u32::try_from(integer(d, b"Width", doc)?).ok()?;
    let height = u32::try_from(integer(d, b"Height", doc)?).ok()?;
    if width == 0
        || height == 0
        || width > 65535
        || height > 65535
        || u64::from(width) * u64::from(height) > 32_000_000
        || (d.has(b"BitsPerComponent") && integer(d, b"BitsPerComponent", doc)? != 8)
    {
        return None;
    }
    let cs = d.get_deref(b"ColorSpace", doc).ok();
    let (channels, icc) = match cs {
        Some(Object::Name(name)) if name == b"DeviceRGB" => (3, false),
        Some(Object::Name(name)) if name == b"DeviceGray" => (1, false),
        Some(Object::Array(items))
            if items.len() == 2 && items[0].as_name().ok()? == b"ICCBased" =>
        {
            let profile = doc.dereference(&items[1]).ok()?.1.as_stream().ok()?;
            let n = integer(&profile.dict, b"N", doc)?;
            if !matches!(n, 1 | 3) {
                return None;
            }
            (n as usize, true)
        }
        None if !d.has(b"ColorSpace") => (0, false),
        _ => return None,
    };
    if d.has(b"Decode") {
        let vals = d.get_deref(b"Decode", doc).ok()?.as_array().ok()?;
        if vals.len() != channels * 2
            || !vals
                .iter()
                .enumerate()
                .all(|(i, v)| v.as_float().ok() == Some((i % 2) as f32))
        {
            return None;
        }
    }
    let filters = if d.has(b"Filter") {
        stream.filters().ok()?
    } else {
        vec![]
    };
    let filters_len = filters.len();
    let mut data = Cow::Borrowed(stream.content.as_slice());
    let filters = if let Some((b"ASCII85Decode", tail)) =
        filters.split_first().map(|(head, tail)| (*head, tail))
    {
        let wrapper = Stream::new(
            dictionary! {"Filter"=>"ASCII85Decode"},
            stream.content.clone(),
        );
        data = Cow::Owned(wrapper.decompressed_content().ok()?);
        tail
    } else {
        &filters
    };
    let params = match d.get_deref(b"DecodeParms", doc).ok() {
        None | Some(Object::Null) => None,
        Some(Object::Dictionary(p)) if filters_len == 1 => Some(p),
        Some(Object::Array(a))
            if a.len() == filters_len
                && !a.is_empty()
                && a[..a.len() - 1].iter().all(|v| matches!(v, Object::Null)) =>
        {
            match doc.dereference(a.last()?).ok()?.1 {
                Object::Null => None,
                Object::Dictionary(p) => Some(p),
                _ => return None,
            }
        }
        _ => return None,
    };
    if filters == [b"JPXDecode"] && params.is_none_or(Dictionary::is_empty) {
        let pixels = decode_jpx(&data, width, height, (channels != 0).then_some(channels))?;
        return Some(Raster {
            pixels,
            jpeg: None,
            icc,
        });
    }
    if channels == 0 || !d.has(b"BitsPerComponent") {
        return None;
    }
    let raw = match filters {
        [b"DCTDecode"] if params.is_none_or(Dictionary::is_empty) => {
            if jpeg_component_count(&data)? as usize != channels {
                return None;
            }
            let decoder = JpegDecoder::new(Cursor::new(data.as_ref())).ok()?;
            if decoder.dimensions() != (width, height) {
                return None;
            }
            let pixels = DynamicImage::from_decoder(decoder).ok()?;
            return Some(Raster {
                pixels,
                jpeg: Some(data),
                icc,
            });
        }
        [b"FlateDecode"] => {
            let val = |key, default| match params {
                Some(p) if p.has(key) => integer(p, key, doc),
                _ => Some(default),
            };
            let predictor = val(b"Predictor", 1)?;
            if predictor != 1
                && (val(b"Colors", 1)? != channels as i64
                    || val(b"Columns", 1)? != i64::from(width)
                    || val(b"BitsPerComponent", 8)? != 8)
            {
                return None;
            }
            inflate(&data, width as usize, height as usize, channels, predictor)?
        }
        [] if params.is_none() => data.into_owned(),
        _ => return None,
    };
    if raw.len() != width as usize * height as usize * channels {
        return None;
    }
    let pixels = if channels == 3 {
        DynamicImage::ImageRgb8(RgbImage::from_raw(width, height, raw)?)
    } else {
        DynamicImage::ImageLuma8(GrayImage::from_raw(width, height, raw)?)
    };
    Some(Raster {
        pixels,
        jpeg: None,
        icc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::ZlibEncoder};

    #[test]
    fn rgb_png_filters_and_tiff_predictor() {
        let first = [21u8, 32, 54, 42, 58, 96, 65, 101, 151];
        let next = [18u8, 41, 65, 54, 84, 99, 21, 121, 167];
        for filter in 0..=4 {
            let mut encoded = vec![0];
            encoded.extend(first);
            encoded.push(filter);
            for (i, v) in next.iter().enumerate() {
                let left = if i >= 3 { next[i - 3] } else { 0 };
                let corner = if i >= 3 { first[i - 3] } else { 0 };
                let x = match filter {
                    0 => 0,
                    1 => left,
                    2 => first[i],
                    3 => ((u16::from(left) + u16::from(first[i])) / 2) as u8,
                    _ => paeth(left, first[i], corner),
                };
                encoded.push(v.wrapping_sub(x));
            }
            let mut zip = ZlibEncoder::new(Vec::new(), Compression::fast());
            zip.write_all(&encoded).unwrap();
            assert_eq!(
                inflate(&zip.finish().unwrap(), 3, 2, 3, 15).unwrap(),
                [first, next].concat()
            );
        }
        let mut zip = ZlibEncoder::new(Vec::new(), Compression::fast());
        zip.write_all(&[8, 2, 10, 14, 3, 9]).unwrap();
        let bytes = zip.finish().unwrap();
        assert_eq!(
            inflate(&bytes, 3, 2, 1, 2).unwrap(),
            [8, 10, 20, 14, 17, 26]
        );
        assert!(inflate(&bytes, 3, 1, 1, 2).is_none());
    }

    #[test]
    fn nested_resources_and_image_only_references() {
        let mut doc = Document::new();
        let image = doc.add_object(Object::Null);
        let alpha = doc.add_object(Object::Null);
        let table = doc.add_object(dictionary! {"Art"=>image,"AlsoDrawn"=>alpha});
        doc.add_object(dictionary! {"Resources"=>dictionary!{"XObject"=>table}});
        doc.add_object(dictionary! {"SMask"=>alpha});
        assert_eq!(drawn_images(&doc), HashSet::from([image]));
    }
}
