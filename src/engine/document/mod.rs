//! Fit an existing document by replacing eligible image resources in place in a copy.
mod images;

use images::{Raster, drawn_images, read_image};
use lopdf::{Document, LoadOptions, Object, ObjectId, Stream, dictionary};
use std::{
    collections::{HashMap, HashSet},
    error::Error,
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
};
use tempfile::NamedTempFile;

use super::{
    CodecChoice, RunOpts, SearchSummary, check_cancel,
    encode::{encode_as_jp2, encode_raster_sampled},
    mrc::{encode_mrc_frames, prepare_document_image},
    pdf::build_mrc_pdf,
    report_info,
    types::{Cs, Frame, MrcSource, PdfFilter},
};
use crate::progress::{
    CancellationToken, ProgressEvent, ProgressReporter, SearchPhase, VariantInfo,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
enum Profile {
    Jpeg(u32),
    ScaledJpeg,
    Trim,
    Jp2,
    Mrc,
}

impl Profile {
    fn codec(self) -> CodecChoice {
        match self {
            Self::Jpeg(_) | Self::ScaledJpeg => CodecChoice::Jpeg,
            Self::Trim => CodecChoice::JpegTrim,
            Self::Jp2 => CodecChoice::Jp2,
            Self::Mrc => CodecChoice::Mrc,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Jpeg(100) => "JPEG, полное разрешение",
            Self::Jpeg(_) => "JPEG, 97% разрешения",
            Self::ScaledJpeg => "JPEG, q=88",
            Self::Trim => "JPEGtrim",
            Self::Jp2 => "JPEG 2000",
            Self::Mrc => "MRC",
        }
    }

    fn settings(self, rank: u32) -> Settings {
        match self {
            Self::Jpeg(scale) => Settings {
                scale,
                quality: rank.min(100) as u8,
                bpp: 0.0,
            },
            Self::ScaledJpeg => Settings {
                scale: rank,
                quality: 88,
                bpp: 0.0,
            },
            Self::Trim => Settings {
                scale: rank.min(100),
                quality: 45 + rank.saturating_sub(100) as u8 * 2,
                bpp: 0.0,
            },
            Self::Jp2 => Settings {
                scale: (rank * 100 / 80).min(100),
                quality: 0,
                bpp: (0.12 * 2f32.powf(rank.saturating_sub(80) as f32 / 52.0)).min(24.0),
            },
            Self::Mrc => Settings {
                scale: (rank * 2).min(100),
                quality: rank.max(50) as u8,
                bpp: 0.0,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct Settings {
    scale: u32,
    quality: u8,
    bpp: f32,
}

impl Settings {
    fn label(self, profile: Profile) -> String {
        match profile {
            Profile::Trim if self.scale == 100 => {
                format!("JPEGtrim порог {:.2}", self.quality as f64 / 100.0)
            }
            Profile::Trim => format!("JPEG 98 + JPEGtrim {:.2}", self.quality as f64 / 100.0),
            Profile::Jp2 => format!("JP2 {:.2} бит/пикс.", self.bpp),
            Profile::Mrc => format!("MRC q={}", self.quality),
            _ => format!("JPEG q={}", self.quality),
        }
    }
}

fn install_frame(doc: &mut Document, id: ObjectId, frame: Frame, icc: bool) -> Result<()> {
    let (data, width, height, color, filter) = frame;
    let s = doc.get_object_mut(id)?.as_stream_mut()?;
    s.dict.remove(b"DecodeParms");
    s.dict.remove(b"Decode");
    s.dict.set("Width", width);
    s.dict.set("BitsPerComponent", 8);
    s.dict.set("Height", height);
    s.dict.set(
        "Filter",
        match filter {
            PdfFilter::Dct => "DCTDecode",
            PdfFilter::Jpx => "JPXDecode",
        },
    );
    if !icc {
        s.dict.set(
            "ColorSpace",
            match color {
                Cs::Gray => "DeviceGray",
                Cs::Rgb => "DeviceRGB",
            },
        );
    }
    s.set_content(data);
    Ok(())
}

/// Embed the MRC layers in the unit square painted by the original image's Do operator.
fn install_form(doc: &mut Document, id: ObjectId, bytes: &[u8]) -> Result<()> {
    let mut layers = Document::load_mem(bytes)?;
    layers.renumber_objects_with(
        doc.max_id
            .checked_add(1)
            .ok_or("слишком много объектов PDF")?,
    );
    let page = layers.page_iter().next().ok_or("пустой MRC")?;
    let resources = layers.get_dictionary(page)?.get(b"Resources")?.clone();
    let content = layers.get_page_content(page);
    let form = Stream::new(
        dictionary! {"Type"=>"XObject","Subtype"=>"Form",
            "BBox"=>vec![0.into(),0.into(),1.into(),1.into()], "Resources"=>resources,
            "Group"=>dictionary!{"S"=>"Transparency", "I"=>true}
        },
        content,
    );
    let root = layers.add_object(form);
    layers.trailer = dictionary! {"Root"=>root};
    layers.prune_objects();
    let form = layers.objects.remove(&root).ok_or("пустой MRC")?;
    doc.max_id = layers.max_id;
    doc.objects.append(&mut layers.objects);
    doc.objects.insert(id, form);
    Ok(())
}

struct Source<'a> {
    id: ObjectId,
    cached: Option<Raster<'a>>,
}

struct Search<'a> {
    original: &'a Document,
    sources: Vec<Source<'a>>,
    mrc: HashMap<ObjectId, MrcSource>,
    mrc_cache_left: usize,
    reporter: &'a dyn ProgressReporter,
    cancel: &'a CancellationToken,
}

impl Search<'_> {
    fn render(&mut self, profile: Profile, settings: Settings) -> Result<Vec<u8>> {
        let mut doc = self.original.clone();
        let factor = f64::from(settings.scale) / 100.0;
        let threshold = f64::from(settings.quality) / 100.0;
        for (i, source) in self.sources.iter().enumerate() {
            self.reporter.report(ProgressEvent::CurrentPage {
                path: format!("объект {}", source.id.0),
                index: i + 1,
                total: self.sources.len(),
            });
            check_cancel(self.cancel)?;
            let local;
            let raster = match &source.cached {
                Some(r) => r,
                None => {
                    local = read_image(self.original, source.id)
                        .ok_or("не удалось прочитать изображение повторно")?;
                    &local
                }
            };
            let pixels = &raster.pixels;
            let id = source.id;
            let original_len = self.original.get_object(id)?.as_stream()?.content.len();
            if matches!(profile, Profile::Mrc) {
                if raster.icc || pixels.width().min(pixels.height()) < 32 {
                    continue;
                }
                let prepared;
                let layers = match self.mrc.get(&id) {
                    Some(l) => l,
                    None => {
                        prepared = prepare_document_image(pixels)?;
                        let estimate = pixels.width() as usize * pixels.height() as usize * 8;
                        if estimate <= self.mrc_cache_left {
                            self.mrc_cache_left -= estimate;
                            self.mrc.entry(id).or_insert(prepared)
                        } else {
                            &prepared
                        }
                    }
                };
                let mut frames = encode_mrc_frames(
                    std::slice::from_ref(layers),
                    settings.quality,
                    factor,
                    usize::from(settings.scale < 50),
                )?;
                frames[0].page_size = (1.0, 1.0);
                let bytes = build_mrc_pdf(&frames);
                if bytes.len() < original_len {
                    install_form(&mut doc, id, &bytes)?;
                }
                continue;
            }
            let frame = match profile {
                Profile::Trim if settings.scale == 100 && raster.jpeg.is_some() => {
                    let Some(data) = jpegtrim::optimize(raster.jpeg.as_deref().unwrap(), threshold)
                    else {
                        continue;
                    };
                    (
                        data,
                        pixels.width(),
                        pixels.height(),
                        if pixels.color().channel_count() == 1 {
                            Cs::Gray
                        } else {
                            Cs::Rgb
                        },
                        PdfFilter::Dct,
                    )
                }
                Profile::Trim => {
                    let mut frame = encode_raster_sampled(pixels, 98, factor, true)?;
                    if let Some(smaller) = jpegtrim::optimize(&frame.0, threshold) {
                        frame.0 = smaller;
                    }
                    frame
                }
                Profile::Jp2 => encode_as_jp2(pixels, settings.bpp, factor)?,
                _ => {
                    encode_raster_sampled(pixels, settings.quality, factor, settings.quality >= 98)?
                }
            };
            if frame.0.len() < original_len
                && (!raster.icc
                    || matches!(frame.3, Cs::Gray) == (pixels.color().channel_count() == 1))
            {
                install_frame(&mut doc, id, frame, raster.icc)?;
            }
        }
        if matches!(profile, Profile::Jp2 | Profile::Mrc) && doc.version.as_str() < "1.5" {
            doc.version = "1.5".into();
        }
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes)?;
        self.reporter.report(ProgressEvent::Probe {
            setting: settings.label(profile),
            scale: settings.scale,
            size_bytes: bytes.len() as u64,
        });
        Ok(bytes)
    }

    /// Search from the original document on every probe, retaining the highest fitting rank.
    fn fit(&mut self, profile: Profile, limit: u64) -> Result<Option<(Settings, Vec<u8>)>> {
        if matches!(profile, Profile::Trim) {
            // Native coefficients and a resized JPEG have different rate curves.
            // Search full-resolution thresholds before starting any resize.
            let native = profile.settings(100);
            let bytes = self.render(profile, native)?;
            if bytes.len() as u64 <= limit {
                return Ok(self
                    .fit_range(profile, limit, 101, 120)?
                    .or(Some((native, bytes))));
            }
            return self.fit_range(profile, limit, 1, 99);
        }
        self.fit_range(
            profile,
            limit,
            1,
            if matches!(profile, Profile::Jp2) {
                480
            } else {
                100
            },
        )
    }

    fn fit_range(
        &mut self,
        profile: Profile,
        limit: u64,
        mut lo: u32,
        mut hi: u32,
    ) -> Result<Option<(Settings, Vec<u8>)>> {
        let mut rank = hi;
        let mut best = None;
        while lo <= hi {
            let settings = profile.settings(rank);
            let bytes = self.render(profile, settings)?;
            if bytes.len() as u64 <= limit {
                best = Some((settings, bytes));
                lo = rank + 1;
            } else {
                hi = rank - 1;
            }
            rank = (lo + hi) / 2;
        }
        Ok(best)
    }
}

fn publish(
    opts: &RunOpts,
    tag: &str,
    mut info: VariantInfo,
    bytes: &[u8],
    limit: u64,
    reporter: &dyn ProgressReporter,
) -> Result<VariantInfo> {
    fs::create_dir_all(&opts.output)?;
    let mut temp = NamedTempFile::new_in(&opts.output)?;
    temp.write_all(bytes)?;
    temp.flush()?;
    info.size_bytes = temp.as_file().metadata()?.len();
    if info.size_bytes > limit {
        return Err("записанный PDF превышает лимит".into());
    }
    let mut suffix = String::new();
    for i in 1.. {
        let path = opts.output.join(format!("{tag}{suffix}.pdf"));
        match temp.persist_noclobber(&path) {
            Ok(_) => {
                info.filename = fs::canonicalize(path)?;
                break;
            }
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                temp = e.file;
                suffix = format!("-{}", i + 1);
            }
            Err(e) => return Err(e.error.into()),
        }
    }
    report_info(
        reporter,
        format!(
            "{} · {}% · {} байт · {}",
            info.setting,
            info.scale_pct,
            info.size_bytes,
            info.filename.display()
        ),
    );
    reporter.report(ProgressEvent::VariantReady(info.clone()));
    Ok(info)
}

fn retained(
    opts: &RunOpts,
    bytes: &[u8],
    limit: u64,
    label: &str,
    reporter: &dyn ProgressReporter,
) -> Result<SearchSummary> {
    let info = VariantInfo {
        id: 0,
        filename: Default::default(),
        codec: CodecChoice::Auto,
        setting: label.into(),
        scale_pct: 100,
        size_bytes: 0,
    };
    Ok(SearchSummary {
        variants: vec![publish(
            opts,
            "original-quality",
            info,
            bytes,
            limit,
            reporter,
        )?],
        recommendations: vec![],
    })
}

pub(super) fn run(
    opts: &RunOpts,
    reporter: &dyn ProgressReporter,
    cancel: &CancellationToken,
) -> Result<SearchSummary> {
    check_cancel(cancel)?;
    if !opts.target_mb.is_finite() || opts.target_mb <= 0.0 {
        return Err("лимит должен быть положительным числом".into());
    }
    let limit = (opts.target_mb * 1_000_000.0).floor() as u64;
    if opts.preproc.despeckle || opts.preproc.deskew || opts.preproc.flatten_threshold != 0 {
        return Err("препроцессинг доступен для папки изображений".into());
    }
    reporter.report(ProgressEvent::Phase(SearchPhase::LoadingImages));
    let input = fs::read(&opts.input)?;
    let fits = input.len() as u64 <= limit;
    // A file that already fits may be copied verbatim only if it opens without repair.
    if fits
        && Document::load_mem_with_options(
            &input,
            LoadOptions {
                strict: true,
                ..Default::default()
            },
        )
        .is_ok_and(|doc| doc.is_encrypted() || doc.page_iter().next().is_some())
    {
        return retained(opts, &input, limit, "Исходное качество", reporter);
    }
    let mut doc = Document::load_mem(&input)
        .map_err(|e| format!("Не удалось прочитать структуру PDF: {e}"))?;
    let recovered = fits || doc.xref_recovery.is_some();
    drop(input);
    if doc.trailer.has(b"Encrypt") || doc.was_encrypted() {
        return Err("сжатие зашифрованного PDF не поддерживается".into());
    }
    if doc.objects.values().any(|o| {
        o.as_dict().is_ok_and(|d| {
            d.has(b"ByteRange")
                || d.has_type(b"Sig")
                || d.get(b"FT").and_then(Object::as_name).ok() == Some(b"Sig")
        })
    }) {
        return Err("перезапись PDF с электронной подписью изменит подписанные данные".into());
    }
    if doc.page_iter().next().is_none() {
        return Err("в документе нет страниц".into());
    }
    if recovered {
        let pages = doc.catalog()?.get_deref(b"Pages", &doc)?.as_dict()?;
        let declared = pages.get_deref(b"Count", &doc)?.as_i64()?;
        let mut found = 0;
        for page in doc.page_iter() {
            if !doc.get_dictionary(page).is_ok_and(|d| d.has_type(b"Page")) {
                return Err("не удалось восстановить объект страницы PDF".into());
            }
            found += 1;
        }
        if usize::try_from(declared).ok() != Some(found) {
            return Err("не удалось восстановить все страницы PDF".into());
        }
    }
    doc.trailer.remove(b"Prev");
    doc.trailer.remove(b"XRefStm");
    doc.trailer.remove(b"DecodeParms");
    let reachable = doc.traverse_objects(|_| {});
    if reachable.iter().any(|id| !doc.objects.contains_key(id)) {
        return Err("в PDF есть ссылка на отсутствующий объект".into());
    }
    if recovered {
        report_info(reporter, "Восстановлена структура PDF.");
    }
    let reachable: HashSet<_> = reachable.into_iter().collect();
    doc.objects.retain(|id, _| reachable.contains(id));
    doc.compress();
    let mut compact = Vec::new();
    doc.save_to(&mut compact)?;
    if compact.len() as u64 <= limit {
        let label = if recovered {
            "Восстановлено без перекодирования"
        } else {
            "Без перекодирования"
        };
        return retained(opts, &compact, limit, label, reporter);
    }
    drop(compact);
    let mut available = 96 * 1024 * 1024;
    let mut sources = vec![];
    let mut ids: Vec<_> = drawn_images(&doc).into_iter().collect();
    ids.sort_unstable();
    for id in ids {
        check_cancel(cancel)?;
        if let Some(r) = read_image(&doc, id) {
            let cost = r.pixels.as_bytes().len()
                + r.jpeg.as_ref().map_or(0, |j| match j {
                    std::borrow::Cow::Owned(b) => b.len(),
                    _ => 0,
                });
            let cached = if cost <= available {
                available -= cost;
                Some(r)
            } else {
                None
            };
            sources.push(Source { id, cached });
        }
    }
    report_info(
        reporter,
        format!(
            "Подходящих изображений: {}. Лимит готового PDF: {limit} байт.",
            sources.len()
        ),
    );
    reporter.report(ProgressEvent::ImagesFound {
        count: sources.len(),
    });
    if sources.is_empty() {
        return Err("в PDF нет поддерживаемых изображений для сжатия".into());
    }
    let editable: HashSet<_> = sources.iter().map(|s| s.id).collect();
    let fixed_bytes: u64 = doc
        .objects
        .iter()
        .filter(|(id, _)| !editable.contains(id))
        .filter_map(|(_, obj)| obj.as_stream().ok())
        .filter(|s| !s.dict.has_type(b"XRef") && !s.dict.has_type(b"ObjStm"))
        .map(|s| s.content.len() as u64)
        .sum();
    if fixed_bytes > limit {
        return Err(format!(
            "Сохраняемые потоки PDF занимают {fixed_bytes} байт при лимите {limit} байт"
        )
        .into());
    }
    reporter.report(ProgressEvent::Phase(SearchPhase::PdfImages));
    let profiles = [
        Profile::Jpeg(100),
        Profile::Jpeg(97),
        Profile::ScaledJpeg,
        Profile::Trim,
        Profile::Jp2,
        Profile::Mrc,
    ];
    let profiles: Vec<_> = profiles
        .into_iter()
        .filter(|p| opts.codec == CodecChoice::Auto || opts.codec == p.codec())
        .collect();
    let mut search = Search {
        original: &doc,
        sources,
        mrc: HashMap::new(),
        mrc_cache_left: 128 * 1024 * 1024,
        reporter,
        cancel,
    };
    let mut variants = vec![];
    let mut hashes = HashSet::new();
    for (index, &profile) in profiles.iter().enumerate() {
        let codec = profile.codec();
        let label = profile.label();
        reporter.report(ProgressEvent::SettingStarted {
            codec,
            setting: label.into(),
            index: index + 1,
            total: profiles.len(),
        });
        report_info(reporter, format!("Подбор: {label}"));
        let result = search.fit(profile, limit);
        check_cancel(cancel)?;
        match result {
            Ok(Some((settings, bytes))) => {
                let mut hash = DefaultHasher::new();
                bytes.hash(&mut hash);
                if !hashes.insert((bytes.len(), hash.finish())) {
                    continue;
                }
                let info = VariantInfo {
                    id: variants.len(),
                    filename: Default::default(),
                    codec,
                    setting: settings.label(profile),
                    scale_pct: settings.scale,
                    size_bytes: 0,
                };
                let name = match profile {
                    Profile::Jpeg(_) | Profile::ScaledJpeg => "jpeg",
                    Profile::Jp2 => "jp2",
                    Profile::Trim => "jpegtrim",
                    Profile::Mrc => "mrc",
                };
                let tag = format!(
                    "{name}-{}pct-{}",
                    settings.scale,
                    if matches!(profile, Profile::Jp2) {
                        format!("{:.2}bpp", settings.bpp)
                    } else if matches!(profile, Profile::Trim) {
                        "adaptive".into()
                    } else {
                        format!("q{}", settings.quality)
                    }
                );
                variants.push(publish(opts, &tag, info, &bytes, limit, reporter)?);
            }
            Ok(None) => report_info(reporter, format!("{label}: лимит не достигнут")),
            Err(e) => report_info(reporter, format!("{label}: {e}")),
        }
    }
    if variants.is_empty() {
        return Err("ни один вариант не уложился в заданный лимит".into());
    }
    Ok(SearchSummary {
        variants,
        recommendations: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{PreprocOpts, pdf::build_pdf};
    use crate::progress::NoopReporter;

    fn jpeg_opts(dir: &std::path::Path, target_mb: f64) -> RunOpts {
        RunOpts {
            input: dir.join("input.pdf"),
            output: dir.join("results"),
            target_mb,
            tolerance_mb: 10.0,
            codec: CodecChoice::Jpeg,
            preproc: PreprocOpts {
                deskew: false,
                despeckle: false,
                flatten_threshold: 0,
            },
        }
    }

    fn with_wrong_startxref(bytes: &[u8]) -> Vec<u8> {
        let marker = b"startxref";
        let start = bytes
            .windows(marker.len())
            .rposition(|w| w == marker)
            .unwrap();
        let offset: usize = std::str::from_utf8(&bytes[start + marker.len()..])
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let mut damaged = bytes[..start].to_vec();
        write!(damaged, "startxref\n{}\n%%EOF\n", offset + 1).unwrap();
        damaged
    }

    #[test]
    fn variants_keep_page_objects_and_respect_exact_limit() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.pdf");
        let mut rng = 37u32;
        let raw = (0..128 * 128 * 3)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 24) as u8
            })
            .collect::<Vec<_>>();
        let source = build_pdf(&[(raw, 128, 128, Cs::Rgb, PdfFilter::Dct)], &[(96., 96.)]);
        let mut doc = Document::load_mem(&source).unwrap();
        let id = *drawn_images(&doc).iter().next().unwrap();
        doc.get_object_mut(id)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
            .remove(b"Filter");
        let page = doc.page_iter().next().unwrap();
        let annot=doc.add_object(dictionary!{"Type"=>"Annot","Subtype"=>"Link","Rect"=>vec![0.into(),0.into(),50.into(),50.into()],
            "A"=>dictionary!{"S"=>"URI","URI"=>Object::string_literal("https://example.org/")}});
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Annots", vec![annot.into()]);
        let content = doc.get_page_content(page);
        doc.save(&input).unwrap();
        let original_bytes = fs::read(&input).unwrap();
        let mut opts = jpeg_opts(dir.path(), 0.009999);
        let damaged = with_wrong_startxref(&original_bytes);
        fs::write(&input, &damaged).unwrap();
        let first = run(&opts, &NoopReporter, &Default::default()).unwrap();
        assert!(first.variants.len() >= 2);
        for v in &first.variants {
            assert!(v.size_bytes <= 9999);
            assert_eq!(v.size_bytes, fs::metadata(&v.filename).unwrap().len());
            let candidate = Document::load(&v.filename).unwrap();
            assert_eq!(candidate.get_page_content(page), content);
            assert_eq!(
                candidate.get_object(annot).unwrap(),
                doc.get_object(annot).unwrap()
            );
        }
        opts.target_mb = 1.0;
        let repaired = run(&opts, &NoopReporter, &Default::default()).unwrap();
        assert_eq!(fs::read(&input).unwrap(), damaged);
        let strict = LoadOptions {
            strict: true,
            ..Default::default()
        };
        assert!(Document::load_mem_with_options(&damaged, strict.clone()).is_err());
        let reopened = Document::load_with_options(&repaired.variants[0].filename, strict).unwrap();
        assert_eq!(reopened.get_page_content(page), content);
        assert_eq!(
            reopened.get_object(annot).unwrap(),
            doc.get_object(annot).unwrap()
        );
        assert_eq!(
            read_image(&reopened, id).unwrap().pixels.as_bytes(),
            read_image(&doc, id).unwrap().pixels.as_bytes()
        );
        fs::write(&input, &original_bytes).unwrap();
        let copy = run(&opts, &NoopReporter, &Default::default()).unwrap();
        let second = run(&opts, &NoopReporter, &Default::default()).unwrap();
        assert_ne!(copy.variants[0].filename, second.variants[0].filename);
        assert_eq!(
            fs::read(&copy.variants[0].filename).unwrap(),
            original_bytes
        );
        assert_eq!(fs::read(&input).unwrap(), original_bytes);
        opts.output = dir.path().join("unreachable");
        opts.target_mb = 0.0001;
        assert!(run(&opts, &NoopReporter, &Default::default()).is_err());
        assert!(!opts.output.exists());
    }

    #[test]
    fn recovered_document_requires_complete_pages_and_preserves_signatures() {
        let dir = tempfile::tempdir().unwrap();
        let opts = jpeg_opts(dir.path(), 1.0);
        let bytes = build_pdf(&[(vec![0], 1, 1, Cs::Gray, PdfFilter::Dct)], &[(20., 20.)]);
        let mut doc = Document::load_mem(&bytes).unwrap();
        let image = *drawn_images(&doc).iter().next().unwrap();
        doc.get_object_mut(image)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
            .remove(b"Filter");
        let pages = doc
            .catalog()
            .unwrap()
            .get(b"Pages")
            .unwrap()
            .as_reference()
            .unwrap();
        let assert_rejected = |doc: &mut Document, expected: &str| {
            let mut bytes = Vec::new();
            doc.save_modern(&mut bytes).unwrap();
            let damaged = with_wrong_startxref(&bytes);
            fs::write(&opts.input, &damaged).unwrap();
            let error = run(&opts, &NoopReporter, &Default::default())
                .err()
                .unwrap();
            assert!(error.to_string().contains(expected), "{error}");
            assert!(!opts.output.exists());
            assert_eq!(fs::read(&opts.input).unwrap(), damaged);
        };

        doc.get_dictionary_mut(pages).unwrap().set("Count", 2);
        assert_rejected(&mut doc, "все страницы");

        doc.get_dictionary_mut(pages).unwrap().set("Count", 1);
        let signature = doc.add_object(dictionary! {"Type" => "Sig"});
        doc.catalog_mut()
            .unwrap()
            .set("Perms", dictionary! {"DocMDP" => signature});
        assert_rejected(&mut doc, "подписью");
    }
}
