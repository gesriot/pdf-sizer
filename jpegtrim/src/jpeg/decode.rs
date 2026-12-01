//! JPEG parser and entropy decoder producing quantized DCT coefficients.

use super::bitio::BitReader;
use super::huffman::{HuffDecoder, HuffSpec};
use super::{Block, Component, JpegError, JpegImage, Result, Segment, ZIGZAG};

struct ScanParams {
    comps: Vec<usize>,
    td: Vec<usize>,
    ta: Vec<usize>,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

struct Decoder<'a> {
    data: &'a [u8],
    img: Option<JpegImage>,
    dc: [Option<HuffDecoder>; 4],
    ac: [Option<HuffDecoder>; 4],
    qtables: [Option<[u16; 64]>; 4],
    restart_interval: usize,
    segments: Vec<Segment>,
    progressive: bool,
}

fn be16(d: &[u8], p: usize) -> Result<usize> {
    if p + 2 > d.len() {
        return Err(JpegError::Truncated);
    }
    Ok(((d[p] as usize) << 8) | d[p + 1] as usize)
}

/// Decode a JPEG file into its coefficient representation.
pub fn decode(data: &[u8]) -> Result<JpegImage> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(JpegError::Format("missing SOI marker".into()));
    }
    let mut d = Decoder {
        data,
        img: None,
        dc: Default::default(),
        ac: Default::default(),
        qtables: [None; 4],
        restart_interval: 0,
        segments: Vec::new(),
        progressive: false,
    };
    d.run()
}

impl<'a> Decoder<'a> {
    fn run(&mut self) -> Result<JpegImage> {
        let data = self.data;
        let mut pos = 2usize;
        let mut saw_scan = false;
        loop {
            // find marker
            while pos < data.len() && data[pos] != 0xFF {
                pos += 1;
            }
            while pos < data.len() && data[pos] == 0xFF {
                pos += 1;
            }
            if pos >= data.len() {
                if saw_scan {
                    // missing EOI: accept like libjpeg does (with a warning)
                    break;
                }
                return Err(JpegError::Truncated);
            }
            let m = data[pos];
            pos += 1;
            match m {
                0xD8 | 0x01 | 0xD0..=0xD7 => continue,
                0xD9 => {
                    let mut img = self
                        .img
                        .take()
                        .ok_or_else(|| JpegError::Format("no frame".into()))?;
                    img.trailer = data[pos..].to_vec();
                    img.segments = std::mem::take(&mut self.segments);
                    img.qtables = self.qtables;
                    img.progressive = self.progressive;
                    return Ok(img);
                }
                _ => {}
            }
            let len = be16(data, pos)?;
            if len < 2 || pos + len > data.len() {
                return Err(JpegError::Truncated);
            }
            let seg = &data[pos + 2..pos + len];
            match m {
                0xC0 | 0xC1 | 0xC2 => {
                    if self.img.is_some() {
                        return Err(JpegError::Format("multiple frames".into()));
                    }
                    self.progressive = m == 0xC2;
                    self.parse_sof(seg)?;
                }
                0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                    return Err(JpegError::Unsupported(format!("SOF{} coding", m - 0xC0)));
                }
                0xC4 => self.parse_dht(seg)?,
                0xCC => return Err(JpegError::Unsupported("arithmetic coding".into())),
                0xDB => self.parse_dqt(seg)?,
                0xDD => {
                    self.restart_interval = be16(seg, 0)?;
                }
                0xDA => {
                    let sp = self.parse_sos(seg)?;
                    let end = self.decode_scan(&sp, pos + len)?;
                    saw_scan = true;
                    pos = end;
                    continue;
                }
                0xE0..=0xEF | 0xFE => {
                    self.segments.push(Segment {
                        marker: m,
                        data: seg.to_vec(),
                    });
                }
                _ => {}
            }
            pos += len;
        }
        let mut img = self
            .img
            .take()
            .ok_or_else(|| JpegError::Format("no frame".into()))?;
        img.segments = std::mem::take(&mut self.segments);
        img.qtables = self.qtables;
        img.progressive = self.progressive;
        Ok(img)
    }

    fn parse_sof(&mut self, s: &[u8]) -> Result<()> {
        if s.len() < 6 {
            return Err(JpegError::Truncated);
        }
        if s[0] != 8 {
            return Err(JpegError::Unsupported(format!("{}-bit precision", s[0])));
        }
        let height = be16(s, 1)?;
        let width = be16(s, 3)?;
        let n = s[5] as usize;
        if width == 0 || height == 0 {
            return Err(JpegError::Unsupported("zero image dimension (DNL)".into()));
        }
        if n == 0 || n > 4 || s.len() < 6 + 3 * n {
            return Err(JpegError::Format("bad component count".into()));
        }
        let mut comps = Vec::with_capacity(n);
        for i in 0..n {
            let b = &s[6 + 3 * i..9 + 3 * i];
            let h = (b[1] >> 4) as usize;
            let v = (b[1] & 15) as usize;
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) || b[2] > 3 {
                return Err(JpegError::Format("bad sampling factors".into()));
            }
            comps.push(Component {
                id: b[0],
                h,
                v,
                tq: b[2] as usize,
                width_in_blocks: 0,
                height_in_blocks: 0,
                alloc_w: 0,
                alloc_h: 0,
                width_px: 0,
                height_px: 0,
                blocks: Vec::new(),
            });
        }
        let mut img = JpegImage {
            width,
            height,
            components: comps,
            qtables: [None; 4],
            progressive: self.progressive,
            max_h: 1,
            max_v: 1,
            segments: Vec::new(),
            trailer: Vec::new(),
        };
        if width.saturating_mul(height) > 32_000_000 || !(n == 1 || n == 3) {
            return Err(JpegError::Unsupported("image geometry".into()));
        }
        img.setup_geometry();
        self.img = Some(img);
        Ok(())
    }

    fn parse_dht(&mut self, s: &[u8]) -> Result<()> {
        let mut p = 0;
        while p < s.len() {
            if p + 17 > s.len() {
                return Err(JpegError::Truncated);
            }
            let tc = s[p] >> 4;
            let th = (s[p] & 15) as usize;
            if tc > 1 || th > 3 {
                return Err(JpegError::Format("bad DHT class/id".into()));
            }
            let mut bits = [0u8; 17];
            bits[1..17].copy_from_slice(&s[p + 1..p + 17]);
            let total: usize = bits.iter().map(|&b| b as usize).sum();
            p += 17;
            if p + total > s.len() {
                return Err(JpegError::Truncated);
            }
            let spec = HuffSpec {
                bits,
                vals: s[p..p + total].to_vec(),
            };
            p += total;
            let dec = HuffDecoder::new(&spec)?;
            if tc == 0 {
                self.dc[th] = Some(dec);
            } else {
                self.ac[th] = Some(dec);
            }
        }
        Ok(())
    }

    fn parse_dqt(&mut self, s: &[u8]) -> Result<()> {
        let mut p = 0;
        while p < s.len() {
            let pq = s[p] >> 4;
            let tq = (s[p] & 15) as usize;
            if tq > 3 || pq > 1 {
                return Err(JpegError::Format("bad DQT".into()));
            }
            p += 1;
            let mut t = [0u16; 64];
            for k in 0..64 {
                let v = if pq == 0 {
                    let v = *s.get(p).ok_or(JpegError::Truncated)? as u16;
                    p += 1;
                    v
                } else {
                    let v = be16(s, p)? as u16;
                    p += 2;
                    v
                };
                t[ZIGZAG[k]] = v.max(1);
            }
            self.qtables[tq] = Some(t);
        }
        Ok(())
    }

    fn parse_sos(&mut self, s: &[u8]) -> Result<ScanParams> {
        let img = self
            .img
            .as_ref()
            .ok_or_else(|| JpegError::Format("SOS before SOF".into()))?;
        let n = *s.first().ok_or(JpegError::Truncated)? as usize;
        if n == 0 || n > 4 || s.len() < 1 + 2 * n + 3 {
            return Err(JpegError::Format("bad SOS".into()));
        }
        let mut comps = Vec::new();
        let mut td = Vec::new();
        let mut ta = Vec::new();
        for i in 0..n {
            let cid = s[1 + 2 * i];
            let t = s[2 + 2 * i];
            let ci = img
                .components
                .iter()
                .position(|c| c.id == cid)
                .ok_or_else(|| JpegError::Format("SOS references unknown component".into()))?;
            comps.push(ci);
            td.push((t >> 4) as usize & 3);
            ta.push((t & 15) as usize & 3);
        }
        let p = 1 + 2 * n;
        let ss = s[p] as usize;
        let se = s[p + 1] as usize;
        let ah = (s[p + 2] >> 4) as u32;
        let al = (s[p + 2] & 15) as u32;
        if self.progressive {
            if se > 63 || ss > se || (ss == 0 && se != 0) || (ss > 0 && n != 1) || al > 13 {
                return Err(JpegError::Format("bad progressive scan parameters".into()));
            }
        }
        Ok(ScanParams {
            comps,
            td,
            ta,
            ss,
            se,
            ah,
            al,
        })
    }

    fn decode_scan(&mut self, sp: &ScanParams, start: usize) -> Result<usize> {
        let mut img = self.img.take().unwrap();
        let res = self.decode_scan_inner(&mut img, sp, start);
        self.img = Some(img);
        res
    }

    fn decode_scan_inner(
        &mut self,
        img: &mut JpegImage,
        sp: &ScanParams,
        start: usize,
    ) -> Result<usize> {
        let mut r = BitReader::new(self.data, start);
        let ncomp = sp.comps.len();
        let mut pred = [0i32; 4];
        let mut eobrun: u32 = 0;
        let ri = self.restart_interval;

        enum Mode {
            Sequential,
            DcFirst,
            DcRefine,
            AcFirst,
            AcRefine,
        }
        let mode = if !self.progressive {
            Mode::Sequential
        } else if sp.ss == 0 {
            if sp.ah == 0 {
                Mode::DcFirst
            } else {
                Mode::DcRefine
            }
        } else if sp.ah == 0 {
            Mode::AcFirst
        } else {
            Mode::AcRefine
        };

        // resolve tables
        let need_dc = matches!(mode, Mode::Sequential | Mode::DcFirst);
        let need_ac = matches!(mode, Mode::Sequential | Mode::AcFirst | Mode::AcRefine);
        let mut dcs: Vec<Option<&HuffDecoder>> = Vec::new();
        let mut acs: Vec<Option<&HuffDecoder>> = Vec::new();
        for i in 0..ncomp {
            let d = if need_dc {
                Some(
                    self.dc[sp.td[i]]
                        .as_ref()
                        .ok_or_else(|| JpegError::Format("missing DC table".into()))?,
                )
            } else {
                None
            };
            let a = if need_ac {
                Some(
                    self.ac[sp.ta[i]]
                        .as_ref()
                        .ok_or_else(|| JpegError::Format("missing AC table".into()))?,
                )
            } else {
                None
            };
            dcs.push(d);
            acs.push(a);
        }

        let decode_block = |r: &mut BitReader,
                            blk: &mut Block,
                            si: usize,
                            pred: &mut [i32; 4],
                            eobrun: &mut u32|
         -> Result<()> {
            match mode {
                Mode::Sequential => {
                    let t = dcs[si].unwrap().decode(r)? as u32;
                    if t > 11 {
                        return Err(JpegError::Format("bad DC magnitude".into()));
                    }
                    pred[si] += r.receive_extend(t);
                    let mut out = [0i32; 64];
                    out[0] = pred[si];
                    let ac = acs[si].unwrap();
                    let mut k = 1usize;
                    while k < 64 {
                        let rs = ac.decode(r)? as usize;
                        let rr = rs >> 4;
                        let s = (rs & 15) as u32;
                        if s != 0 {
                            k += rr;
                            if k > 63 {
                                return Err(JpegError::Format("AC index overflow".into()));
                            }
                            out[ZIGZAG[k]] = r.receive_extend(s);
                            k += 1;
                        } else if rr == 15 {
                            k += 16;
                        } else {
                            break;
                        }
                    }
                    for i in 0..64 {
                        blk[i] = out[i].clamp(-32768, 32767) as i16;
                    }
                }
                Mode::DcFirst => {
                    let t = dcs[si].unwrap().decode(r)? as u32;
                    if t > 11 {
                        return Err(JpegError::Format("bad DC magnitude".into()));
                    }
                    pred[si] += r.receive_extend(t);
                    blk[0] = (pred[si] << sp.al) as i16;
                }
                Mode::DcRefine => {
                    if r.get_bit() {
                        blk[0] |= (1 << sp.al) as i16;
                    }
                }
                Mode::AcFirst => {
                    if *eobrun > 0 {
                        *eobrun -= 1;
                        return Ok(());
                    }
                    let ac = acs[si].unwrap();
                    let mut k = sp.ss;
                    while k <= sp.se {
                        let rs = ac.decode(r)? as usize;
                        let rr = rs >> 4;
                        let s = (rs & 15) as u32;
                        if s != 0 {
                            k += rr;
                            if k > sp.se {
                                return Err(JpegError::Format("AC index overflow".into()));
                            }
                            blk[ZIGZAG[k]] = (r.receive_extend(s) << sp.al) as i16;
                        } else if rr == 15 {
                            k += 15;
                        } else {
                            *eobrun = 1 << rr;
                            if rr != 0 {
                                *eobrun += r.get_bits(rr as u32);
                            }
                            *eobrun -= 1;
                            break;
                        }
                        k += 1;
                    }
                }
                Mode::AcRefine => {
                    let p1: i16 = 1 << sp.al;
                    let m1: i16 = (-1i16) << sp.al;
                    let mut k = sp.ss;
                    let refine = |r: &mut BitReader, c: &mut i16| {
                        if r.get_bit() && (*c & p1) == 0 {
                            if *c >= 0 {
                                *c += p1;
                            } else {
                                *c += m1;
                            }
                        }
                    };
                    if *eobrun == 0 {
                        let ac = acs[si].unwrap();
                        while k <= sp.se {
                            let rs = ac.decode(r)? as i32;
                            let mut rr = rs >> 4;
                            let s = rs & 15;
                            let mut val: i16 = 0;
                            if s != 0 {
                                val = if r.get_bit() { p1 } else { m1 };
                            } else if rr != 15 {
                                *eobrun = 1 << rr;
                                if rr != 0 {
                                    *eobrun += r.get_bits(rr as u32);
                                }
                                break;
                            }
                            while k <= sp.se {
                                let c = &mut blk[ZIGZAG[k]];
                                if *c != 0 {
                                    refine(r, c);
                                } else {
                                    if rr == 0 {
                                        break;
                                    }
                                    rr -= 1;
                                }
                                k += 1;
                            }
                            if val != 0 && k <= sp.se {
                                blk[ZIGZAG[k]] = val;
                            }
                            k += 1;
                        }
                    }
                    if *eobrun > 0 {
                        while k <= sp.se {
                            let c = &mut blk[ZIGZAG[k]];
                            if *c != 0 {
                                refine(r, c);
                            }
                            k += 1;
                        }
                        *eobrun -= 1;
                    }
                }
            }
            Ok(())
        };

        let mut mcu = 0usize;
        let check_restart =
            |r: &mut BitReader, mcu: usize, pred: &mut [i32; 4], eobrun: &mut u32| {
                if ri > 0 && mcu > 0 && mcu % ri == 0 {
                    r.restart();
                    *pred = [0; 4];
                    *eobrun = 0;
                }
            };

        if ncomp == 1 {
            let ci = sp.comps[0];
            let (bw, bh) = (
                img.components[ci].width_in_blocks,
                img.components[ci].height_in_blocks,
            );
            for by in 0..bh {
                for bx in 0..bw {
                    check_restart(&mut r, mcu, &mut pred, &mut eobrun);
                    let blk = img.components[ci].block_mut(bx, by);
                    decode_block(&mut r, blk, 0, &mut pred, &mut eobrun)?;
                    mcu += 1;
                }
            }
        } else {
            let (mx, my) = (img.mcus_x(), img.mcus_y());
            for y in 0..my {
                for x in 0..mx {
                    check_restart(&mut r, mcu, &mut pred, &mut eobrun);
                    for (si, &ci) in sp.comps.iter().enumerate() {
                        let (ch, cv) = (img.components[ci].h, img.components[ci].v);
                        for v in 0..cv {
                            for h in 0..ch {
                                let blk = img.components[ci].block_mut(x * ch + h, y * cv + v);
                                decode_block(&mut r, blk, si, &mut pred, &mut eobrun)?;
                            }
                        }
                    }
                    mcu += 1;
                }
            }
        }
        Ok(r.next_marker_pos())
    }
}
