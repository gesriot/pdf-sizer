//! JPEG writer: re-encodes quantized coefficients (baseline or progressive)
//! with per-image optimal Huffman tables.

use super::bitio::BitWriter;
use super::huffman::{HuffEncoder, HuffSpec, gen_optimal_table, nbits};
use super::{Block, JpegImage, ZIGZAG};

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    pub progressive: bool,
    /// Keep bytes found after EOI.
    pub keep_trailer: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            progressive: false,
            keep_trailer: true,
        }
    }
}

#[derive(Clone, Debug)]
struct Scan {
    comps: Vec<usize>,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

trait Sink {
    fn sym(&mut self, dc: bool, tbl: usize, s: u8);
    fn bits(&mut self, v: u32, n: u32);
}

struct Stats {
    dc: [[u32; 257]; 4],
    ac: [[u32; 257]; 4],
}

impl Sink for Stats {
    #[inline]
    fn sym(&mut self, dc: bool, tbl: usize, s: u8) {
        if dc {
            self.dc[tbl][s as usize] += 1;
        } else {
            self.ac[tbl][s as usize] += 1;
        }
    }
    #[inline]
    fn bits(&mut self, _v: u32, _n: u32) {}
}

struct Emit<'a, 'b> {
    w: BitWriter<'a>,
    dc: &'b [Option<HuffEncoder>; 4],
    ac: &'b [Option<HuffEncoder>; 4],
}

impl Sink for Emit<'_, '_> {
    #[inline]
    fn sym(&mut self, dc: bool, tbl: usize, s: u8) {
        let t = if dc {
            self.dc[tbl].as_ref()
        } else {
            self.ac[tbl].as_ref()
        }
        .expect("table");
        let size = t.size[s as usize];
        debug_assert!(size > 0, "symbol {s:#x} missing from Huffman table");
        self.w.put(t.code[s as usize] as u32, size as u32);
    }
    #[inline]
    fn bits(&mut self, v: u32, n: u32) {
        self.w.put(v, n);
    }
}

/// Per-scan entropy state (progressive EOB runs and correction bits).
struct ScanState {
    pred: [i32; 4],
    eobrun: u32,
    be: usize,
    bit_buffer: Vec<u8>,
}

const MAX_CORR_BITS: usize = 1000;

impl ScanState {
    fn new() -> Self {
        ScanState {
            pred: [0; 4],
            eobrun: 0,
            be: 0,
            bit_buffer: vec![0; MAX_CORR_BITS + 64],
        }
    }

    fn emit_eobrun<S: Sink>(&mut self, s: &mut S, tbl: usize) {
        if self.eobrun > 0 {
            let n = 31 - self.eobrun.leading_zeros(); // floor(log2)
            s.sym(false, tbl, (n << 4) as u8);
            if n > 0 {
                s.bits(self.eobrun, n);
            }
            self.eobrun = 0;
            for i in 0..self.be {
                s.bits(self.bit_buffer[i] as u32, 1);
            }
            self.be = 0;
        }
    }
}

#[inline]
fn emit_value<S: Sink>(s: &mut S, v: i32, n: u32) {
    if n > 0 {
        let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
        s.bits(bits & ((1u32 << n) - 1), n);
    }
}

fn encode_block_sequential<S: Sink>(
    s: &mut S,
    blk: &Block,
    dct: usize,
    act: usize,
    pred: &mut i32,
) {
    let dc = blk[0] as i32;
    let diff = dc - *pred;
    *pred = dc;
    let n = nbits(diff);
    s.sym(true, dct, n as u8);
    emit_value(s, diff, n);
    let mut run = 0u32;
    for k in 1..64 {
        let v = blk[ZIGZAG[k]] as i32;
        if v == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            s.sym(false, act, 0xF0);
            run -= 16;
        }
        let n = nbits(v);
        s.sym(false, act, ((run << 4) | n) as u8);
        emit_value(s, v, n);
        run = 0;
    }
    if run > 0 {
        s.sym(false, act, 0x00);
    }
}

fn encode_dc_first<S: Sink>(s: &mut S, blk: &Block, tbl: usize, al: u32, pred: &mut i32) {
    let v = (blk[0] as i32) >> al;
    let diff = v - *pred;
    *pred = v;
    let n = nbits(diff);
    s.sym(true, tbl, n as u8);
    emit_value(s, diff, n);
}

fn encode_ac_first<S: Sink>(
    s: &mut S,
    st: &mut ScanState,
    blk: &Block,
    tbl: usize,
    ss: usize,
    se: usize,
    al: u32,
) {
    let mut r = 0u32;
    for k in ss..=se {
        let c = blk[ZIGZAG[k]] as i32;
        if c == 0 {
            r += 1;
            continue;
        }
        let (t, t2) = if c < 0 {
            let t = (-c) >> al;
            (t, !t)
        } else {
            let t = c >> al;
            (t, t)
        };
        if t == 0 {
            r += 1;
            continue;
        }
        st.emit_eobrun(s, tbl);
        while r > 15 {
            s.sym(false, tbl, 0xF0);
            r -= 16;
        }
        let n = nbits(t);
        s.sym(false, tbl, ((r << 4) | n) as u8);
        s.bits((t2 as u32) & ((1 << n) - 1), n);
        r = 0;
    }
    if r > 0 {
        st.eobrun += 1;
        if st.eobrun == 0x7FFF {
            st.emit_eobrun(s, tbl);
        }
    }
}

fn encode_ac_refine<S: Sink>(
    s: &mut S,
    st: &mut ScanState,
    blk: &Block,
    tbl: usize,
    ss: usize,
    se: usize,
    al: u32,
) {
    let mut absv = [0i32; 64];
    let mut eob = 0usize;
    for k in ss..=se {
        let t = (blk[ZIGZAG[k]] as i32).abs() >> al;
        absv[k] = t;
        if t == 1 {
            eob = k;
        }
    }
    let mut r = 0u32;
    let mut br_start = st.be;
    let mut br = 0usize;
    for k in ss..=se {
        let t = absv[k];
        if t == 0 {
            r += 1;
            continue;
        }
        while r > 15 && k <= eob {
            st.emit_eobrun(s, tbl);
            s.sym(false, tbl, 0xF0);
            r -= 16;
            for i in 0..br {
                s.bits(st.bit_buffer[br_start + i] as u32, 1);
            }
            br_start = 0;
            br = 0;
        }
        if t > 1 {
            st.bit_buffer[br_start + br] = (t & 1) as u8;
            br += 1;
            continue;
        }
        st.emit_eobrun(s, tbl);
        s.sym(false, tbl, ((r << 4) | 1) as u8);
        s.bits(if blk[ZIGZAG[k]] < 0 { 0 } else { 1 }, 1);
        for i in 0..br {
            s.bits(st.bit_buffer[br_start + i] as u32, 1);
        }
        br_start = 0;
        br = 0;
        r = 0;
    }
    if r > 0 || br > 0 {
        st.eobrun += 1;
        // keep any pending correction bits contiguous at the start of the buffer
        if br_start != st.be {
            for i in 0..br {
                st.bit_buffer[st.be + i] = st.bit_buffer[br_start + i];
            }
        }
        st.be += br;
        if st.eobrun == 0x7FFF || st.be > MAX_CORR_BITS - 64 + 1 {
            st.emit_eobrun(s, tbl);
        }
    }
}

fn dc_tbl(ci: usize) -> usize {
    if ci == 0 { 0 } else { 1 }
}

/// Run one scan through a sink.
fn run_scan<S: Sink>(img: &JpegImage, scan: &Scan, progressive: bool, s: &mut S) {
    let mut st = ScanState::new();
    let single = scan.comps.len() == 1;
    let do_block = |s: &mut S, st: &mut ScanState, blk: &Block, si: usize, ci: usize| {
        let t = dc_tbl(ci);
        if !progressive {
            encode_block_sequential(s, blk, t, t, &mut st.pred[si]);
        } else if scan.ss == 0 {
            if scan.ah == 0 {
                encode_dc_first(s, blk, t, scan.al, &mut st.pred[si]);
            } else {
                s.bits(((blk[0] as i32 >> scan.al) & 1) as u32, 1);
            }
        } else if scan.ah == 0 {
            encode_ac_first(s, st, blk, t, scan.ss, scan.se, scan.al);
        } else {
            encode_ac_refine(s, st, blk, t, scan.ss, scan.se, scan.al);
        }
    };
    if single {
        let ci = scan.comps[0];
        let c = &img.components[ci];
        for by in 0..c.height_in_blocks {
            for bx in 0..c.width_in_blocks {
                do_block(s, &mut st, c.block(bx, by), 0, ci);
            }
        }
    } else {
        for my in 0..img.mcus_y() {
            for mx in 0..img.mcus_x() {
                for (si, &ci) in scan.comps.iter().enumerate() {
                    let c = &img.components[ci];
                    // libjpeg (jctrans.c): blocks outside the image are dummies with
                    // zero AC and the DC of the preceding block of this MCU.
                    let mut last_dc: i16 = 0;
                    for v in 0..c.v {
                        for h in 0..c.h {
                            let (bx, by) = (mx * c.h + h, my * c.v + v);
                            if bx < c.width_in_blocks && by < c.height_in_blocks {
                                let b = c.block(bx, by);
                                last_dc = b[0];
                                do_block(s, &mut st, b, si, ci);
                            } else {
                                let mut b = [0i16; 64];
                                b[0] = last_dc;
                                do_block(s, &mut st, &b, si, ci);
                            }
                        }
                    }
                }
            }
        }
    }
    if progressive && scan.ss > 0 {
        st.emit_eobrun(s, dc_tbl(scan.comps[0]));
    }
}

fn progression_script(ncomp: usize) -> Vec<Scan> {
    let sc = |comps: Vec<usize>, ss, se, ah, al| Scan {
        comps,
        ss,
        se,
        ah,
        al,
    };
    let all: Vec<usize> = (0..ncomp).collect();
    let mut v = Vec::new();
    if ncomp == 3 {
        v.push(sc(all.clone(), 0, 0, 0, 1));
        v.push(sc(vec![0], 1, 5, 0, 2));
        v.push(sc(vec![2], 1, 63, 0, 1));
        v.push(sc(vec![1], 1, 63, 0, 1));
        v.push(sc(vec![0], 6, 63, 0, 2));
        v.push(sc(vec![0], 1, 63, 2, 1));
        v.push(sc(all, 0, 0, 1, 0));
        v.push(sc(vec![2], 1, 63, 1, 0));
        v.push(sc(vec![1], 1, 63, 1, 0));
        v.push(sc(vec![0], 1, 63, 1, 0));
    } else {
        v.push(sc(all.clone(), 0, 0, 0, 1));
        for c in 0..ncomp {
            v.push(sc(vec![c], 1, 5, 0, 2));
        }
        for c in 0..ncomp {
            v.push(sc(vec![c], 6, 63, 0, 2));
        }
        for c in 0..ncomp {
            v.push(sc(vec![c], 1, 63, 2, 1));
        }
        v.push(sc(all, 0, 0, 1, 0));
        for c in 0..ncomp {
            v.push(sc(vec![c], 1, 63, 1, 0));
        }
    }
    v
}

fn put_marker(out: &mut Vec<u8>, m: u8, payload: &[u8]) {
    out.push(0xFF);
    out.push(m);
    let len = payload.len() + 2;
    out.push((len >> 8) as u8);
    out.push(len as u8);
    out.extend_from_slice(payload);
}

fn write_dht(out: &mut Vec<u8>, class: u8, id: usize, spec: &HuffSpec) {
    let mut p = Vec::with_capacity(17 + spec.vals.len());
    p.push((class << 4) | id as u8);
    p.extend_from_slice(&spec.bits[1..17]);
    p.extend_from_slice(&spec.vals);
    put_marker(out, 0xC4, &p);
}

/// Encode the image to a JPEG byte stream, laid out exactly like IJG libjpeg 8
/// does in transcoding mode with `optimize_coding` (one DQT/DHT segment per
/// table, tables emitted in component order, per-scan optimal Huffman tables).
pub fn encode(img: &JpegImage, opts: &EncodeOptions) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 << 20);
    out.extend_from_slice(&[0xFF, 0xD8]);
    for seg in &img.segments {
        put_marker(&mut out, seg.marker, &seg.data);
    }

    // DQT, one segment per table, in order of first use by a component
    let mut sent = [false; 4];
    let mut wide = false;
    for c in &img.components {
        let i = c.tq;
        if sent[i] {
            continue;
        }
        sent[i] = true;
        let t = img.qtables[i].as_ref().expect("quant table");
        let w = t.iter().any(|&q| q > 255);
        wide |= w;
        let mut p = vec![((w as u8) << 4) | i as u8];
        for k in 0..64 {
            let q = t[ZIGZAG[k]];
            if w {
                p.push((q >> 8) as u8);
            }
            p.push(q as u8);
        }
        put_marker(&mut out, 0xDB, &p);
    }

    // SOF
    let sof = if opts.progressive {
        0xC2
    } else if wide {
        0xC1
    } else {
        0xC0
    };
    let mut p = vec![
        8,
        (img.height >> 8) as u8,
        img.height as u8,
        (img.width >> 8) as u8,
        img.width as u8,
    ];
    p.push(img.components.len() as u8);
    for c in &img.components {
        p.push(c.id);
        p.push(((c.h as u8) << 4) | c.v as u8);
        p.push(c.tq as u8);
    }
    put_marker(&mut out, sof, &p);

    let scans = if opts.progressive {
        progression_script(img.components.len())
    } else {
        let blocks: usize = img.components.iter().map(|c| c.h * c.v).sum();
        if img.components.len() <= 4 && blocks <= 10 {
            vec![Scan {
                comps: (0..img.components.len()).collect(),
                ss: 0,
                se: 63,
                ah: 0,
                al: 0,
            }]
        } else {
            (0..img.components.len())
                .map(|c| Scan {
                    comps: vec![c],
                    ss: 0,
                    se: 63,
                    ah: 0,
                    al: 0,
                })
                .collect()
        }
    };

    for scan in &scans {
        // pass 1: gather statistics
        let mut stats = Stats {
            dc: [[0; 257]; 4],
            ac: [[0; 257]; 4],
        };
        run_scan(img, scan, opts.progressive, &mut stats);

        let uses_dc = !opts.progressive || (scan.ss == 0 && scan.ah == 0);
        let uses_ac = !opts.progressive || scan.se != 0;
        let mut dc_specs: [Option<HuffSpec>; 4] = Default::default();
        let mut ac_specs: [Option<HuffSpec>; 4] = Default::default();
        // DHT segments: for each component, DC then AC (each table once per scan)
        for &ci in &scan.comps {
            let t = dc_tbl(ci);
            if uses_dc && dc_specs[t].is_none() {
                let spec = gen_optimal_table(&stats.dc[t]);
                write_dht(&mut out, 0, t, &spec);
                dc_specs[t] = Some(spec);
            }
            if uses_ac && ac_specs[t].is_none() {
                let spec = gen_optimal_table(&stats.ac[t]);
                write_dht(&mut out, 1, t, &spec);
                ac_specs[t] = Some(spec);
            }
        }

        // SOS (table selectors as written by libjpeg 8)
        let mut p = vec![scan.comps.len() as u8];
        for &ci in &scan.comps {
            let mut td = dc_tbl(ci) as u8;
            let mut ta = dc_tbl(ci) as u8;
            if opts.progressive {
                if scan.ss == 0 {
                    ta = 0;
                    if scan.ah != 0 {
                        td = 0;
                    }
                } else {
                    td = 0;
                }
            }
            p.push(img.components[ci].id);
            p.push((td << 4) | ta);
        }
        p.push(scan.ss as u8);
        p.push(scan.se as u8);
        p.push(((scan.ah as u8) << 4) | scan.al as u8);
        put_marker(&mut out, 0xDA, &p);

        // pass 2: emit
        let dc_enc: [Option<HuffEncoder>; 4] =
            std::array::from_fn(|i| dc_specs[i].as_ref().map(HuffEncoder::new));
        let ac_enc: [Option<HuffEncoder>; 4] =
            std::array::from_fn(|i| ac_specs[i].as_ref().map(HuffEncoder::new));
        let mut em = Emit {
            w: BitWriter::new(&mut out),
            dc: &dc_enc,
            ac: &ac_enc,
        };
        run_scan(img, scan, opts.progressive, &mut em);
        em.w.flush();
    }

    out.extend_from_slice(&[0xFF, 0xD9]);
    if opts.keep_trailer {
        out.extend_from_slice(&img.trailer);
    }
    out
}
