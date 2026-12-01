//! Huffman tables: decoding lookup, encoding tables and optimal table generation
//! (the Annex K.2 procedure, as implemented by IJG libjpeg).

use super::bitio::BitReader;
use super::{JpegError, Result};

const LOOKAHEAD: u32 = 9;

/// A Huffman table as it appears in a DHT segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HuffSpec {
    /// `bits[l]` = number of codes of length `l` (index 0 unused).
    pub bits: [u8; 17],
    pub vals: Vec<u8>,
}

impl HuffSpec {
    fn codes(&self) -> Vec<(u8, u16, u8)> {
        // (value, code, length)
        let mut out = Vec::with_capacity(self.vals.len());
        let mut code: u32 = 0;
        let mut k = 0usize;
        for l in 1..=16u8 {
            for _ in 0..self.bits[l as usize] {
                if k < self.vals.len() {
                    out.push((self.vals[k], code as u16, l));
                }
                k += 1;
                code += 1;
            }
            code <<= 1;
        }
        out
    }
}

#[derive(Clone)]
pub struct HuffDecoder {
    lookup: Vec<u16>, // (len << 8) | value, 0 = miss
    maxcode: [i32; 18],
    valoffset: [i32; 17],
    vals: Vec<u8>,
}

impl HuffDecoder {
    pub fn new(spec: &HuffSpec) -> Result<Self> {
        let total: usize = spec.bits[1..].iter().map(|&b| b as usize).sum();
        if total > 256 || total > spec.vals.len() {
            return Err(JpegError::Format("bad Huffman table".into()));
        }
        let mut lookup = vec![0u16; 1 << LOOKAHEAD];
        let mut maxcode = [-1i32; 18];
        let mut valoffset = [0i32; 17];
        let mut code: i32 = 0;
        let mut k: i32 = 0;
        for l in 1..=16usize {
            let n = spec.bits[l] as i32;
            if n > 0 {
                valoffset[l] = k - code;
                for _ in 0..n {
                    if l as u32 <= LOOKAHEAD {
                        let shift = LOOKAHEAD - l as u32;
                        let base = (code as usize) << shift;
                        for e in 0..(1usize << shift) {
                            lookup[base + e] = ((l as u16) << 8) | spec.vals[k as usize] as u16;
                        }
                    }
                    code += 1;
                    k += 1;
                }
                maxcode[l] = code - 1;
            }
            if code > (1 << l) {
                return Err(JpegError::Format("bad Huffman code lengths".into()));
            }
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        Ok(HuffDecoder {
            lookup,
            maxcode,
            valoffset,
            vals: spec.vals.clone(),
        })
    }

    #[inline]
    pub fn decode(&self, r: &mut BitReader) -> Result<u8> {
        let p = r.peek(16);
        let e = self.lookup[(p >> (16 - LOOKAHEAD)) as usize];
        if e != 0 {
            r.consume((e >> 8) as u32);
            return Ok(e as u8);
        }
        for l in (LOOKAHEAD as usize + 1)..=16 {
            let code = (p >> (16 - l)) as i32;
            if code <= self.maxcode[l] {
                r.consume(l as u32);
                let idx = code + self.valoffset[l];
                return self
                    .vals
                    .get(idx as usize)
                    .copied()
                    .ok_or_else(|| JpegError::Format("bad Huffman code".into()));
            }
        }
        Err(JpegError::Format("corrupt Huffman data".into()))
    }
}

#[derive(Clone)]
pub struct HuffEncoder {
    pub code: [u16; 256],
    pub size: [u8; 256],
}

impl HuffEncoder {
    pub fn new(spec: &HuffSpec) -> Self {
        let mut code = [0u16; 256];
        let mut size = [0u8; 256];
        for (v, c, l) in spec.codes() {
            code[v as usize] = c;
            size[v as usize] = l;
        }
        HuffEncoder { code, size }
    }
}

/// Build an optimal (length-limited to 16 bits) Huffman table from symbol
/// frequencies. Port of libjpeg's `jpeg_gen_optimal_table`.
pub fn gen_optimal_table(freq_in: &[u32; 257]) -> HuffSpec {
    const MAX_CLEN: usize = 32;
    let mut freq: [i64; 257] = [0; 257];
    for i in 0..256 {
        freq[i] = freq_in[i] as i64;
    }
    freq[256] = 1; // reserve one code point so no code is all ones
    let mut codesize = [0usize; 257];
    let mut others = [-1i32; 257];

    loop {
        let mut c1: i32 = -1;
        let mut v: i64 = 1_000_000_000_000;
        for i in 0..=256 {
            if freq[i] != 0 && freq[i] <= v {
                v = freq[i];
                c1 = i as i32;
            }
        }
        let mut c2: i32 = -1;
        v = 1_000_000_000_000;
        for i in 0..=256 {
            if freq[i] != 0 && freq[i] <= v && i as i32 != c1 {
                v = freq[i];
                c2 = i as i32;
            }
        }
        if c2 < 0 {
            break;
        }
        let (mut a, mut b) = (c1 as usize, c2 as usize);
        freq[a] += freq[b];
        freq[b] = 0;
        codesize[a] += 1;
        while others[a] >= 0 {
            a = others[a] as usize;
            codesize[a] += 1;
        }
        others[a] = c2;
        codesize[b] += 1;
        while others[b] >= 0 {
            b = others[b] as usize;
            codesize[b] += 1;
        }
    }

    let mut bits = [0i32; MAX_CLEN + 1];
    for &cs in codesize.iter() {
        if cs > 0 {
            bits[cs.min(MAX_CLEN)] += 1;
        }
    }
    // limit code lengths to 16 bits
    let mut i = MAX_CLEN;
    while i > 16 {
        while bits[i] > 0 {
            let mut j = i - 2;
            while bits[j] == 0 {
                j -= 1;
            }
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
        i -= 1;
    }
    // remove the reserved code point
    let mut i = 16;
    while bits[i] == 0 {
        i -= 1;
    }
    bits[i] -= 1;

    let mut out_bits = [0u8; 17];
    for l in 1..=16 {
        out_bits[l] = bits[l] as u8;
    }
    let mut vals = Vec::new();
    for l in 1..=MAX_CLEN {
        for (j, &cs) in codesize.iter().enumerate().take(256) {
            if cs == l {
                vals.push(j as u8);
            }
        }
    }
    HuffSpec {
        bits: out_bits,
        vals,
    }
}

/// Number of bits needed to represent |v| (JPEG magnitude category).
#[inline]
pub fn nbits(v: i32) -> u32 {
    let a = v.unsigned_abs();
    32 - a.leading_zeros()
}
