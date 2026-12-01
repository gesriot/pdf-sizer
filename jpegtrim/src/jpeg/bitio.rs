//! Entropy-coded segment bit reader / writer (with 0xFF byte stuffing).

/// MSB-first bit reader over entropy-coded data. Stops at markers and
/// then yields zero bits, as libjpeg does.
pub struct BitReader<'a> {
    data: &'a [u8],
    pub pos: usize,
    buf: u64,
    bits: u32,
    marker_hit: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            buf: 0,
            bits: 0,
            marker_hit: false,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits <= 56 {
            let byte = if self.marker_hit || self.pos >= self.data.len() {
                self.marker_hit = true;
                0u8
            } else {
                let b = self.data[self.pos];
                if b == 0xFF {
                    let next = self.data.get(self.pos + 1).copied().unwrap_or(0xD9);
                    if next == 0x00 {
                        self.pos += 2;
                        0xFF
                    } else if next == 0xFF {
                        // fill byte
                        self.pos += 1;
                        continue;
                    } else {
                        self.marker_hit = true;
                        0
                    }
                } else {
                    self.pos += 1;
                    b
                }
            };
            self.buf |= (byte as u64) << (56 - self.bits);
            self.bits += 8;
        }
    }

    #[inline]
    pub fn peek(&mut self, n: u32) -> u32 {
        if self.bits < n {
            self.fill();
        }
        (self.buf >> (64 - n)) as u32
    }

    #[inline]
    pub fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.bits -= n;
    }

    #[inline]
    pub fn get_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.consume(n);
        v
    }

    #[inline]
    pub fn get_bit(&mut self) -> bool {
        self.get_bits(1) != 0
    }

    /// Read `s` bits and sign-extend per JPEG's EXTEND().
    #[inline]
    pub fn receive_extend(&mut self, s: u32) -> i32 {
        if s == 0 {
            return 0;
        }
        let v = self.get_bits(s) as i32;
        if v < (1 << (s - 1)) {
            v - (1 << s) + 1
        } else {
            v
        }
    }

    /// Discard buffered bits and consume the next RSTn marker.
    pub fn restart(&mut self) {
        self.buf = 0;
        self.bits = 0;
        self.marker_hit = false;
        // scan forward to the next marker
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF {
                let m = self.data[self.pos + 1];
                if (0xD0..=0xD7).contains(&m) {
                    self.pos += 2;
                    return;
                }
                if m != 0x00 && m != 0xFF {
                    // some other marker: leave it for the caller
                    return;
                }
            }
            self.pos += 1;
        }
    }

    /// Position of the first marker at or after the current read position.
    pub fn next_marker_pos(&self) -> usize {
        let mut p = self.pos;
        while p + 1 < self.data.len() {
            if self.data[p] == 0xFF {
                let m = self.data[p + 1];
                if m != 0x00 && m != 0xFF && !(0xD0..=0xD7).contains(&m) {
                    return p;
                }
            }
            p += 1;
        }
        self.data.len()
    }
}

/// MSB-first bit writer with 0xFF stuffing.
pub struct BitWriter<'a> {
    pub out: &'a mut Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl<'a> BitWriter<'a> {
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        BitWriter {
            out,
            acc: 0,
            nbits: 0,
        }
    }

    #[inline]
    pub fn put(&mut self, code: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | (code as u64 & ((1u64 << len) - 1));
        self.nbits += len;
        while self.nbits >= 8 {
            let b = (self.acc >> (self.nbits - 8)) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
            self.nbits -= 8;
        }
        self.acc &= (1u64 << self.nbits) - 1;
    }

    /// Pad the last byte with 1-bits.
    pub fn flush(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put((1 << pad) - 1, pad);
        }
    }
}
