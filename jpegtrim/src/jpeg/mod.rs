//! Minimal JPEG codec operating in the DCT-coefficient domain.
//!
//! Supports 8-bit baseline / extended-sequential / progressive Huffman JPEGs
//! for reading, and baseline or progressive output with optimized Huffman
//! tables for writing. Pixel data is never re-encoded: the transcoder only
//! changes quantization of the existing coefficients (like `jpegtran`).

pub mod bitio;
pub mod decode;
pub mod encode;
pub mod huffman;
pub mod planes;

use std::fmt;

/// Zig-zag index -> natural (row-major) index.
pub const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// One 8x8 block of DCT coefficients in natural (row-major) order.
pub type Block = [i16; 64];

#[derive(Debug)]
pub enum JpegError {
    Format(String),
    Unsupported(String),
    Truncated,
}

impl fmt::Display for JpegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JpegError::Format(s) => write!(f, "malformed JPEG: {s}"),
            JpegError::Unsupported(s) => write!(f, "unsupported JPEG: {s}"),
            JpegError::Truncated => write!(f, "truncated JPEG data"),
        }
    }
}

impl std::error::Error for JpegError {}

pub type Result<T> = std::result::Result<T, JpegError>;

/// A colour component and its coefficient plane.
#[derive(Clone, Debug)]
pub struct Component {
    pub id: u8,
    pub h: usize,
    pub v: usize,
    /// Index of the quantization table (0..4).
    pub tq: usize,
    /// Logical size of the component in blocks (`ceil(comp_px / 8)`).
    pub width_in_blocks: usize,
    pub height_in_blocks: usize,
    /// Allocated (MCU padded) size in blocks.
    pub alloc_w: usize,
    pub alloc_h: usize,
    /// Downsampled component size in pixels.
    pub width_px: usize,
    pub height_px: usize,
    /// Coefficients, `alloc_w * alloc_h` blocks, natural order, *quantized*.
    pub blocks: Vec<Block>,
}

impl Component {
    #[inline]
    pub fn block(&self, bx: usize, by: usize) -> &Block {
        &self.blocks[by * self.alloc_w + bx]
    }
    #[inline]
    pub fn block_mut(&mut self, bx: usize, by: usize) -> &mut Block {
        &mut self.blocks[by * self.alloc_w + bx]
    }
}

/// A marker segment we carry through untouched (APPn, COM).
#[derive(Clone, Debug)]
pub struct Segment {
    pub marker: u8,
    pub data: Vec<u8>,
}

/// A decoded JPEG in coefficient form.
#[derive(Clone, Debug)]
pub struct JpegImage {
    pub width: usize,
    pub height: usize,
    pub components: Vec<Component>,
    /// Quantization tables in natural order.
    pub qtables: [Option<[u16; 64]>; 4],
    pub progressive: bool,
    pub max_h: usize,
    pub max_v: usize,
    /// APPn / COM segments in their original order.
    pub segments: Vec<Segment>,
    /// Bytes after EOI (some cameras append data); kept verbatim.
    pub trailer: Vec<u8>,
}

impl JpegImage {
    pub fn mcus_x(&self) -> usize {
        self.width.div_ceil(8 * self.max_h)
    }
    pub fn mcus_y(&self) -> usize {
        self.height.div_ceil(8 * self.max_v)
    }

    /// Recompute per-component geometry from the frame header fields.
    pub fn setup_geometry(&mut self) {
        let max_h = self.components.iter().map(|c| c.h).max().unwrap_or(1);
        let max_v = self.components.iter().map(|c| c.v).max().unwrap_or(1);
        self.max_h = max_h;
        self.max_v = max_v;
        let mx = self.mcus_x();
        let my = self.mcus_y();
        let (w, hgt) = (self.width, self.height);
        for c in &mut self.components {
            c.width_px = (w * c.h).div_ceil(max_h);
            c.height_px = (hgt * c.v).div_ceil(max_v);
            c.width_in_blocks = c.width_px.div_ceil(8);
            c.height_in_blocks = c.height_px.div_ceil(8);
            c.alloc_w = mx * c.h;
            c.alloc_h = my * c.v;
            if c.blocks.len() != c.alloc_w * c.alloc_h {
                c.blocks = vec![[0i16; 64]; c.alloc_w * c.alloc_h];
            }
        }
    }
}
