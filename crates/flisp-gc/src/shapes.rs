use crate::{BuiltInDescs, HeapRef};
use flisp_ir::{DescId, native_bitmap_words};
use std::{collections::HashMap, ops::Deref, sync::Arc};

pub(crate) const METADATA: u64 = 0x00ff_ffff << 8;
const WIDE: u32 = 1 << 23;

pub fn inline_shape(fields: usize, bits: u64) -> Option<u64> {
    (fields < 23 && bits < 1 << fields).then(|| ((1 << fields) | bits) << 8)
}

pub(crate) fn aggregate(desc: DescId) -> bool {
    matches!(desc, BuiltInDescs::NATIVE_RECORD | BuiltInDescs::NATIVE_SUM)
}

pub enum NativeBitmap<'a> {
    Empty,
    Inline(u64),
    Wide(&'a [u64]),
}

impl Deref for NativeBitmap<'_> {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Empty => &[],
            Self::Inline(bits) => std::slice::from_ref(bits),
            Self::Wide(bits) => bits,
        }
    }
}

#[derive(Default)]
pub(crate) struct Shapes {
    index: HashMap<usize, HashMap<Arc<[u64]>, u32>>,
    wide: Vec<WideShape>,
}

pub(crate) enum Trace {
    Leaf,
    Inline(u32),
    Deferred,
}

struct WideShape {
    count: usize,
    mask: Arc<[u64]>,
    leaf: bool,
}

impl Shapes {
    #[inline]
    pub fn validate(count: usize, bitmap: &[u64]) {
        assert_eq!(native_bitmap_words(count), bitmap.len());
        assert!(count.is_multiple_of(64) || bitmap.last().unwrap() >> (count % 64) == 0);
    }

    pub fn encode(&mut self, count: usize, bitmap: &[u64]) -> u64 {
        Self::validate(count, bitmap);
        if let Some(shape) = inline_shape(count, bitmap.first().copied().unwrap_or(0)) {
            return shape;
        }
        let entries = self.index.entry(count).or_default();
        let code = match entries.get(bitmap) {
            Some(&code) => code,
            None => {
                assert!(self.wide.len() < WIDE as usize, "too many native aggregate shapes");
                let mask = Arc::<[u64]>::from(bitmap);
                let code = WIDE | self.wide.len() as u32;
                entries.insert(mask.clone(), code);
                let leaf = mask.iter().all(|&word| word == 0);
                self.wide.push(WideShape { count, mask, leaf });
                code
            }
        };
        u64::from(code) << 8
    }

    #[inline]
    pub fn layout(&self, header: u64) -> (usize, Trace) {
        let code = ((header & METADATA) >> 8) as u32;
        let tag = usize::from(crate::header_desc_id(header) == BuiltInDescs::NATIVE_SUM);
        let (count, trace) = if code >= WIDE {
            let shape = &self.wide[(code - WIDE) as usize];
            (shape.count, if shape.leaf { Trace::Leaf } else { Trace::Deferred })
        } else {
            let count = code.ilog2();
            let mask = (code ^ (1 << count)) << tag;
            (count as usize, if mask == 0 { Trace::Leaf } else { Trace::Inline(mask) })
        };
        (8 * (1 + tag + count), trace)
    }

    #[inline]
    pub fn visit_pointers(&self, header: u64, mut visit: impl FnMut(usize)) {
        let mut code = ((header & METADATA) >> 8) as u32;
        if code >= WIDE {
            for index in flisp_ir::native_pointer_indices(&self.wide[(code - WIDE) as usize].mask) {
                visit(index);
            }
        } else {
            while code & code.wrapping_sub(1) != 0 {
                visit(code.trailing_zeros() as usize);
                code &= code - 1;
            }
        }
    }

    #[inline]
    pub fn decode(&self, header: u64) -> (usize, NativeBitmap<'_>) {
        let code = ((header & METADATA) >> 8) as u32;
        if code >= WIDE {
            let shape = &self.wide[(code - WIDE) as usize];
            (shape.count, NativeBitmap::Wide(&shape.mask))
        } else if code == 1 {
            (0, NativeBitmap::Empty)
        } else {
            let count = code.ilog2();
            (count as usize, NativeBitmap::Inline(u64::from(code ^ (1 << count))))
        }
    }

    #[inline]
    pub fn data(obj: HeapRef, desc: DescId) -> *mut u64 {
        obj.payload_ptr().cast::<u64>().wrapping_add(usize::from(desc == BuiltInDescs::NATIVE_SUM))
    }
}
