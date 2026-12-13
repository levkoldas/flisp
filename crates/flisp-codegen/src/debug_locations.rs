use crate::dwarf::{DebugCfi, DebugLoc, DebugType, DebugVar};
use crate::elf::{DebugInlineRange, DebugLine, DebugLineSequence};
use flisp_common::{InlineFrameId, LineCol, OriginId, OriginTable, SourceMap};
use flisp_ir::{
    PackageDebugFunction, PackageDebugInfo, PackageDebugInline, PackageDebugLine, PackageDebugVar,
};
use std::collections::HashMap;
use std::ops::Range;

#[derive(Clone, Copy)]
pub struct DebugSources<'a> {
    pub sources: &'a SourceMap,
    pub origins: &'a OriginTable,
}

impl<'a> DebugSources<'a> {
    fn position(self, origin: OriginId) -> Option<(&'a str, LineCol)> {
        let span = self.origins.primary_span(origin);
        let file = self.sources.get(span.file)?;
        file.src.is_char_boundary(span.start as usize)
            .then(|| (file.name.as_str(), file.line_col(span.start)))
    }
}

#[derive(Clone, Debug)]
struct OwnedDebugVar {
    name: String,
    ty: DebugType,
    loc: DebugLoc,
    live_range: Option<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct FunctionLocations {
    name: String,
    params: Vec<String>,
    typed_params: Vec<OwnedDebugVar>,
    locals: Vec<OwnedDebugVar>,
    has_frame_pointer: bool,
    frame_size: u32,
    prolog_alloc_offset: u8,
    fp_set_offset: u8,
    pre_fp_alloc: u32,
    pre_fp_alloc_offset: u8,
    saved_regs: Vec<(u8, u8, i32)>,
    code: Range<usize>,
    rows: Range<usize>,
}

/// Offsets in emitted code. Omitted for builds without source debugging.
#[derive(Clone, Debug, Default)]
pub(crate) struct CodeLocations {
    rows: Vec<(Range<usize>, OriginId)>,
    functions: Vec<FunctionLocations>,
}

impl CodeLocations {
    pub(crate) fn begin_function(&mut self, name: &str, params: &[String], start: usize) {
        let first = self.rows.len();
        self.functions.push(FunctionLocations {
            name: name.to_owned(),
            params: params.to_vec(),
            typed_params: Vec::new(),
            locals: Vec::new(),
            has_frame_pointer: false,
            frame_size: 0,
            prolog_alloc_offset: 0,
            fp_set_offset: 0,
            pre_fp_alloc: 0,
            pre_fp_alloc_offset: 0,
            saved_regs: Vec::new(),
            code: start..start,
            rows: first..first,
        });
    }

    pub(crate) fn set_frame_pointer(&mut self, has_frame_pointer: bool) {
        if let Some(function) = self.functions.last_mut() {
            function.has_frame_pointer = has_frame_pointer;
        }
    }

    pub(crate) fn set_cfi(&mut self, frame_size: u32, prolog_alloc_offset: u8, saved_regs: Vec<(u8, u8, i32)>) {
        self.set_cfi_full(frame_size, prolog_alloc_offset, 0, 0, 0, saved_regs);
    }

    pub(crate) fn set_cfi_full(
        &mut self,
        frame_size: u32,
        prolog_alloc_offset: u8,
        fp_set_offset: u8,
        pre_fp_alloc: u32,
        pre_fp_alloc_offset: u8,
        saved_regs: Vec<(u8, u8, i32)>,
    ) {
        if let Some(function) = self.functions.last_mut() {
            function.frame_size = frame_size;
            function.prolog_alloc_offset = prolog_alloc_offset;
            function.fp_set_offset = fp_set_offset;
            function.pre_fp_alloc = pre_fp_alloc;
            function.pre_fp_alloc_offset = pre_fp_alloc_offset;
            function.saved_regs = saved_regs;
        }
    }

    pub(crate) fn add_typed_param(&mut self, name: &str, ty: DebugType, loc: DebugLoc) {
        if let Some(function) = self.functions.last_mut() {
            function.typed_params.push(OwnedDebugVar {
                name: name.to_owned(),
                ty,
                loc,
                live_range: None,
            });
        }
    }

    pub(crate) fn add_local(&mut self, name: &str, ty: DebugType, loc: DebugLoc) {
        if let Some(function) = self.functions.last_mut() {
            function.locals.push(OwnedDebugVar {
                name: name.to_owned(),
                ty,
                loc,
                live_range: None,
            });
        }
    }

    pub(crate) fn add_local_ranged(
        &mut self,
        name: &str,
        ty: DebugType,
        loc: DebugLoc,
        live_range: Option<(usize, usize)>,
    ) {
        if let Some(function) = self.functions.last_mut() {
            function.locals.push(OwnedDebugVar {
                name: name.to_owned(),
                ty,
                loc,
                live_range,
            });
        }
    }

    pub(crate) fn record(&mut self, start: usize, end: usize, origin: OriginId) {
        if start >= end || origin == OriginId::DUMMY {
            return;
        }
        if self.functions.last().expect("recording a function").rows.start < self.rows.len()
            && let Some((range, previous)) = self.rows.last_mut()
            && range.end == start && *previous == origin
        {
            range.end = end;
        } else {
            self.rows.push((start..end, origin));
        }
    }

    pub(crate) fn frame_at(&self, offset: usize) -> Option<(&str, OriginId)> {
        let index = self.functions.partition_point(|f| f.code.start <= offset).checked_sub(1)?;
        let function = &self.functions[index];
        if !function.code.contains(&offset) {
            return None;
        }
        let rows = &self.rows[function.rows.clone()];
        let origin = rows.partition_point(|(range, _)| range.start <= offset).checked_sub(1)
            .and_then(|index| rows.get(index))
            .filter(|(range, _)| range.contains(&offset))
            .map_or(OriginId::DUMMY, |(_, origin)| *origin);
        Some((&function.name, origin))
    }

    pub(crate) fn end_function(&mut self, end: usize) {
        let function = self.functions.last_mut().expect("finishing a function");
        function.rows.end = self.rows.len();
        function.code.end = end;
    }

    /// Rebase the most recently emitted function when its container offset
    /// was not known until after its body and encoded length were emitted.
    pub(crate) fn rebase_last_function(&mut self, base: usize) {
        let function = self.functions.last_mut().expect("rebasing an emitted function");
        function.code.start += base;
        function.code.end += base;
        for (range, _) in &mut self.rows[function.rows.clone()] {
            range.start += base;
            range.end += base;
        }
        for v in function.typed_params.iter_mut().chain(function.locals.iter_mut()) {
            if let Some((s, e)) = &mut v.live_range {
                *s += base;
                *e += base;
            }
        }
    }

    pub(crate) fn with_resolved<R>(
        &self,
        base: usize,
        debug: DebugSources<'_>,
        emit: impl FnOnce(&[DebugLineSequence<'_>]) -> R,
    ) -> R {
        let mut rows = Vec::with_capacity(self.rows.len());
        let mut resolved = Vec::with_capacity(self.functions.len());
        let mut indices = HashMap::new();
        for function in &self.functions {
            let first = rows.len();
            let mut scopes: Vec<InlineRanges<'_>> = Vec::new();
            indices.clear();
            for (code, origin) in &self.rows[function.rows.clone()] {
                let start = base + code.start;
                let end = base + code.end;
                if let Some((file, pos)) = debug.position(*origin) {
                    rows.push(DebugLine { offset: start, file, line: pos.line, column: pos.col });
                }
                let mut parent = None;
                debug.origins.visit_inline_frames(*origin, |id: InlineFrameId, frame| {
                    let Some((call_file, call_pos)) = debug.position(frame.call) else { return };
                    let index = *indices.entry((parent, id)).or_insert_with(|| {
                        let index = scopes.len();
                        scopes.push(InlineRanges {
                            function: &frame.function, call_file, call_pos, parent, ranges: Vec::new(),
                        });
                        index
                    });
                    let ranges = &mut scopes[index].ranges;
                    if let Some(last) = ranges.last_mut() && last.end == start {
                        last.end = end;
                    } else {
                        ranges.push(start..end);
                    }
                    parent = Some(index);
                });
            }
            resolved.push((first..rows.len(), scopes));
        }
        let ranges: Vec<Vec<_>> = resolved.iter().map(|(_, scopes)| scopes.iter().map(|scope| DebugInlineRange {
            function: scope.function,
            call_file: scope.call_file,
            call_line: scope.call_pos.line,
            call_column: scope.call_pos.col,
            parent: scope.parent,
            ranges: &scope.ranges,
        }).collect()).collect();
        let param_slices: Vec<Vec<&str>> = self.functions
            .iter()
            .map(|f| f.params.iter().map(String::as_str).collect())
            .collect();
        let typed_param_slices: Vec<Vec<DebugVar<'_>>> = self.functions
            .iter()
            .map(|f| {
                f.typed_params
                    .iter()
                    .map(|v| DebugVar {
                        name: v.name.as_str(),
                        ty: v.ty,
                        loc: v.loc,
                        live_range: v.live_range.map(|(s, e)| (base + s, base + e)),
                    })
                    .collect()
            })
            .collect();
        let local_slices: Vec<Vec<DebugVar<'_>>> = self.functions
            .iter()
            .map(|f| {
                f.locals
                    .iter()
                    .map(|v| DebugVar {
                        name: v.name.as_str(),
                        ty: v.ty,
                        loc: v.loc,
                        live_range: v.live_range.map(|(s, e)| (base + s, base + e)),
                    })
                    .collect()
            })
            .collect();
        let sequences: Vec<_> = self.functions
            .iter()
            .enumerate()
            .map(|(idx, function)| {
                let (ref range, _) = resolved[idx];
                DebugLineSequence {
                    name: &function.name,
                    params: &param_slices[idx],
                    typed_params: &typed_param_slices[idx],
                    locals: &local_slices[idx],
                    has_frame_pointer: function.has_frame_pointer,
                    cfi: DebugCfi {
                        frame_size: function.frame_size,
                        prolog_alloc_offset: function.prolog_alloc_offset,
                        fp_set_offset: function.fp_set_offset,
                        pre_fp_alloc: function.pre_fp_alloc,
                        pre_fp_alloc_offset: function.pre_fp_alloc_offset,
                        saved_regs: &function.saved_regs,
                    },
                    start_offset: base + function.code.start,
                    end_offset: base + function.code.end,
                    rows: &rows[range.clone()],
                    inline: &ranges[idx],
                }
            })
            .collect();
        emit(&sequences)
    }

    pub(crate) fn to_package_debug<'a>(&self, debug: DebugSources<'a>) -> PackageDebugInfo {
        let mut files: Vec<String> = Vec::new();
        let mut file_ids: HashMap<&'a str, u32> = HashMap::new();
        let mut intern_file = |path: &'a str| -> u32 {
            if let Some(&id) = file_ids.get(path) {
                return id;
            }
            let id = files.len() as u32;
            files.push(path.to_owned());
            file_ids.insert(path, id);
            id
        };
        let mut functions = Vec::with_capacity(self.functions.len());
        let mut indices = HashMap::new();
        for function in &self.functions {
            let mut rows = Vec::new();
            let mut scopes: Vec<PackageDebugInline> = Vec::new();
            indices.clear();
            for (code, origin) in &self.rows[function.rows.clone()] {
                let start = code.start as u32;
                let end = code.end as u32;
                if let Some((file, pos)) = debug.position(*origin) {
                    let file_id = intern_file(file);
                    rows.push(PackageDebugLine { offset: start, file: file_id, line: pos.line, column: pos.col });
                }
                let mut parent: Option<u32> = None;
                debug.origins.visit_inline_frames(*origin, |id: InlineFrameId, frame| {
                    let Some((call_file, call_pos)) = debug.position(frame.call) else { return };
                    let call_file_id = intern_file(call_file);
                    let index = *indices.entry((parent, id)).or_insert_with(|| {
                        let index = scopes.len() as u32;
                        scopes.push(PackageDebugInline {
                            function: frame.function.clone(),
                            call_file: call_file_id,
                            call_line: call_pos.line,
                            call_column: call_pos.col,
                            parent,
                            ranges: Vec::new(),
                        });
                        index
                    });
                    let ranges = &mut scopes[index as usize].ranges;
                    if let Some(last) = ranges.last_mut() && last.1 == start {
                        last.1 = end;
                    } else {
                        ranges.push((start, end));
                    }
                    parent = Some(index);
                });
            }
            let encode_var = |v: &OwnedDebugVar| -> PackageDebugVar {
                let ty_tag = match v.ty {
                    DebugType::I64 => 0,
                    DebugType::U64 => 1,
                    DebugType::I32 => 2,
                    DebugType::U32 => 3,
                    DebugType::I16 => 4,
                    DebugType::U16 => 5,
                    DebugType::I8 => 6,
                    DebugType::U8 => 7,
                    DebugType::F64 => 8,
                    DebugType::F32 => 9,
                    DebugType::Bool => 10,
                    DebugType::Char => 11,
                    DebugType::Pointer => 12,
                };
                let (loc_kind, loc_val) = match v.loc {
                    DebugLoc::None => (0, 0),
                    DebugLoc::Reg(r) => (1, i64::from(r)),
                    DebugLoc::Fbreg(off) => (2, off),
                };
                let (live_start, live_end) = v.live_range.map_or((0, 0), |(s, e)| (s as u32, e as u32));
                PackageDebugVar {
                    name: v.name.clone(),
                    ty_tag,
                    loc_kind,
                    loc_val,
                    live_start,
                    live_end,
                }
            };
            functions.push(PackageDebugFunction {
                name: function.name.clone(),
                params: function.params.clone(),
                typed_params: function.typed_params.iter().map(encode_var).collect(),
                locals: function.locals.iter().map(encode_var).collect(),
                has_frame_pointer: function.has_frame_pointer,
                frame_size: function.frame_size,
                prolog_alloc_offset: function.prolog_alloc_offset,
                fp_set_offset: function.fp_set_offset,
                pre_fp_alloc: function.pre_fp_alloc,
                pre_fp_alloc_offset: function.pre_fp_alloc_offset,
                saved_regs: function.saved_regs.clone(),
                start_offset: function.code.start as u32,
                end_offset: function.code.end as u32,
                rows,
                inline: scopes,
            });
        }
        PackageDebugInfo { files, functions }
    }
}

pub(crate) fn with_linked_package_debug<R>(
    entries: &[(&PackageDebugInfo, usize)],
    emit: impl FnOnce(&[DebugLineSequence<'_>]) -> R,
) -> R {
    let mut rows: Vec<DebugLine<'_>> = Vec::new();
    let mut inline_ranges_storage: Vec<Vec<Range<usize>>> = Vec::new();
    let mut fn_meta: Vec<(&str, usize, usize, usize, Range<usize>, Range<usize>, &PackageDebugInfo, &PackageDebugFunction)> = Vec::new();

    for &(info, base) in entries {
        for func in &info.functions {
            let row_start = rows.len();
            for r in &func.rows {
                let file = info.files.get(r.file as usize).map(String::as_str).unwrap_or("");
                rows.push(DebugLine {
                    offset: base + r.offset as usize,
                    file,
                    line: r.line,
                    column: r.column,
                });
            }
            let row_end = rows.len();
            let inl_start = inline_ranges_storage.len();
            for inl in &func.inline {
                let ranges = inl.ranges.iter().map(|&(s, e)| (base + s as usize)..(base + e as usize)).collect();
                inline_ranges_storage.push(ranges);
            }
            let inl_end = inline_ranges_storage.len();
            fn_meta.push((
                &func.name,
                base,
                base + func.start_offset as usize,
                base + func.end_offset as usize,
                row_start..row_end,
                inl_start..inl_end,
                info,
                func,
            ));
        }
    }

    let inlines_per_fn: Vec<Vec<DebugInlineRange<'_>>> = fn_meta
        .iter()
        .map(|(_, _, _, _, _, inl_range, info, func)| {
            func.inline
                .iter()
                .enumerate()
                .map(|(i, inl)| DebugInlineRange {
                    function: &inl.function,
                    call_file: info.files.get(inl.call_file as usize).map(String::as_str).unwrap_or(""),
                    call_line: inl.call_line,
                    call_column: inl.call_column,
                    parent: inl.parent.map(|p| p as usize),
                    ranges: &inline_ranges_storage[inl_range.start + i],
                })
                .collect()
        })
        .collect();

    let param_slices: Vec<Vec<&str>> = fn_meta
        .iter()
        .map(|(_, _, _, _, _, _, _, func)| func.params.iter().map(String::as_str).collect())
        .collect();

    fn decode_var(v: &PackageDebugVar, base: usize) -> DebugVar<'_> {
        let ty = match v.ty_tag {
            0 => DebugType::I64,
            1 => DebugType::U64,
            2 => DebugType::I32,
            3 => DebugType::U32,
            4 => DebugType::I16,
            5 => DebugType::U16,
            6 => DebugType::I8,
            7 => DebugType::U8,
            8 => DebugType::F64,
            9 => DebugType::F32,
            10 => DebugType::Bool,
            11 => DebugType::Char,
            _ => DebugType::Pointer,
        };
        let loc = match v.loc_kind {
            1 => DebugLoc::Reg(v.loc_val as u8),
            2 => DebugLoc::Fbreg(v.loc_val),
            _ => DebugLoc::None,
        };
        let live_range = (v.live_end > v.live_start)
            .then(|| (base + v.live_start as usize, base + v.live_end as usize));
        DebugVar { name: &v.name, ty, loc, live_range }
    }
    let typed_param_slices: Vec<Vec<DebugVar<'_>>> = fn_meta
        .iter()
        .map(|&(_, base, _, _, _, _, _, func)| func.typed_params.iter().map(|v| decode_var(v, base)).collect())
        .collect();
    let local_slices: Vec<Vec<DebugVar<'_>>> = fn_meta
        .iter()
        .map(|&(_, base, _, _, _, _, _, func)| func.locals.iter().map(|v| decode_var(v, base)).collect())
        .collect();

    let sequences: Vec<DebugLineSequence<'_>> = fn_meta
        .iter()
        .enumerate()
        .map(|(i, &(name, _, start_offset, end_offset, ref row_range, _, _, func))| DebugLineSequence {
            name,
            params: &param_slices[i],
            typed_params: &typed_param_slices[i],
            locals: &local_slices[i],
            has_frame_pointer: func.has_frame_pointer,
            cfi: DebugCfi {
                frame_size: func.frame_size,
                prolog_alloc_offset: func.prolog_alloc_offset,
                fp_set_offset: func.fp_set_offset,
                pre_fp_alloc: func.pre_fp_alloc,
                pre_fp_alloc_offset: func.pre_fp_alloc_offset,
                saved_regs: &func.saved_regs,
            },
            start_offset,
            end_offset,
            rows: &rows[row_range.clone()],
            inline: &inlines_per_fn[i],
        })
        .collect();

    emit(&sequences)
}

struct InlineRanges<'a> {
    function: &'a str,
    call_file: &'a str,
    call_pos: LineCol,
    parent: Option<usize>,
    ranges: Vec<Range<usize>>,
}
