use crate::intern::SymbolId;
use std::fmt;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct FileId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Span {
    pub file: FileId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const DUMMY: Span = Span {
        file: FileId(u32::MAX),
        start: 0,
        end: 0,
    };

    #[inline]
    pub fn new(file: FileId, start: u32, end: u32) -> Self {
        Self { file, start, end }
    }

    #[inline]
    pub fn is_dummy(self) -> bool {
        self.file.0 == u32::MAX
    }

    #[inline]
    pub fn merge(self, other: Span) -> Span {
        if self.is_dummy() {
            return other;
        }
        if other.is_dummy() || self.file != other.file {
            return self;
        }
        Span {
            file: self.file,
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LineCol {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column (in UTF-8 scalar values).
    pub col: u32,
}

impl fmt::Display for LineCol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

#[derive(Clone, Debug)]
pub struct SourceFile {
    pub id: FileId,
    pub name: String,
    pub src: String,
    /// Byte offsets where each line starts (always starts with 0).
    line_starts: Vec<u32>,
}

impl SourceFile {
    pub fn new(id: FileId, name: String, src: String) -> Self {
        let mut line_starts = vec![0u32];
        for (idx, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push((idx + 1) as u32);
            }
        }
        Self {
            id,
            name,
            src,
            line_starts,
        }
    }

    /// O(log lines) lookup of 1-based line and column for a byte offset.
    pub fn line_col(&self, byte_offset: u32) -> LineCol {
        let mut clamped = (byte_offset as usize).min(self.src.len());
        while clamped > 0 && !self.src.is_char_boundary(clamped) {
            clamped -= 1;
        }
        let line_idx = match self.line_starts.binary_search(&(clamped as u32)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[line_idx] as usize;
        let col = self.src[line_start..clamped].chars().count() as u32 + 1;
        LineCol {
            line: line_idx as u32 + 1,
            col,
        }
    }

    pub fn line_text(&self, line_1based: u32) -> &str {
        let idx = line_1based.saturating_sub(1) as usize;
        if idx >= self.line_starts.len() {
            return "";
        }
        let start = self.line_starts[idx] as usize;
        let end = if idx + 1 < self.line_starts.len() {
            self.line_starts[idx + 1] as usize
        } else {
            self.src.len()
        };
        self.src[start..end].trim_end_matches(&['\r', '\n'][..])
    }
}

#[derive(Clone, Debug, Default)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self { files: Vec::new() }
    }

    pub fn add_file(&mut self, name: impl Into<String>, src: impl Into<String>) -> FileId {
        let id = FileId(self.files.len() as u32);
        self.files.push(SourceFile::new(id, name.into(), src.into()));
        id
    }

    pub fn get(&self, id: FileId) -> Option<&SourceFile> {
        self.files.get(id.0 as usize)
    }

    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }
}

/// Origin provenance ID tracking source spans through macro expansion and inlining.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct OriginId(pub u32);

impl OriginId {
    pub const DUMMY: OriginId = OriginId(0);
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Origin {
    Source(Span),
    Expanded {
        call_site: Span,
        def_site: Span,
        macro_name: SymbolId,
        parent: OriginId,
    },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct InlineFrameId(pub u32);

#[derive(Clone, Debug)]
pub struct InlineFrame {
    pub function: String,
    pub call: OriginId,
}

#[derive(Copy, Clone, Debug)]
enum OriginEntry {
    Original(Origin),
    Inlined { leaf: OriginId, frame: InlineFrameId },
}

#[derive(Clone, Debug)]
pub struct OriginTable {
    entries: Vec<OriginEntry>,
    inline_frames: Vec<InlineFrame>,
}

impl Default for OriginTable {
    fn default() -> Self {
        Self::new()
    }
}

impl OriginTable {
    pub fn new() -> Self {
        Self {
            entries: vec![OriginEntry::Original(Origin::Source(Span::DUMMY))],
            inline_frames: Vec::new(),
        }
    }

    pub fn push_source(&mut self, span: Span) -> OriginId {
        let id = OriginId(self.entries.len() as u32);
        self.entries.push(OriginEntry::Original(Origin::Source(span)));
        id
    }

    pub fn push_expanded(
        &mut self,
        call_site: Span,
        def_site: Span,
        macro_name: SymbolId,
        parent: OriginId,
    ) -> OriginId {
        let id = OriginId(self.entries.len() as u32);
        self.entries.push(OriginEntry::Original(Origin::Expanded {
            call_site,
            def_site,
            macro_name,
            parent,
        }));
        id
    }

    /// Stores one invocation. The call origin carries the enclosing inline stack.
    pub fn push_inline_frame(&mut self, function: String, call: OriginId) -> InlineFrameId {
        let id = InlineFrameId(self.inline_frames.len() as u32);
        self.inline_frames.push(InlineFrame { function, call });
        id
    }

    /// Associates an original source location with the innermost invocation.
    pub fn push_inlined(&mut self, origin: OriginId, frame: InlineFrameId) -> OriginId {
        let leaf = self.inline_parts(origin).map_or(origin, |(leaf, _)| leaf);
        let id = OriginId(self.entries.len() as u32);
        self.entries.push(OriginEntry::Inlined { leaf, frame });
        id
    }

    /// Allocate a distinct site identity without changing its source or inline context.
    pub fn alias(&mut self, origin: OriginId) -> OriginId {
        let entry = self.entries.get(origin.0 as usize).copied().unwrap_or(self.entries[0]);
        let id = OriginId(self.entries.len() as u32);
        self.entries.push(entry);
        id
    }

    pub fn inline_parts(&self, id: OriginId) -> Option<(OriginId, InlineFrameId)> {
        match self.entries.get(id.0 as usize)? {
            &OriginEntry::Inlined { leaf, frame } => Some((leaf, frame)),
            OriginEntry::Original(_) => None,
        }
    }

    pub fn inline_frame(&self, id: InlineFrameId) -> &InlineFrame {
        &self.inline_frames[id.0 as usize]
    }

    /// Visits the inline stack from the outermost call to the innermost call.
    pub fn visit_inline_frames<'a>(
        &'a self,
        origin: OriginId,
        mut visitor: impl FnMut(InlineFrameId, &'a InlineFrame),
    ) {
        fn visit<'a>(
            table: &'a OriginTable,
            origin: OriginId,
            visitor: &mut impl FnMut(InlineFrameId, &'a InlineFrame),
        ) {
            if let Some((_, id)) = table.inline_parts(origin) {
                let frame = table.inline_frame(id);
                visit(table, frame.call, visitor);
                visitor(id, frame);
            }
        }
        visit(self, origin, &mut visitor);
    }

    pub fn get(&self, id: OriginId) -> Origin {
        match self.entries.get(id.0 as usize) {
            Some(OriginEntry::Original(origin)) => *origin,
            Some(OriginEntry::Inlined { leaf, .. }) => self.get(*leaf),
            None => Origin::Source(Span::DUMMY),
        }
    }

    /// Returns the leaf's macro origin chain from innermost to outermost.
    pub fn chain(&self, mut id: OriginId) -> Vec<Origin> {
        let mut out = Vec::new();
        let mut guard = 0;
        while guard < 128 {
            guard += 1;
            let o = self.get(id);
            out.push(o);
            match o {
                Origin::Source(_) => break,
                Origin::Expanded { parent, .. } => {
                    if parent == id || parent == OriginId::DUMMY {
                        break;
                    }
                    id = parent;
                }
            }
        }
        out
    }

    pub fn primary_span(&self, id: OriginId) -> Span {
        match self.get(id) {
            Origin::Source(s) => s,
            Origin::Expanded { call_site, .. } => call_site,
        }
    }
}
