use crate::intern::SymbolInterner;
use crate::span::{Origin, OriginId, OriginTable, SourceMap, Span};
use std::fmt::Write;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

#[derive(Clone, Debug)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub is_primary: bool,
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: Option<&'static str>,
    pub message: String,
    pub labels: Vec<Label>,
    pub origin: Option<OriginId>,
    pub notes: Vec<String>,
}

impl Diagnostic {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            origin: None,
            notes: Vec::new(),
        }
    }

    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            origin: None,
            notes: Vec::new(),
        }
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn with_span(mut self, span: Span, msg: impl Into<String>) -> Self {
        if !span.is_dummy() {
            self.labels.push(Label {
                span,
                message: msg.into(),
                is_primary: true,
            });
        }
        self
    }

    pub fn with_secondary(mut self, span: Span, msg: impl Into<String>) -> Self {
        if !span.is_dummy() {
            self.labels.push(Label {
                span,
                message: msg.into(),
                is_primary: false,
            });
        }
        self
    }

    pub fn with_origin(mut self, origin: OriginId) -> Self {
        self.origin = Some(origin);
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn render(
        &self,
        sources: &SourceMap,
        origins: Option<&OriginTable>,
        syms: Option<&SymbolInterner>,
    ) -> String {
        let mut out = String::new();
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        };
        if let Some(code) = self.code {
            let _ = writeln!(out, "{sev}[{code}]: {}", self.message);
        } else {
            let _ = writeln!(out, "{sev}: {}", self.message);
        }

        for label in &self.labels {
            render_span_snippet(&mut out, sources, label.span, &label.message, label.is_primary);
        }

        if let (Some(oid), Some(otable)) = (self.origin, origins) {
            let chain = otable.chain(oid);
            for o in chain {
                if let Origin::Expanded {
                    call_site,
                    def_site,
                    macro_name,
                    ..
                } = o
                {
                    let mname = syms
                        .map(|s| s.resolve(macro_name))
                        .unwrap_or("<macro>");
                    if !call_site.is_dummy() {
                        render_span_snippet(
                            &mut out,
                            sources,
                            call_site,
                            &format!("in expansion of macro `{mname}`"),
                            false,
                        );
                    }
                    if !def_site.is_dummy() {
                        render_span_snippet(
                            &mut out,
                            sources,
                            def_site,
                            &format!("from macro template `{mname}` defined here"),
                            false,
                        );
                    }
                }
            }
            otable.visit_inline_frames(oid, |_, frame| {
                let span = otable.primary_span(frame.call);
                if !span.is_dummy() {
                    render_span_snippet(
                        &mut out,
                        sources,
                        span,
                        &format!("inlined call to `{}`", frame.function),
                        false,
                    );
                }
            });
        }

        for note in &self.notes {
            let _ = writeln!(out, "  = note: {note}");
        }
        out
    }
}

fn render_span_snippet(
    out: &mut String,
    sources: &SourceMap,
    span: Span,
    msg: &str,
    primary: bool,
) {
    let Some(file) = sources.get(span.file) else {
        return;
    };
    let start_lc = file.line_col(span.start);
    let end_lc = file.line_col(span.end.max(span.start));
    let _ = writeln!(out, "  --> {}:{}:{}", file.name, start_lc.line, start_lc.col);
    let line_str = file.line_text(start_lc.line);
    let line_num = start_lc.line.to_string();
    let pad = " ".repeat(line_num.len());
    let _ = writeln!(out, "  {pad} |");
    let _ = writeln!(out, "  {line_num} | {line_str}");
    let caret_start = start_lc.col.saturating_sub(1) as usize;
    let caret_len = if start_lc.line == end_lc.line {
        end_lc.col.saturating_sub(start_lc.col).max(1) as usize
    } else {
        1
    };
    let marker = if primary { '^' } else { '-' };
    let carets: String = std::iter::repeat_n(marker, caret_len).collect();
    let spaces = " ".repeat(caret_start);
    if msg.is_empty() {
        let _ = writeln!(out, "  {pad} | {spaces}{carets}");
    } else {
        let _ = writeln!(out, "  {pad} | {spaces}{carets} {msg}");
    }
}

#[derive(Clone, Debug, Default)]
pub struct DiagnosticBag {
    items: Vec<Diagnostic>,
}

impl DiagnosticBag {
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub fn push(&mut self, d: Diagnostic) {
        self.items.push(d);
    }

    pub fn error(&mut self, msg: impl Into<String>, span: Span) {
        self.items.push(Diagnostic::error(msg).with_span(span, ""));
    }

    pub fn has_errors(&self) -> bool {
        self.items.iter().any(|d| d.severity == Severity::Error)
    }

    pub fn items(&self) -> &[Diagnostic] {
        &self.items
    }

    pub fn extend(&mut self, other: DiagnosticBag) {
        self.items.extend(other.items);
    }

    pub fn render_all(
        &self,
        sources: &SourceMap,
        origins: Option<&OriginTable>,
        syms: Option<&SymbolInterner>,
    ) -> String {
        let mut out = String::new();
        for d in &self.items {
            out.push_str(&d.render(sources, origins, syms));
        }
        out
    }
}
