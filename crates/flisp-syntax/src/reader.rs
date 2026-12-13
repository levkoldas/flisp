use crate::datum::{FloatSuffix, IntSuffix};
use crate::scope::ScopeSet;
use crate::syntax::{Syntax, SyntaxKind};
use flisp_common::{
    BigInt, Diagnostic, DiagnosticBag, FileId, OriginTable, Span, SymbolInterner,
};
use std::sync::Arc;

const MAX_READ_DEPTH: usize = 1024;

struct Reader<'a> {
    file: FileId,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    syms: &'a mut SymbolInterner,
    origins: &'a mut OriginTable,
    diags: &'a mut DiagnosticBag,
}

impl<'a> Reader<'a> {
    fn new(
        file: FileId,
        src: &'a str,
        syms: &'a mut SymbolInterner,
        origins: &'a mut OriginTable,
        diags: &'a mut DiagnosticBag,
    ) -> Self {
        Self {
            file,
            src,
            bytes: src.as_bytes(),
            pos: 0,
            depth: 0,
            syms,
            origins,
            diags,
        }
    }

    #[inline]
    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, delta: usize) -> Option<u8> {
        self.bytes.get(self.pos + delta).copied()
    }

    #[inline]
    fn bump_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn span(&self, start: usize, end: usize) -> Span {
        Span::new(self.file, start as u32, end as u32)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.peek() == Some(b';') {
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            // Nestable block comments #| ... |#
            if self.peek() == Some(b'#') && self.peek_at(1) == Some(b'|') {
                let start = self.pos;
                self.pos += 2;
                let mut depth = 1usize;
                while !self.eof() && depth > 0 {
                    if self.peek() == Some(b'#') && self.peek_at(1) == Some(b'|') {
                        depth += 1;
                        self.pos += 2;
                    } else if self.peek() == Some(b'|') && self.peek_at(1) == Some(b'#') {
                        depth -= 1;
                        self.pos += 2;
                    } else {
                        self.pos += 1;
                    }
                }
                if depth > 0 {
                    self.diags.push(
                        Diagnostic::error("unterminated block comment `#| ... |#`")
                            .with_code("E0001")
                            .with_span(self.span(start, self.pos), "comment starts here"),
                    );
                }
                continue;
            }
            // Datum comment #; <expr>
            if self.peek() == Some(b'#') && self.peek_at(1) == Some(b';') {
                let start = self.pos;
                if self.depth >= MAX_READ_DEPTH {
                    self.pos = self.bytes.len();
                    self.diags.push(
                        Diagnostic::error(format!("maximum syntax nesting depth ({MAX_READ_DEPTH}) exceeded"))
                            .with_code("E0008")
                            .with_span(self.span(start, (start + 2).min(self.bytes.len())), "nesting too deep"),
                    );
                    break;
                }
                self.pos += 2;
                self.depth += 1;
                let prev_diags = self.diags.items().len();
                let skipped = self.read_form();
                self.depth -= 1;
                if skipped.is_none() && self.diags.items().len() == prev_diags {
                    self.diags.push(
                        Diagnostic::error("expected datum after `#;` comment")
                            .with_code("E0003")
                            .with_span(self.span(start, self.pos), "missing commented datum"),
                    );
                }
                continue;
            }
            break;
        }
    }

    fn is_delimiter(b: u8) -> bool {
        matches!(
            b,
            b' ' | b'\t' | b'\r' | b'\n' | b'(' | b')' | b'[' | b']' | b'"' | b';' | b'\'' | b'`' | b','
        )
    }

    fn read_form(&mut self) -> Option<Syntax> {
        self.skip_ws_and_comments();
        let start = self.pos;
        let b = self.peek()?;
        if self.depth >= MAX_READ_DEPTH {
            self.pos = self.bytes.len();
            self.diags.push(
                Diagnostic::error(format!("maximum syntax nesting depth ({MAX_READ_DEPTH}) exceeded"))
                    .with_code("E0008")
                    .with_span(self.span(start, (start + 1).min(self.bytes.len())), "nesting too deep"),
            );
            return None;
        }
        self.depth += 1;
        let res = match b {
            b'(' => self.read_list(b')'),
            b'[' => self.read_list(b']'),
            b')' | b']' => {
                self.pos += 1;
                self.diags.push(
                    Diagnostic::error(format!("unexpected closing delimiter `{}`", b as char))
                        .with_code("E0002")
                        .with_span(self.span(start, self.pos), "unexpected delimiter"),
                );
                None
            }
            b'"' => self.read_string(),
            b'\'' => {
                self.pos += 1;
                self.read_abbrev("quote", start)
            }
            b'`' => {
                self.pos += 1;
                self.read_abbrev("quasiquote", start)
            }
            b',' => {
                self.pos += 1;
                if self.peek() == Some(b'@') {
                    self.pos += 1;
                    self.read_abbrev("unquote-splicing", start)
                } else {
                    self.read_abbrev("unquote", start)
                }
            }
            b'#' => self.read_hash_dispatch(),
            _ => self.read_atom(),
        };
        self.depth -= 1;
        res
    }

    fn read_abbrev(&mut self, head_name: &str, start: usize) -> Option<Syntax> {
        let head_span = self.span(start, self.pos);
        let head_sym = self.syms.intern(head_name);
        let head_origin = self.origins.push_source(head_span);
        let Some(body) = self.read_form() else {
            self.diags.push(
                Diagnostic::error(format!("expected form after `{head_name}` abbreviation"))
                    .with_code("E0003")
                    .with_span(head_span, "abbreviation here"),
            );
            return None;
        };
        let full_span = self.span(start, self.pos);
        let full_origin = self.origins.push_source(full_span);
        let head = Syntax::symbol(head_sym, head_span, head_origin, ScopeSet::empty());
        Some(Syntax::list(
            vec![head, body],
            full_span,
            full_origin,
            ScopeSet::empty(),
        ))
    }

    fn read_hash_dispatch(&mut self) -> Option<Syntax> {
        let start = self.pos;
        self.pos += 1; // skip '#'
        match self.peek() {
            Some(b'\'') => {
                self.pos += 1;
                self.read_abbrev("syntax", start)
            }
            Some(b'`') => {
                self.pos += 1;
                self.read_abbrev("quasisyntax", start)
            }
            Some(b',') => {
                self.pos += 1;
                if self.peek() == Some(b'@') {
                    self.pos += 1;
                    self.read_abbrev("unsyntax-splicing", start)
                } else {
                    self.read_abbrev("unsyntax", start)
                }
            }
            Some(b'\\') => {
                self.pos += 1;
                self.read_char_literal(start)
            }
            Some(b't') if self.peek_at(1).map_or(true, Self::is_delimiter) => {
                self.pos += 1;
                let sp = self.span(start, self.pos);
                let orig = self.origins.push_source(sp);
                Some(Syntax::new(SyntaxKind::Bool(true), sp, orig, ScopeSet::empty()))
            }
            Some(b'f') if self.peek_at(1).map_or(true, Self::is_delimiter) => {
                self.pos += 1;
                let sp = self.span(start, self.pos);
                let orig = self.origins.push_source(sp);
                Some(Syntax::new(SyntaxKind::Bool(false), sp, orig, ScopeSet::empty()))
            }
            Some(b'x' | b'X') => {
                self.pos += 1;
                self.read_radix_int(start, 16)
            }
            Some(b'b' | b'B') => {
                self.pos += 1;
                self.read_radix_int(start, 2)
            }
            Some(b'o' | b'O') => {
                self.pos += 1;
                self.read_radix_int(start, 8)
            }
            _ => {
                // Fall back to treating `#...` as invalid dispatch
                while let Some(c) = self.peek() {
                    if Self::is_delimiter(c) {
                        break;
                    }
                    self.pos += 1;
                }
                self.diags.push(
                    Diagnostic::error(format!(
                        "unknown reader dispatch `{}`",
                        &self.src[start..self.pos]
                    ))
                    .with_code("E0004")
                    .with_span(self.span(start, self.pos), "invalid `#` syntax"),
                );
                None
            }
        }
    }

    fn read_char_literal(&mut self, start: usize) -> Option<Syntax> {
        let name_start = self.pos;
        if self.eof() {
            self.diags.push(
                Diagnostic::error("expected character after `#\\`")
                    .with_code("E0005")
                    .with_span(self.span(start, self.pos), ""),
            );
            return None;
        }
        // Always consume at least one char (handles `#\(`, `#\ `, etc.).
        // If the first character is itself a delimiter, stop immediately so `#\(a`
        // lexes `#\(` followed by `a` instead of eating `a`.
        let first = self.bump_char()?;
        if !(first.is_ascii() && Self::is_delimiter(first as u8)) {
            while let Some(b) = self.peek() {
                if Self::is_delimiter(b) {
                    break;
                }
                self.pos += 1;
            }
        }
        let text = &self.src[name_start..self.pos];
        let ch = if text.chars().count() == 1 {
            first
        } else {
            match text {
                "space" => ' ',
                "newline" => '\n',
                "tab" => '\t',
                "return" => '\r',
                "nul" | "null" => '\0',
                "backslash" => '\\',
                "quote" => '"',
                s if s.starts_with("u{") && s.ends_with('}') => {
                    let hex = &s[2..s.len() - 1];
                    match u32::from_str_radix(hex, 16).ok().and_then(char::from_u32) {
                        Some(c) => c,
                        None => {
                            self.diags.push(
                                Diagnostic::error(format!("invalid unicode scalar `#\\{text}`"))
                                    .with_code("E0005")
                                    .with_span(self.span(start, self.pos), ""),
                            );
                            return None;
                        }
                    }
                }
                _ => {
                    self.diags.push(
                        Diagnostic::error(format!("unknown character name `#\\{text}`"))
                            .with_code("E0005")
                            .with_span(self.span(start, self.pos), ""),
                    );
                    return None;
                }
            }
        };
        let sp = self.span(start, self.pos);
        let orig = self.origins.push_source(sp);
        Some(Syntax::new(SyntaxKind::Char(ch), sp, orig, ScopeSet::empty()))
    }

    fn read_radix_int(&mut self, start: usize, radix: u32) -> Option<Syntax> {
        let dig_start = self.pos;
        while let Some(b) = self.peek() {
            if Self::is_delimiter(b) {
                break;
            }
            self.pos += 1;
        }
        let raw = &self.src[dig_start..self.pos];
        let (digits, suffix) = split_int_suffix(raw, radix);
        let sp = self.span(start, self.pos);
        let unsigned_digits = digits.strip_prefix(['+', '-']).unwrap_or(digits);
        if !valid_int_underscores(unsigned_digits) {
            self.diags.push(
                Diagnostic::error(format!("invalid base-{radix} integer literal: `{raw}`"))
                    .with_code("E0006")
                    .with_span(sp, ""),
            );
            return None;
        }
        match BigInt::parse_radix(digits, radix) {
            Ok(v) => {
                let orig = self.origins.push_source(sp);
                Some(Syntax::new(
                    SyntaxKind::Int(v, suffix),
                    sp,
                    orig,
                    ScopeSet::empty(),
                ))
            }
            Err(e) => {
                self.diags.push(
                    Diagnostic::error(format!("invalid base-{radix} integer literal: {e}"))
                        .with_code("E0006")
                        .with_span(sp, ""),
                );
                None
            }
        }
    }

    fn read_list(&mut self, close: u8) -> Option<Syntax> {
        let start = self.pos;
        self.pos += 1; // skip open paren
        let mut items = Vec::new();
        let mut tail: Option<Syntax> = None;
        let mut had_error = false;

        loop {
            self.skip_ws_and_comments();
            if self.eof() {
                self.diags.push(
                    Diagnostic::error(format!(
                        "unterminated list: expected `{}`",
                        close as char
                    ))
                    .with_code("E0007")
                    .with_span(self.span(start, self.pos), "list opened here"),
                );
                return None;
            }
            if self.peek() == Some(close) {
                self.pos += 1;
                break;
            }
            // Check for dotted pair `.`
            if self.peek() == Some(b'.')
                && self.peek_at(1).map_or(true, Self::is_delimiter)
                && !items.is_empty()
            {
                let dot_start = self.pos;
                self.pos += 1;
                let Some(cdr) = self.read_form() else {
                    self.diags.push(
                        Diagnostic::error("expected tail expression after `.`")
                            .with_code("E0008")
                            .with_span(self.span(dot_start, self.pos), ""),
                    );
                    return None;
                };
                self.skip_ws_and_comments();
                if self.peek() != Some(close) {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "expected `{}` after dotted pair tail",
                            close as char
                        ))
                        .with_code("E0008")
                        .with_span(self.span(start, self.pos), ""),
                    );
                    return None;
                }
                self.pos += 1;
                tail = Some(cdr);
                break;
            }
            let before = self.pos;
            match self.read_form() {
                Some(item) => items.push(item),
                None => {
                    had_error = true;
                    if self.pos == before && !self.eof() && self.peek() != Some(close) {
                        self.bump_char();
                    }
                }
            }
        }
        if had_error {
            return None;
        }

        let sp = self.span(start, self.pos);
        let orig = self.origins.push_source(sp);
        let kind = match tail {
            None if items.is_empty() => SyntaxKind::Nil,
            None => SyntaxKind::List(Arc::from(items)),
            Some(t) => SyntaxKind::DottedList(Arc::from(items), t),
        };
        Some(Syntax::new(kind, sp, orig, ScopeSet::empty()))
    }

    fn read_string(&mut self) -> Option<Syntax> {
        let start = self.pos;
        self.pos += 1; // skip opening '"'
        let mut out = String::new();
        let mut had_escape_error = false;
        while !self.eof() {
            let ch = self.bump_char()?;
            match ch {
                '"' => {
                    if had_escape_error {
                        return None;
                    }
                    let sp = self.span(start, self.pos);
                    let orig = self.origins.push_source(sp);
                    return Some(Syntax::new(
                        SyntaxKind::String(Arc::from(out)),
                        sp,
                        orig,
                        ScopeSet::empty(),
                    ));
                }
                '\\' => {
                    let Some(esc) = self.bump_char() else {
                        break;
                    };
                    match esc {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '\\' => out.push('\\'),
                        '"' => out.push('"'),
                        '0' => out.push('\0'),
                        'x' => {
                            let hex_start = self.pos;
                            for _ in 0..2 {
                                match self.peek() {
                                    Some(b) if b.is_ascii_hexdigit() => {
                                        self.pos += 1;
                                    }
                                    _ => break,
                                }
                            }
                            let hex = &self.src[hex_start..self.pos];
                            if hex.len() == 2 {
                                if let Ok(v) = u8::from_str_radix(hex, 16) {
                                    out.push(v as char);
                                }
                            } else {
                                had_escape_error = true;
                                self.diags.push(
                                    Diagnostic::error(format!("invalid hex escape `\\x{hex}`"))
                                        .with_code("E0009")
                                        .with_span(self.span(hex_start, self.pos), ""),
                                );
                            }
                        }
                        'u' if self.peek() == Some(b'{') => {
                            self.pos += 1;
                            let hex_start = self.pos;
                            while let Some(b) = self.peek() {
                                if b == b'}' || b == b'"' || b == b'\n' || b == b'\r' {
                                    break;
                                }
                                self.pos += 1;
                            }
                            let hex = &self.src[hex_start..self.pos];
                            if self.peek() == Some(b'}') {
                                self.pos += 1;
                                match u32::from_str_radix(hex, 16).ok().and_then(char::from_u32) {
                                    Some(c) => out.push(c),
                                    None => {
                                        had_escape_error = true;
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "invalid unicode escape `\\u{{{hex}}}`"
                                            ))
                                            .with_code("E0009")
                                            .with_span(self.span(hex_start, self.pos), ""),
                                        );
                                    }
                                }
                            } else {
                                had_escape_error = true;
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "unterminated unicode escape `\\u{{{hex}`"
                                    ))
                                    .with_code("E0009")
                                    .with_span(self.span(hex_start, self.pos), ""),
                                );
                            }
                        }
                        other => {
                            had_escape_error = true;
                            self.diags.push(
                                Diagnostic::error(format!("unknown string escape `\\{other}`"))
                                    .with_code("E0009")
                                    .with_span(self.span(start, self.pos), ""),
                            );
                        }
                    }
                }
                c => out.push(c),
            }
        }
        self.diags.push(
            Diagnostic::error("unterminated string literal")
                .with_code("E0009")
                .with_span(self.span(start, self.pos), "string starts here"),
        );
        None
    }

    fn read_atom(&mut self) -> Option<Syntax> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if Self::is_delimiter(b) {
                break;
            }
            self.pos += 1;
        }
        let token = &self.src[start..self.pos];
        let sp = self.span(start, self.pos);
        let orig = self.origins.push_source(sp);

        if token == "true" {
            return Some(Syntax::new(SyntaxKind::Bool(true), sp, orig, ScopeSet::empty()));
        }
        if token == "false" {
            return Some(Syntax::new(SyntaxKind::Bool(false), sp, orig, ScopeSet::empty()));
        }

        // Try numeric literal; tokens starting like numbers must parse as valid numbers
        if let Some(num_kind) = try_parse_number(token) {
            return Some(Syntax::new(num_kind, sp, orig, ScopeSet::empty()));
        }
        let tb = token.as_bytes();
        let looks_numeric = !tb.is_empty()
            && (tb[0].is_ascii_digit()
                || (matches!(tb[0], b'+' | b'-') && tb.len() >= 2 && tb[1].is_ascii_digit()));
        if looks_numeric {
            self.diags.push(
                Diagnostic::error(format!("invalid numeric literal `{token}`"))
                    .with_code("E0006")
                    .with_span(sp, ""),
            );
            return None;
        }

        // Qualified identifier `mod::name` (allow nested module path `a::b::name` -> module=`a::b`, name=`name`)
        if let Some(idx) = token.rfind("::") {
            let mod_part = &token[..idx];
            let name_part = &token[idx + 2..];
            if !mod_part.is_empty() && !name_part.is_empty() {
                let m = self.syms.intern(mod_part);
                let n = self.syms.intern(name_part);
                return Some(Syntax::new(
                    SyntaxKind::QualifiedSymbol { module: m, name: n },
                    sp,
                    orig,
                    ScopeSet::empty(),
                ));
            }
        }

        let sym = self.syms.intern(token);
        Some(Syntax::symbol(sym, sp, orig, ScopeSet::empty()))
    }
}

fn split_int_suffix(raw: &str, radix: u32) -> (&str, IntSuffix) {
    let suffixes: &[(&str, IntSuffix)] = &[
        ("isize", IntSuffix::ISize),
        ("usize", IntSuffix::USize),
        ("i16", IntSuffix::I16),
        ("i32", IntSuffix::I32),
        ("i64", IntSuffix::I64),
        ("u16", IntSuffix::U16),
        ("u32", IntSuffix::U32),
        ("u64", IntSuffix::U64),
        ("i8", IntSuffix::I8),
        ("u8", IntSuffix::U8),
        ("n", IntSuffix::BigInt),
    ];
    for &(suf, kind) in suffixes {
        // In hex, 'n', 'i', 'u' are not hex digits (0-9a-f), so they never conflict!
        let _ = radix;
        if let Some(stem) = raw.strip_suffix(suf) {
            if !stem.is_empty() && stem != "-" && stem != "+" {
                return (stem, kind);
            }
        }
    }
    (raw, IntSuffix::None)
}

fn try_parse_number(token: &str) -> Option<SyntaxKind> {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let first_digit_idx = if matches!(bytes[0], b'+' | b'-') {
        if bytes.len() == 1 {
            return None;
        }
        1
    } else {
        0
    };
    if !bytes[first_digit_idx].is_ascii_digit() {
        return None;
    }

    let sign = if bytes[0] == b'-' { "-" } else { "" };
    let unsigned_part = &token[first_digit_idx..];

    // Prefixed bases: 0x / 0b / 0o
    if let Some(rest) = unsigned_part.strip_prefix("0x").or_else(|| unsigned_part.strip_prefix("0X")) {
        let (digits, suf) = split_int_suffix(rest, 16);
        if digits.starts_with(['+', '-']) || !valid_int_underscores(digits) {
            return None;
        }
        let full = if sign.is_empty() {
            digits.to_owned()
        } else {
            format!("-{digits}")
        };
        if let Ok(v) = BigInt::parse_radix(&full, 16) {
            return Some(SyntaxKind::Int(v, suf));
        }
        return None;
    }
    if let Some(rest) = unsigned_part.strip_prefix("0b").or_else(|| unsigned_part.strip_prefix("0B")) {
        let (digits, suf) = split_int_suffix(rest, 2);
        if digits.starts_with(['+', '-']) || !valid_int_underscores(digits) {
            return None;
        }
        let full = if sign.is_empty() {
            digits.to_owned()
        } else {
            format!("-{digits}")
        };
        if let Ok(v) = BigInt::parse_radix(&full, 2) {
            return Some(SyntaxKind::Int(v, suf));
        }
        return None;
    }
    if let Some(rest) = unsigned_part.strip_prefix("0o").or_else(|| unsigned_part.strip_prefix("0O")) {
        let (digits, suf) = split_int_suffix(rest, 8);
        if digits.starts_with(['+', '-']) || !valid_int_underscores(digits) {
            return None;
        }
        let full = if sign.is_empty() {
            digits.to_owned()
        } else {
            format!("-{digits}")
        };
        if let Ok(v) = BigInt::parse_radix(&full, 8) {
            return Some(SyntaxKind::Int(v, suf));
        }
        return None;
    }

    // Float check: ends in f32/f64 OR contains '.' or 'e'/'E'
    let (float_stem, float_suf) = if let Some(s) = token.strip_suffix("f32") {
        (s, Some(FloatSuffix::F32))
    } else if let Some(s) = token.strip_suffix("f64") {
        (s, Some(FloatSuffix::F64))
    } else if token.contains('.') || token.contains('e') || token.contains('E') {
        (token, Some(FloatSuffix::None))
    } else {
        (token, None)
    };

    if let Some(fsuf) = float_suf {
        if !valid_float_underscores(float_stem) {
            return None;
        }
        let cleaned: String = float_stem.chars().filter(|&c| c != '_').collect();
        if fsuf == FloatSuffix::F32 {
            if let Ok(v) = cleaned.parse::<f32>() {
                return Some(SyntaxKind::Float(v as f64, fsuf));
            }
        } else if let Ok(v) = cleaned.parse::<f64>() {
            return Some(SyntaxKind::Float(v, fsuf));
        }
    }

    // Decimal integer with optional suffix
    let (digits, suf) = split_int_suffix(token, 10);
    let unsigned_dec = digits.strip_prefix(['+', '-']).unwrap_or(digits);
    if !valid_int_underscores(unsigned_dec) {
        return None;
    }
    if let Ok(v) = BigInt::parse_radix(digits, 10) {
        return Some(SyntaxKind::Int(v, suf));
    }
    None
}

fn valid_int_underscores(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes[0] == b'_' || bytes[bytes.len() - 1] == b'_' {
        return false;
    }
    !bytes.windows(2).any(|w| w[0] == b'_' && w[1] == b'_')
}

fn valid_float_underscores(s: &str) -> bool {
    let s = s.strip_prefix(['+', '-']).unwrap_or(s);
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes[0] == b'_' || bytes[bytes.len() - 1] == b'_' {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let prev = bytes[i - 1];
            let next = bytes[i + 1];
            if !prev.is_ascii_digit() || !next.is_ascii_digit() {
                return false;
            }
        }
    }
    true
}

/// Read all top-level forms from a UTF-8 source buffer.
pub fn read_all(
    file: FileId,
    src: &str,
    syms: &mut SymbolInterner,
    origins: &mut OriginTable,
    diags: &mut DiagnosticBag,
) -> Vec<Syntax> {
    let mut reader = Reader::new(file, src, syms, origins, diags);
    let mut forms = Vec::new();
    loop {
        reader.skip_ws_and_comments();
        if reader.eof() {
            break;
        }
        let before = reader.pos;
        match reader.read_form() {
            Some(form) => forms.push(form),
            None => {
                // Only advance if read_form failed without consuming any bytes
                if reader.pos == before && !reader.eof() {
                    reader.bump_char();
                }
            }
        }
    }
    forms
}

/// Read a single form from a UTF-8 source buffer.
pub fn read_one(
    file: FileId,
    src: &str,
    syms: &mut SymbolInterner,
    origins: &mut OriginTable,
    diags: &mut DiagnosticBag,
) -> Option<Syntax> {
    let mut reader = Reader::new(file, src, syms, origins, diags);
    reader.read_form()
}

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::SourceMap;

    #[test]
    fn read_expressions_and_abbreviations() {
        let mut sm = SourceMap::new();
        let src = r#"
            ; line comment
            #| nested #| block |# comment |#
            (defn sum-u64 ((xs (ReadSlice U64))) U64
              (let ((n (length xs)))
                #; (ignored form)
                (call/cc (fn ((k (Continuation U64))) k))))
            '(1 2 . 3)
            #`(if #,test #,@body)
            std::math::sin
            foo$bar
            42u64 123456789012345678901234567890n 3.14f32 #\newline "hi\n\"world\""
        "#;
        let fid = sm.add_file("test.fl", src);
        let mut syms = SymbolInterner::new();
        let mut origins = OriginTable::new();
        let mut diags = DiagnosticBag::new();
        let forms = read_all(fid, src, &mut syms, &mut origins, &mut diags);
        assert!(!diags.has_errors(), "{}", diags.render_all(&sm, Some(&origins), Some(&syms)));
        assert_eq!(forms.len(), 10);
        assert_eq!(forms[1].print(&syms), "(quote (1 2 . 3))");
        assert_eq!(
            forms[2].print(&syms),
            "(quasisyntax (if (unsyntax test) (unsyntax-splicing body)))"
        );
        assert_eq!(forms[3].print(&syms), "std::math::sin");
        assert_eq!(forms[4].print(&syms), "foo$bar");
        assert_eq!(forms[5].print(&syms), "42u64");
        assert_eq!(forms[6].print(&syms), "123456789012345678901234567890n");
    }
}
