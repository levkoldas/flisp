use flisp_codegen::verify_elf64;
use flisp_common::TargetTriple;
use std::fmt::Write;

/// Describe the deployed container without executing it or recompiling its source.
pub(super) fn describe(bytes: &[u8]) -> Option<Result<String, String>> {
    if bytes.starts_with(b"\x7fELF") {
        Some(describe_elf(bytes))
    } else if bytes.starts_with(b"MZ") {
        Some(describe_pe(bytes))
    } else if bytes.starts_with(b"\0asm") {
        Some(describe_wasm(bytes))
    } else {
        None
    }
}

fn describe_elf(bytes: &[u8]) -> Result<String, String> {
    let info = verify_elf64(bytes)?;
    let target = if info.machine == 183 { TargetTriple::LinuxAarch64 } else { TargetTriple::LinuxX86_64 };
    Ok(format!("Executable: ELF64\n  Target: {target}\n  Entry address: 0x{:x}\n  Sections: {}\n",
        info.entry_vaddr, info.sections.join(", ")))
}

// https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
fn describe_pe(bytes: &[u8]) -> Result<String, String> {
    let offset = u32::from_le_bytes(*bytes.get(60..).and_then(|b| b.first_chunk()).ok_or("truncated DOS header")?) as usize;
    let pe = bytes.get(offset..).ok_or("PE header offset out of bounds")?;
    let (coff, tail) = pe.split_first_chunk::<24>().ok_or("truncated PE header")?;
    if &coff[..6] != b"PE\0\0\x64\x86" || u16::from_le_bytes([coff[22], coff[23]]) & 0x2002 != 0x0002 {
        return Err("expected an x86-64 PE executable".into());
    }
    let count = u16::from_le_bytes([coff[6], coff[7]]) as usize;
    let sym_offset = u32::from_le_bytes(coff[12..16].try_into().unwrap()) as usize;
    let sym_count = u32::from_le_bytes(coff[16..20].try_into().unwrap()) as usize;
    let strtab = if sym_offset != 0 {
        sym_offset.checked_add(sym_count.saturating_mul(18)).and_then(|start| bytes.get(start..))
    } else {
        None
    };
    let opt_size = u16::from_le_bytes([coff[20], coff[21]]) as usize;
    let (optional, table) = tail.split_at_checked(opt_size).ok_or("truncated PE optional header")?;
    if optional.len() < 112 || !optional.starts_with(&[0x0b, 0x02]) {
        return Err("expected a PE32+ optional header".into());
    }
    let entry = u32::from_le_bytes(optional[16..20].try_into().unwrap());
    let table = table.get(..count * 40).ok_or("truncated PE section table")?;
    let mut names = Vec::with_capacity(count);
    let mut mapped_entry = false;
    for section in table.chunks_exact(40) {
        let word = |offset| u32::from_le_bytes(section[offset..offset + 4].try_into().unwrap());
        let (virtual_size, address, size, file, flags) = (word(8), word(12), word(16), word(20), word(36));
        if size != 0 && u64::from(file) + u64::from(size) > bytes.len() as u64 {
            return Err("PE section contents out of bounds".into());
        }
        mapped_entry |= flags & 0x2000_0000 != 0
            && entry.checked_sub(address).is_some_and(|delta| delta < size && delta < virtual_size);
        let name_len = section[..8].iter().position(|&byte| byte == 0).unwrap_or(8);
        let raw_name = String::from_utf8_lossy(&section[..name_len]);
        let resolved = raw_name.strip_prefix('/')
            .and_then(|digits| digits.parse::<usize>().ok())
            .and_then(|off| strtab?.get(off..))
            .map(|tail| {
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                String::from_utf8_lossy(&tail[..end])
            });
        names.push(resolved.unwrap_or(raw_name));
    }
    if !mapped_entry { return Err("PE entry point is not mapped executable code".into()); }
    Ok(format!("Executable: PE32+\n  Target: {}\n  Entry RVA: 0x{entry:x}\n  Sections: {}\n",
        TargetTriple::WindowsX86_64, names.join(", ")))
}

// A module inspector walks section frames, not function bodies. The engine
// still validates function types, instructions and instantiation.
// https://webassembly.github.io/spec/core/binary/modules.html#sections
fn describe_wasm(bytes: &[u8]) -> Result<String, String> {
    let mut rest = bytes.strip_prefix(b"\0asm\x01\0\0\0").ok_or("invalid WebAssembly module header")?;
    let mut output = format!("Executable: WebAssembly\n  Target: {}\n  Sections:\n", TargetTriple::Wasm32);
    while let Some((&tag, tail)) = rest.split_first() {
        rest = tail;
        let size = wasm_integer(&mut rest)? as usize;
        let (mut data, next) = rest.split_at_checked(size).ok_or("truncated WebAssembly section")?;
        rest = next;
        let label = match tag {
            0 => "custom", 1 => "type", 2 => "import", 3 => "function", 4 => "table", 5 => "memory",
            6 => "global", 7 => "export", 8 => "start", 9 => "element", 10 => "code", 11 => "data",
            12 => "data count", 13 => "tag", _ => return Err(format!("unknown WebAssembly section {tag}")),
        };
        write!(output, "    - {label}: {size} bytes").unwrap();
        if tag == 0 {
            let len = wasm_integer(&mut data)? as usize;
            let name = std::str::from_utf8(data.get(..len).ok_or("truncated WebAssembly custom section name")?)
                .map_err(|_| "invalid WebAssembly custom section name")?;
            write!(output, " ({name:?})").unwrap();
        } else if tag == 8 {
            let function = wasm_integer(&mut data)?;
            if !data.is_empty() { return Err("trailing bytes in WebAssembly start section".into()); }
            write!(output, " (function #{function})").unwrap();
        }
        output.push('\n');
    }
    Ok(output)
}

fn wasm_integer(data: &mut &[u8]) -> Result<u32, String> {
    let mut result = 0;
    for shift in (0..32).step_by(7) {
        let (&byte, tail) = data.split_first().ok_or("truncated WebAssembly integer")?;
        *data = tail;
        if shift == 28 && byte > 15 { return Err("WebAssembly integer exceeds u32".into()); }
        result |= u32::from(byte & 127) << shift;
        if byte & 128 == 0 { return Ok(result); }
    }
    unreachable!("validated final u32 LEB byte")
}
