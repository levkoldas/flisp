use flisp_common::artifact_output::StagedArtifact;
use flisp_common::{Fingerprint, Sha256};
use flisp_runtime::NativeProgram;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
const MAGIC: [u8; 16] = *b"FlispBundle\0\r\n\x1a\n";
const FOOTER_LEN: usize = 4 + 32 + MAGIC.len();

pub fn write_executable(path: &Path, image: &NativeProgram) -> Result<(), String> {
    let payload = image.encode();
    let len = u32::try_from(payload.len()).map_err(|_| "bundle payload is too large")?;
    let digest = payload_checksum(&payload);
    let runtime = std::env::current_exe().map_err(|e| format!("locate Flisp executable: {e}"))?;
    let mut out = std::fs::read(&runtime).map_err(|e| format!("read Flisp executable: {e}"))?;
    out.reserve(payload.len() + FOOTER_LEN);
    out.extend_from_slice(&payload);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&digest.0);
    out.extend_from_slice(&MAGIC);
    StagedArtifact::write(path, &out, true)?.publish()?;
    Ok(())
}

pub fn read_current_executable() -> Result<Option<NativeProgram>, String> {
    let path = std::env::current_exe().map_err(|e| format!("locate Flisp executable: {e}"))?;
    let mut file = File::open(path).map_err(|e| format!("open Flisp executable: {e}"))?;
    read_payload(&mut file).map_err(|e| format!("invalid Flisp bundle: {e}"))
}

// The OS loads the runtime as usual; the native program, constants and fixups live at EOF.
fn read_payload(file: &mut File) -> Result<Option<NativeProgram>, String> {
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if file_len < FOOTER_LEN as u64 {
        return Ok(None);
    }
    file.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
        .map_err(|e| e.to_string())?;
    let mut footer = [0u8; FOOTER_LEN];
    file.read_exact(&mut footer).map_err(|e| e.to_string())?;
    if footer[36..] != MAGIC {
        return Ok(None);
    }
    let len = u32::from_le_bytes(footer[..4].try_into().unwrap()) as u64;
    let start = file_len
        .checked_sub(FOOTER_LEN as u64 + len)
        .filter(|&start| start > 0)
        .ok_or("payload length exceeds executable size")?;
    file.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
    let mut payload = Vec::new();
    file.take(len).read_to_end(&mut payload).map_err(|e| e.to_string())?;
    if payload.len() as u64 != len || payload_checksum(&payload).0 != footer[4..36] {
        return Err("payload checksum mismatch".into());
    }
    NativeProgram::decode(&payload).map(Some)
}

fn payload_checksum(payload: &[u8]) -> Fingerprint {
    // Bind the content checksum to the kind of artifact it frames.
    let mut hash = Sha256::new();
    hash.update(&MAGIC);
    hash.update(payload);
    hash.finalize()
}

