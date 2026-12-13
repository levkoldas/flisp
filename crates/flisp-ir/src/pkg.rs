use crate::layout::{FieldLayout, ObjectKind, SumEncoding, TypeDescriptor, VariantLayout};
use flisp_common::{EffectSet, Fingerprint, Sha256, TargetTriple};

pub const PKG_MAGIC: [u8; 4] = *b"FLPK";

/// Deterministic 32-bit package namespace tag for Wasm32 `spawn-isolate` site IDs.
/// Encoded into the upper 32 bits of `site_id` (`(tag << 32) | local_site_index`)
/// so multi-package `.flpkg` Wasm links never collide on isolate dispatch IDs.
pub fn wasm_worker_pkg_tag(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in name.as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[derive(Clone, Debug)]
pub struct ExportedSymbol {
    pub name: String,
    pub type_sig: String,
    pub type_contract: Fingerprint,
    pub effects: EffectSet,
    /// This signature can be invoked by the process startup stub.
    pub process_entry: bool,
    /// Native code byte offset, or a function index in a Wasm fragment.
    pub code_offset: u32,
}

impl ExportedSymbol {
    pub fn linkage_signature(&self) -> Fingerprint {
        let mut hash = Sha256::new();
        hash.update_str(&self.type_sig);
        hash.update(&self.type_contract.0);
        hash.update_u32(self.effects.bits().into());
        hash.update(&[self.process_entry as u8]);
        hash.finalize()
    }
}

#[derive(Clone, Debug)]
pub struct ImportedSymbol {
    pub module: String,
    pub name: String,
    pub signature: Fingerprint,
}

#[derive(Clone, Debug)]
pub struct Relocation {
    pub offset: u32,
    pub import: u32,
    pub kind: RelocKind,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum RelocKind {
    X86Rel32 = 1,
    Aarch64Branch26 = 2,
}

/// One native word in a package's zero-initialized data section.
#[derive(Clone, Debug)]
pub struct GlobalSymbol {
    pub name: String,
    pub type_sig: String,
    pub type_contract: Fingerprint,
    pub exported: bool,
}

impl GlobalSymbol {
    pub fn linkage_signature(type_sig: &str, type_contract: Fingerprint) -> Fingerprint {
        let mut hash = Sha256::new();
        hash.update_str("global");
        hash.update_str(type_sig);
        hash.update(&type_contract.0);
        hash.finalize()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataReference {
    Local(u32),
    Import(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct DataRelocation {
    /// Target-specific native address materialization site.
    pub offset: u32,
    pub target: DataReference,
}

#[derive(Clone, Debug)]
pub struct RuntimeDependency {
    pub module: String,
    /// An initializer was present here or in this module's runtime dependency
    /// graph when the importing package was compiled.
    pub initialization_required: bool,
}

#[derive(Clone, Debug)]
pub enum NativeConstant {
    String(String),
    /// Package-local code offset of an entry using the closure calling convention.
    ClosedFunction { entry: u32 },
    /// Arbitrary-precision signed integer in canonical little-endian base-2^32 limbs.
    BigInt { negative: bool, limbs: Vec<u32> },
}

#[derive(Clone, Copy, Debug)]
pub enum NativeReference {
    Constant(u32),
    /// ID of a symbolic native runtime helper, resolved for the target at link time.
    RuntimeHelper(u8),
    /// Image-wide type identity. The linker patches a dense tag into a MOV.
    TypeTag(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct NativeRelocation {
    /// Byte offset of the instruction's displacement or immediate, not its opcode.
    pub offset: u32,
    pub target: NativeReference,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeTypeReference {
    pub shape: Fingerprint,
    pub reference: bool,
    pub family: u8,
    pub callable_effects: Option<EffectSet>,
}

/// Compact per-function Win64 SEH unwind metadata carried in native packages
/// independent of `-g` debug info so linked PE executables always emit `.pdata`.
#[derive(Clone, Debug)]
pub struct PackageUnwindFunction {
    pub start_offset: u32,
    pub end_offset: u32,
    pub prolog_size: u8,
    pub has_frame_pointer: bool,
    pub fp_set_offset: u8,
    pub fp_offset: u8,
    pub pre_fp_alloc: u32,
    pub pre_fp_alloc_offset: u8,
    pub frame_size: u32,
    pub saved_regs: Vec<(u8, u8)>,
}

#[derive(Clone, Debug, Default)]
pub struct NativeObjectData {
    pub constants: Vec<NativeConstant>,
    pub types: Vec<NativeTypeReference>,
    pub relocations: Vec<NativeRelocation>,
    pub unwind_functions: Vec<PackageUnwindFunction>,
}

#[derive(Clone, Debug, Default)]
pub struct PackageDebugInfo {
    pub files: Vec<String>,
    pub functions: Vec<PackageDebugFunction>,
}

#[derive(Clone, Debug)]
pub struct PackageDebugVar {
    pub name: String,
    pub ty_tag: u8,
    pub loc_kind: u8,
    pub loc_val: i64,
    /// Optional bounded live range `[live_start .. live_end)` relative to package code
    /// (`0, 0` means valid across the whole function).
    pub live_start: u32,
    pub live_end: u32,
}

#[derive(Clone, Debug)]
pub struct PackageDebugFunction {
    pub name: String,
    pub params: Vec<String>,
    pub typed_params: Vec<PackageDebugVar>,
    pub locals: Vec<PackageDebugVar>,
    pub has_frame_pointer: bool,
    pub frame_size: u32,
    pub prolog_alloc_offset: u8,
    pub fp_set_offset: u8,
    pub pre_fp_alloc: u32,
    pub pre_fp_alloc_offset: u8,
    pub saved_regs: Vec<(u8, u8, i32)>,
    /// For native objects: byte offset in `native_code`. For Wasm objects: local function index.
    pub start_offset: u32,
    pub end_offset: u32,
    pub rows: Vec<PackageDebugLine>,
    pub inline: Vec<PackageDebugInline>,
}

#[derive(Clone, Copy, Debug)]
pub struct PackageDebugLine {
    pub offset: u32,
    pub file: u32,
    pub line: u32,
    pub column: u32,
}

#[derive(Clone, Debug)]
pub struct PackageDebugInline {
    pub function: String,
    pub call_file: u32,
    pub call_line: u32,
    pub call_column: u32,
    pub parent: Option<u32>,
    pub ranges: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct PackageData {
    pub globals: Vec<GlobalSymbol>,
    pub relocations: Vec<DataRelocation>,
    /// Byte offset (function index for Wasm) of the package's initializer.
    pub initializer: Option<u32>,
    /// Ordinary imports in source order. Compile-time imports become runtime
    /// dependencies only if lowered code references one of their bindings.
    pub runtime_dependencies: Vec<RuntimeDependency>,
    pub native: NativeObjectData,
    pub debug: PackageDebugInfo,
}

#[derive(Clone, Debug)]
pub struct StackMapEntry {
    pub pc_offset: u32,
    /// Frame slot offsets (in bytes from frame pointer) holding live GC references.
    pub live_ref_slots: Vec<i32>,
    /// Register indices holding live GC references at this safepoint.
    pub live_ref_regs: Vec<u8>,
}

/// Native library package (`.flpkg`, Section 5 & Section 7.3).
#[derive(Clone, Debug)]
pub struct Package {
    pub name: String,
    pub target: TargetTriple,
    pub source_fingerprint: Fingerprint,
    pub interface_fingerprint: Fingerprint,
    pub repr_fingerprint: Fingerprint,
    pub exports: Vec<ExportedSymbol>,
    pub imports: Vec<ImportedSymbol>,
    pub descriptors: Vec<TypeDescriptor>,
    pub native_code: Vec<u8>,
    pub relocations: Vec<Relocation>,
    pub stack_maps: Vec<StackMapEntry>,
    pub data: PackageData,
}

impl Package {
    pub fn compute_fingerprints(&mut self, source_fingerprint: Fingerprint) {
        self.source_fingerprint = source_fingerprint;
        self.interface_fingerprint = self.hash_interface();
        self.repr_fingerprint = self.hash_representation();
    }

    fn hash_interface(&self) -> Fingerprint {
        let mut ih = Sha256::new();
        ih.update_str(&self.name);
        for exp in &self.exports {
            ih.update_str(&exp.name);
            ih.update(&exp.linkage_signature().0);
        }
        for global in self.data.globals.iter().filter(|global| global.exported) {
            ih.update_str(&global.name);
            ih.update(&GlobalSymbol::linkage_signature(&global.type_sig, global.type_contract).0);
        }
        ih.finalize()
    }

    fn hash_representation(&self) -> Fingerprint {
        let mut rh = Sha256::new();
        rh.update_str("flisp:register-window:rel32");
        rh.update_str(self.target.triple_str());
        rh.update(&self.interface_fingerprint.0);
        for d in &self.descriptors {
            rh.update_u32(d.id.0);
            rh.update(&d.fingerprint.0);
        }
        rh.update_u64(self.data.globals.len() as u64);
        for global in &self.data.globals {
            rh.update_str(&global.type_sig);
            rh.update(&global.type_contract.0);
        }
        rh.finalize()
    }

    /// Deterministic binary serialization of `.flpkg`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1024);
        out.extend_from_slice(&PKG_MAGIC);
        write_str(&mut out, &self.name);
        write_str(&mut out, self.target.triple_str());
        out.extend_from_slice(&self.source_fingerprint.0);
        out.extend_from_slice(&self.interface_fingerprint.0);
        out.extend_from_slice(&self.repr_fingerprint.0);

        out.extend_from_slice(&(self.exports.len() as u32).to_le_bytes());
        for e in &self.exports {
            write_str(&mut out, &e.name);
            write_str(&mut out, &e.type_sig);
            out.extend_from_slice(&e.type_contract.0);
            out.extend_from_slice(&e.effects.bits().to_le_bytes());
            out.push(e.process_entry as u8);
            out.extend_from_slice(&e.code_offset.to_le_bytes());
        }
        out.extend_from_slice(&(self.imports.len() as u32).to_le_bytes());
        for import in &self.imports {
            write_str(&mut out, &import.module);
            write_str(&mut out, &import.name);
            out.extend_from_slice(&import.signature.0);
        }

        out.extend_from_slice(&(self.descriptors.len() as u32).to_le_bytes());
        for d in &self.descriptors {
            d.write_native_metadata(&mut out);
        }

        write_bytes(&mut out, &self.native_code);

        out.extend_from_slice(&(self.relocations.len() as u32).to_le_bytes());
        for r in &self.relocations {
            out.extend_from_slice(&r.offset.to_le_bytes());
            out.extend_from_slice(&r.import.to_le_bytes());
            out.push(r.kind as u8);
        }

        out.extend_from_slice(&(self.stack_maps.len() as u32).to_le_bytes());
        for sm in &self.stack_maps {
            out.extend_from_slice(&sm.pc_offset.to_le_bytes());
            out.extend_from_slice(&(sm.live_ref_slots.len() as u32).to_le_bytes());
            for &s in &sm.live_ref_slots {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend_from_slice(&(sm.live_ref_regs.len() as u32).to_le_bytes());
            out.extend_from_slice(&sm.live_ref_regs);
        }
        self.data.encode(&mut out);
        if self.target != TargetTriple::Wasm32 {
            self.data.native.encode(&mut out);
        }
        let checksum = Fingerprint::hash_bytes(&out);
        out.extend_from_slice(&checksum.0);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if !bytes.starts_with(&PKG_MAGIC) {
            return Err("invalid .flpkg magic header".into());
        }
        if bytes.len() < PKG_MAGIC.len() + 32 {
            return Err("truncated .flpkg envelope".into());
        }
        let (data, checksum) = bytes.split_at(bytes.len() - 32);
        if Fingerprint::hash_bytes(data).0 != checksum {
            return Err(".flpkg checksum mismatch".into());
        }
        let mut cur = PKG_MAGIC.len();
        let name = read_str(data, &mut cur)?;
        let triple_str = read_str(data, &mut cur)?;
        let target = TargetTriple::parse(&triple_str)
            .ok_or_else(|| format!("unknown target triple `{triple_str}` in package"))?;
        let source_fingerprint = read_fp(data, &mut cur)?;
        let interface_fingerprint = read_fp(data, &mut cur)?;
        let repr_fingerprint = read_fp(data, &mut cur)?;

        let exp_len = read_count(data, &mut cur, 47)?;
        let mut exports = Vec::with_capacity(exp_len);
        for _ in 0..exp_len {
            let ename = read_str(data, &mut cur)?;
            let type_sig = read_str(data, &mut cur)?;
            let type_contract = read_fp(data, &mut cur)?;
            let eff_bits = read_u16(data, &mut cur)?;
            if eff_bits & !EffectSet::TOP.bits() != 0 {
                return Err("invalid package export effect bits".into());
            }
            let process_entry = match read_u8(data, &mut cur)? {
                0 => false,
                1 => true,
                _ => return Err("invalid package process-entry flag".into()),
            };
            let code_offset = read_u32(data, &mut cur)?;
            exports.push(ExportedSymbol {
                name: ename,
                type_sig,
                type_contract,
                effects: EffectSet(eff_bits),
                process_entry,
                code_offset,
            });
        }
        let import_len = read_count(data, &mut cur, 40)?;
        let mut imports = Vec::with_capacity(import_len);
        for _ in 0..import_len {
            let module = read_str(data, &mut cur)?;
            let name = read_str(data, &mut cur)?;
            let signature = read_fp(data, &mut cur)?;
            imports.push(ImportedSymbol { module, name, signature });
        }

        let desc_len = read_count(data, &mut cur, 63)?;
        let mut descriptors = Vec::with_capacity(desc_len);
        for _ in 0..desc_len {
            let id = crate::ids::DescId(read_u32(data, &mut cur)?);
            let dname = read_str(data, &mut cur)?;
            let kind = match read_u8(data, &mut cur)? {
                0 => ObjectKind::Scalar,
                1 => ObjectKind::Record,
                2 => ObjectKind::Sum,
                3 => ObjectKind::Buffer,
                4 => ObjectKind::String,
                5 => ObjectKind::Cell,
                6 => ObjectKind::Closure,
                7 => ObjectKind::Environment,
                8 => ObjectKind::Continuation,
                9 => ObjectKind::BigInt,
                10 => ObjectKind::Datum,
                11 => ObjectKind::Syntax,
                12 => ObjectKind::Slice,
                13 => ObjectKind::FrozenBuffer,
                14 => ObjectKind::Handle,
                15 => ObjectKind::Channel,
                16 => ObjectKind::Task,
                17 => ObjectKind::AnyBox,
                other => return Err(format!("invalid object kind {other}")),
            };
            let payload_size = read_u32(data, &mut cur)?;
            let align = read_u32(data, &mut cur)?;
            let flags = read_u8(data, &mut cur)?;
            let elem_stride = read_u32(data, &mut cur)?;
            let ref_offsets = read_offsets(data, &mut cur)?;
            let any_offsets = read_offsets(data, &mut cur)?;
            let fields = read_fields(data, &mut cur)?;
            let sum_encoding = match read_u8(data, &mut cur)? {
                0 => None,
                1 => Some(SumEncoding::NullNiche {
                    null_tag: read_u32(data, &mut cur)?,
                    ref_tag: read_u32(data, &mut cur)?,
                }),
                2 => {
                    let tag_offset = read_u32(data, &mut cur)?;
                    let tag_size = read_u32(data, &mut cur)?;
                    let payload_offset = read_u32(data, &mut cur)?;
                    let count = read_count(data, &mut cur, 24)?;
                    let mut variants = Vec::with_capacity(count);
                    for _ in 0..count {
                        variants.push(VariantLayout {
                            name: read_str(data, &mut cur)?,
                            tag: read_u32(data, &mut cur)?,
                            payload_size: read_u32(data, &mut cur)?,
                            fields: read_fields(data, &mut cur)?,
                            ref_offsets: read_offsets(data, &mut cur)?,
                            any_offsets: read_offsets(data, &mut cur)?,
                        });
                    }
                    Some(SumEncoding::Tagged { tag_offset, tag_size, payload_offset, variants })
                }
                tag => return Err(format!("invalid sum layout kind {tag}")),
            };
            let expected = read_fp(data, &mut cur)?;
            let mut descriptor = TypeDescriptor {
                id, name: dname, kind, payload_size, align, elem_stride,
                is_pointer_free: flags & 1 != 0,
                is_variable_size: flags & 2 != 0,
                elem_is_ref: flags & 4 != 0,
                elem_is_any: flags & 8 != 0,
                is_sendable: flags & 16 != 0,
                ref_offsets, any_offsets, fields, sum_encoding,
                fingerprint: Fingerprint::ZERO,
            };
            descriptor.compute_fingerprint();
            if descriptor.fingerprint != expected {
                return Err(format!("layout fingerprint mismatch for `{}`", descriptor.name));
            }
            descriptors.push(descriptor);
        }

        let native_code = read_bytes(data, &mut cur)?;

        let rel_len = read_count(data, &mut cur, 9)?;
        let mut relocations = Vec::with_capacity(rel_len);
        for _ in 0..rel_len {
            let offset = read_u32(data, &mut cur)?;
            let import = read_u32(data, &mut cur)?;
            if import as usize >= imports.len() {
                return Err(format!("invalid import index {import} in package `{name}`"));
            }
            let kind = match read_u8(data, &mut cur)? {
                1 => RelocKind::X86Rel32,
                2 => RelocKind::Aarch64Branch26,
                other => return Err(format!("invalid relocation kind {other}")),
            };
            relocations.push(Relocation {
                offset,
                import,
                kind,
            });
        }

        let sm_len = read_count(data, &mut cur, 12)?;
        let mut stack_maps = Vec::with_capacity(sm_len);
        for _ in 0..sm_len {
            let pc_offset = read_u32(data, &mut cur)?;
            let s_len = read_count(data, &mut cur, 4)?;
            let mut live_ref_slots = Vec::with_capacity(s_len);
            for _ in 0..s_len {
                live_ref_slots.push(read_u32(data, &mut cur)? as i32);
            }
            let r_len = read_count(data, &mut cur, 1)?;
            let mut live_ref_regs = Vec::with_capacity(r_len);
            for _ in 0..r_len {
                live_ref_regs.push(read_u8(data, &mut cur)?);
            }
            stack_maps.push(StackMapEntry {
                pc_offset,
                live_ref_slots,
                live_ref_regs,
            });
        }

        let mut data_section = PackageData::decode(data, &mut cur, imports.len())?;
        if target != TargetTriple::Wasm32 {
            data_section.native = NativeObjectData::decode(data, &mut cur, native_code.len(), target)?;
        }
        if cur != data.len() {
            return Err("unexpected trailing bytes in .flpkg".into());
        }
        let package = Self {
            name,
            target,
            source_fingerprint,
            interface_fingerprint,
            repr_fingerprint,
            imports,
            exports,
            descriptors,
            native_code,
            relocations,
            stack_maps,
            data: data_section,
        };
        if package.hash_interface() != package.interface_fingerprint {
            return Err(format!("interface fingerprint mismatch in package `{}`", package.name));
        }
        if package.hash_representation() != package.repr_fingerprint {
            return Err(format!("representation fingerprint mismatch in package `{}`", package.name));
        }
        Ok(package)
    }

    pub fn verify_target(&self, expected_target: TargetTriple) -> Result<(), String> {
        if self.target != expected_target {
            return Err(format!(
                "target mismatch in package `{}`: package built for {}, linking for {}",
                self.name, self.target, expected_target
            ));
        }
        Ok(())
    }
}

impl PackageData {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.globals.len() as u32).to_le_bytes());
        for global in &self.globals {
            write_str(out, &global.name);
            write_str(out, &global.type_sig);
            out.extend_from_slice(&global.type_contract.0);
            out.push(u8::from(global.exported));
        }
        out.extend_from_slice(&(self.relocations.len() as u32).to_le_bytes());
        for reloc in &self.relocations {
            out.extend_from_slice(&reloc.offset.to_le_bytes());
            let (kind, index) = match reloc.target {
                DataReference::Local(index) => (0, index),
                DataReference::Import(index) => (1, index),
            };
            out.push(kind);
            out.extend_from_slice(&index.to_le_bytes());
        }
        out.push(u8::from(self.initializer.is_some()));
        if let Some(initializer) = self.initializer {
            out.extend_from_slice(&initializer.to_le_bytes());
        }
        out.extend_from_slice(&(self.runtime_dependencies.len() as u32).to_le_bytes());
        for dependency in &self.runtime_dependencies {
            write_str(out, &dependency.module);
            out.push(u8::from(dependency.initialization_required));
        }
        self.debug.encode(out);
    }

    fn decode(data: &[u8], cur: &mut usize, imports: usize) -> Result<Self, String> {
        let count = read_count(data, cur, 41)?;
        let mut globals = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_str(data, cur)?;
            let type_sig = read_str(data, cur)?;
            let type_contract = read_fp(data, cur)?;
            let exported = match read_u8(data, cur)? {
                0 => false,
                1 => true,
                _ => return Err("invalid global visibility".into()),
            };
            globals.push(GlobalSymbol { name, type_sig, type_contract, exported });
        }
        let count = read_count(data, cur, 9)?;
        let mut relocations = Vec::with_capacity(count);
        for _ in 0..count {
            let offset = read_u32(data, cur)?;
            let kind = read_u8(data, cur)?;
            let index = read_u32(data, cur)?;
            let target = match kind {
                0 if (index as usize) < globals.len() => DataReference::Local(index),
                1 if (index as usize) < imports => DataReference::Import(index),
                _ => return Err(format!("invalid data relocation target {kind}:{index}")),
            };
            relocations.push(DataRelocation { offset, target });
        }
        let initializer = match read_u8(data, cur)? {
            0 => None,
            1 => Some(read_u32(data, cur)?),
            _ => return Err("invalid package initializer".into()),
        };
        let count = read_count(data, cur, 5)?;
        let mut runtime_dependencies = Vec::with_capacity(count);
        for _ in 0..count {
            let module = read_str(data, cur)?;
            let initialization_required = match read_u8(data, cur)? {
                0 => false,
                1 => true,
                _ => return Err("invalid package initialization dependency".into()),
            };
            runtime_dependencies.push(RuntimeDependency { module, initialization_required });
        }
        let debug = PackageDebugInfo::decode(data, cur)?;
        Ok(Self { globals, relocations, initializer, runtime_dependencies, native: NativeObjectData::default(), debug })
    }
}

impl PackageDebugInfo {
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }

    fn encode(&self, out: &mut Vec<u8>) {
        if self.functions.is_empty() {
            out.push(0);
            return;
        }
        out.push(1);
        out.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        for f in &self.files {
            write_str(out, f);
        }
        out.extend_from_slice(&(self.functions.len() as u32).to_le_bytes());
        for func in &self.functions {
            write_str(out, &func.name);
            out.push(u8::from(func.has_frame_pointer));
            out.extend_from_slice(&func.frame_size.to_le_bytes());
            out.push(func.prolog_alloc_offset);
            out.push(func.fp_set_offset);
            out.extend_from_slice(&func.pre_fp_alloc.to_le_bytes());
            out.push(func.pre_fp_alloc_offset);
            out.extend_from_slice(&(func.saved_regs.len() as u32).to_le_bytes());
            for &(off, reg, cfa_off) in &func.saved_regs {
                out.push(off);
                out.push(reg);
                out.extend_from_slice(&cfa_off.to_le_bytes());
            }
            out.extend_from_slice(&(func.params.len() as u32).to_le_bytes());
            for param in &func.params {
                write_str(out, param);
            }
            out.extend_from_slice(&(func.typed_params.len() as u32).to_le_bytes());
            for v in &func.typed_params {
                write_str(out, &v.name);
                out.push(v.ty_tag);
                out.push(v.loc_kind);
                out.extend_from_slice(&v.loc_val.to_le_bytes());
                out.extend_from_slice(&v.live_start.to_le_bytes());
                out.extend_from_slice(&v.live_end.to_le_bytes());
            }
            out.extend_from_slice(&(func.locals.len() as u32).to_le_bytes());
            for v in &func.locals {
                write_str(out, &v.name);
                out.push(v.ty_tag);
                out.push(v.loc_kind);
                out.extend_from_slice(&v.loc_val.to_le_bytes());
                out.extend_from_slice(&v.live_start.to_le_bytes());
                out.extend_from_slice(&v.live_end.to_le_bytes());
            }
            out.extend_from_slice(&func.start_offset.to_le_bytes());
            out.extend_from_slice(&func.end_offset.to_le_bytes());
            out.extend_from_slice(&(func.rows.len() as u32).to_le_bytes());
            for row in &func.rows {
                out.extend_from_slice(&row.offset.to_le_bytes());
                out.extend_from_slice(&row.file.to_le_bytes());
                out.extend_from_slice(&row.line.to_le_bytes());
                out.extend_from_slice(&row.column.to_le_bytes());
            }
            out.extend_from_slice(&(func.inline.len() as u32).to_le_bytes());
            for inl in &func.inline {
                write_str(out, &inl.function);
                out.extend_from_slice(&inl.call_file.to_le_bytes());
                out.extend_from_slice(&inl.call_line.to_le_bytes());
                out.extend_from_slice(&inl.call_column.to_le_bytes());
                match inl.parent {
                    None => out.push(0),
                    Some(p) => {
                        out.push(1);
                        out.extend_from_slice(&p.to_le_bytes());
                    }
                }
                out.extend_from_slice(&(inl.ranges.len() as u32).to_le_bytes());
                for &(start, end) in &inl.ranges {
                    out.extend_from_slice(&start.to_le_bytes());
                    out.extend_from_slice(&end.to_le_bytes());
                }
            }
        }
    }

    fn decode(data: &[u8], cur: &mut usize) -> Result<Self, String> {
        match read_u8(data, cur)? {
            0 => Ok(Self::default()),
            1 => {
                let file_count = read_count(data, cur, 4)?;
                let mut files = Vec::with_capacity(file_count);
                for _ in 0..file_count {
                    files.push(read_str(data, cur)?);
                }
                let fn_count = read_count(data, cur, 12)?;
                let mut functions = Vec::with_capacity(fn_count);
                for _ in 0..fn_count {
                    let name = read_str(data, cur)?;
                    let has_frame_pointer = match read_u8(data, cur)? {
                        0 => false,
                        1 => true,
                        _ => return Err("invalid debug frame-pointer flag in .flpkg".into()),
                    };
                    let frame_size = read_u32(data, cur)?;
                    let prolog_alloc_offset = read_u8(data, cur)?;
                    let fp_set_offset = read_u8(data, cur)?;
                    let pre_fp_alloc = read_u32(data, cur)?;
                    let pre_fp_alloc_offset = read_u8(data, cur)?;
                    let saved_count = read_count(data, cur, 6)?;
                    let mut saved_regs = Vec::with_capacity(saved_count);
                    for _ in 0..saved_count {
                        let off = read_u8(data, cur)?;
                        let reg = read_u8(data, cur)?;
                        let cfa_off = read_u32(data, cur)? as i32;
                        saved_regs.push((off, reg, cfa_off));
                    }
                    let param_count = read_count(data, cur, 4)?;
                    let mut params = Vec::with_capacity(param_count);
                    for _ in 0..param_count {
                        params.push(read_str(data, cur)?);
                    }
                    let tp_count = read_count(data, cur, 22)?;
                    let mut typed_params = Vec::with_capacity(tp_count);
                    for _ in 0..tp_count {
                        let vname = read_str(data, cur)?;
                        let ty_tag = read_u8(data, cur)?;
                        let loc_kind = read_u8(data, cur)?;
                        let loc_val = read_u64(data, cur)? as i64;
                        let live_start = read_u32(data, cur)?;
                        let live_end = read_u32(data, cur)?;
                        typed_params.push(PackageDebugVar {
                            name: vname, ty_tag, loc_kind, loc_val, live_start, live_end,
                        });
                    }
                    let loc_count = read_count(data, cur, 22)?;
                    let mut locals = Vec::with_capacity(loc_count);
                    for _ in 0..loc_count {
                        let vname = read_str(data, cur)?;
                        let ty_tag = read_u8(data, cur)?;
                        let loc_kind = read_u8(data, cur)?;
                        let loc_val = read_u64(data, cur)? as i64;
                        let live_start = read_u32(data, cur)?;
                        let live_end = read_u32(data, cur)?;
                        locals.push(PackageDebugVar {
                            name: vname, ty_tag, loc_kind, loc_val, live_start, live_end,
                        });
                    }
                    let start_offset = read_u32(data, cur)?;
                    let end_offset = read_u32(data, cur)?;
                    let row_count = read_count(data, cur, 16)?;
                    let mut rows = Vec::with_capacity(row_count);
                    for _ in 0..row_count {
                        let offset = read_u32(data, cur)?;
                        let file = read_u32(data, cur)?;
                        let line = read_u32(data, cur)?;
                        let column = read_u32(data, cur)?;
                        if (file as usize) >= files.len() {
                            return Err("invalid debug file index in .flpkg".into());
                        }
                        rows.push(PackageDebugLine { offset, file, line, column });
                    }
                    let inl_count = read_count(data, cur, 17)?;
                    let mut inline = Vec::with_capacity(inl_count);
                    for idx in 0..inl_count {
                        let function = read_str(data, cur)?;
                        let call_file = read_u32(data, cur)?;
                        let call_line = read_u32(data, cur)?;
                        let call_column = read_u32(data, cur)?;
                        if (call_file as usize) >= files.len() {
                            return Err("invalid debug inline file index in .flpkg".into());
                        }
                        let parent = match read_u8(data, cur)? {
                            0 => None,
                            1 => {
                                let p = read_u32(data, cur)?;
                                if (p as usize) >= idx {
                                    return Err("invalid debug inline parent in .flpkg".into());
                                }
                                Some(p)
                            }
                            _ => return Err("invalid debug inline parent flag in .flpkg".into()),
                        };
                        let range_count = read_count(data, cur, 8)?;
                        let mut ranges = Vec::with_capacity(range_count);
                        for _ in 0..range_count {
                            let start = read_u32(data, cur)?;
                            let end = read_u32(data, cur)?;
                            ranges.push((start, end));
                        }
                        inline.push(PackageDebugInline {
                            function,
                            call_file,
                            call_line,
                            call_column,
                            parent,
                            ranges,
                        });
                    }
                    functions.push(PackageDebugFunction {
                        name,
                        params,
                        typed_params,
                        locals,
                        has_frame_pointer,
                        frame_size,
                        prolog_alloc_offset,
                        fp_set_offset,
                        pre_fp_alloc,
                        pre_fp_alloc_offset,
                        saved_regs,
                        start_offset,
                        end_offset,
                        rows,
                        inline,
                    });
                }
                Ok(Self { files, functions })
            }
            _ => Err("invalid package debug info flag".into()),
        }
    }
}

impl NativeObjectData {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.constants.len() as u32).to_le_bytes());
        for constant in &self.constants {
            match constant {
                NativeConstant::String(s) => {
                    out.push(0);
                    write_str(out, s);
                }
                NativeConstant::ClosedFunction { entry } => {
                    out.push(1);
                    out.extend_from_slice(&entry.to_le_bytes());
                }
                NativeConstant::BigInt { negative, limbs } => {
                    out.push(2);
                    out.push(u8::from(*negative));
                    out.extend_from_slice(&(limbs.len() as u32).to_le_bytes());
                    for limb in limbs {
                        out.extend_from_slice(&limb.to_le_bytes());
                    }
                }
            }
        }
        out.extend_from_slice(&(self.types.len() as u32).to_le_bytes());
        for ty in &self.types {
            out.extend_from_slice(&ty.shape.0);
            let flags = u8::from(ty.reference) | (u8::from(ty.callable_effects.is_some()) << 1);
            out.push(flags);
            out.push(ty.family);
            if let Some(effects) = ty.callable_effects {
                out.extend_from_slice(&effects.bits().to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.relocations.len() as u32).to_le_bytes());
        for relocation in &self.relocations {
            out.extend_from_slice(&relocation.offset.to_le_bytes());
            match relocation.target {
                NativeReference::Constant(index) => {
                    out.push(0);
                    out.extend_from_slice(&index.to_le_bytes());
                }
                NativeReference::RuntimeHelper(helper) => out.extend_from_slice(&[1, helper]),
                NativeReference::TypeTag(index) => {
                    out.push(2);
                    out.extend_from_slice(&index.to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&(self.unwind_functions.len() as u32).to_le_bytes());
        for u in &self.unwind_functions {
            out.extend_from_slice(&u.start_offset.to_le_bytes());
            out.extend_from_slice(&u.end_offset.to_le_bytes());
            out.push(u.prolog_size);
            out.push(u8::from(u.has_frame_pointer));
            out.push(u.fp_set_offset);
            out.push(u.fp_offset);
            out.extend_from_slice(&u.pre_fp_alloc.to_le_bytes());
            out.push(u.pre_fp_alloc_offset);
            out.extend_from_slice(&u.frame_size.to_le_bytes());
            out.extend_from_slice(&(u.saved_regs.len() as u32).to_le_bytes());
            for &(off, reg) in &u.saved_regs {
                out.push(off);
                out.push(reg);
            }
        }
    }

    fn decode(data: &[u8], cur: &mut usize, code_len: usize, target: TargetTriple) -> Result<Self, String> {
        let count = read_count(data, cur, 5)?;
        let mut constants = Vec::with_capacity(count);
        for _ in 0..count {
            constants.push(match read_u8(data, cur)? {
                0 => NativeConstant::String(read_str(data, cur)?),
                1 => {
                    let entry = read_u32(data, cur)?;
                    if entry as usize >= code_len {
                        return Err("closed function constant entry outside native code".into());
                    }
                    NativeConstant::ClosedFunction { entry }
                }
                2 => {
                    let negative = match read_u8(data, cur)? {
                        0 => false,
                        1 => true,
                        _ => return Err("invalid native BigInt sign flag".into()),
                    };
                    let limb_count = read_count(data, cur, 4)?;
                    let mut limbs = Vec::with_capacity(limb_count);
                    for _ in 0..limb_count {
                        limbs.push(read_u32(data, cur)?);
                    }
                    NativeConstant::BigInt { negative, limbs }
                }
                kind => return Err(format!("invalid native constant kind {kind}")),
            });
        }
        let count = read_count(data, cur, 34)?;
        let mut types = Vec::with_capacity(count);
        for _ in 0..count {
            let shape = read_fp(data, cur)?;
            let flags = read_u8(data, cur)?;
            if flags & !3 != 0 {
                return Err("invalid native type flags".into());
            }
            let family = read_u8(data, cur)?;
            if family > 39 {
                return Err("invalid native type family".into());
            }
            let callable_effects = if flags & 2 == 0 {
                None
            } else {
                let bits = read_u16(data, cur)?;
                if bits & !EffectSet::TOP.bits() != 0 {
                    return Err("invalid native callable effect bits".into());
                }
                Some(EffectSet(bits))
            };
            types.push(NativeTypeReference {
                shape, reference: flags & 1 != 0, family, callable_effects,
            });
        }
        let count = read_count(data, cur, 6)?;
        let mut relocations = Vec::with_capacity(count);
        let is_a64 = target == TargetTriple::LinuxAarch64;
        for _ in 0..count {
            let offset = read_u32(data, cur)?;
            let (target_ref, width) = match read_u8(data, cur)? {
                0 => {
                    let index = read_u32(data, cur)?;
                    if index as usize >= constants.len() {
                        return Err(format!("invalid native constant index {index}"));
                    }
                    (NativeReference::Constant(index), if is_a64 { 8 } else { 4 })
                }
                1 => (NativeReference::RuntimeHelper(read_u8(data, cur)?), 4),
                2 => {
                    let index = read_u32(data, cur)?;
                    if index as usize >= types.len() {
                        return Err(format!("invalid native type index {index}"));
                    }
                    (NativeReference::TypeTag(index), if is_a64 { 16 } else { 8 })
                }
                kind => return Err(format!("invalid native relocation kind {kind}")),
            };
            if code_len.saturating_sub(offset as usize) < width {
                return Err("native relocation outside code".into());
            }
            relocations.push(NativeRelocation { offset, target: target_ref });
        }
        let uw_count = read_count(data, cur, 25)?;
        let mut unwind_functions = Vec::with_capacity(uw_count);
        for _ in 0..uw_count {
            let start_offset = read_u32(data, cur)?;
            let end_offset = read_u32(data, cur)?;
            if end_offset as usize > code_len || end_offset < start_offset {
                return Err("invalid native unwind range in .flpkg".into());
            }
            let prolog_size = read_u8(data, cur)?;
            let has_frame_pointer = match read_u8(data, cur)? {
                0 => false,
                1 => true,
                _ => return Err("invalid native unwind frame-pointer flag".into()),
            };
            let fp_set_offset = read_u8(data, cur)?;
            let fp_offset = read_u8(data, cur)?;
            let pre_fp_alloc = read_u32(data, cur)?;
            let pre_fp_alloc_offset = read_u8(data, cur)?;
            let frame_size = read_u32(data, cur)?;
            let sr_count = read_count(data, cur, 2)?;
            let mut saved_regs = Vec::with_capacity(sr_count);
            for _ in 0..sr_count {
                saved_regs.push((read_u8(data, cur)?, read_u8(data, cur)?));
            }
            unwind_functions.push(PackageUnwindFunction {
                start_offset,
                end_offset,
                prolog_size,
                has_frame_pointer,
                fp_set_offset,
                fp_offset,
                pre_fp_alloc,
                pre_fp_alloc_offset,
                frame_size,
                saved_regs,
            });
        }
        Ok(Self { constants, types, relocations, unwind_functions })
    }
}

/// Emit the canonical layout (excluding its link-local ID and fingerprint) to
/// either the package writer or the representation hasher.
pub(crate) fn emit_layout(d: &TypeDescriptor, mut emit: impl FnMut(&[u8])) {
    layout_name(&d.name, &mut emit);
    emit(&[d.kind as u8]);
    emit(&d.payload_size.to_le_bytes());
    emit(&d.align.to_le_bytes());
    emit(&[u8::from(d.is_pointer_free)
        | (u8::from(d.is_variable_size) << 1)
        | (u8::from(d.elem_is_ref) << 2)
        | (u8::from(d.elem_is_any) << 3)
        | (u8::from(d.is_sendable) << 4)]);
    emit(&d.elem_stride.to_le_bytes());
    layout_offsets(&d.ref_offsets, &mut emit);
    layout_offsets(&d.any_offsets, &mut emit);
    layout_fields(&d.fields, &mut emit);
    match &d.sum_encoding {
        None => emit(&[0]),
        Some(SumEncoding::NullNiche { null_tag, ref_tag }) => {
            emit(&[1]);
            emit(&null_tag.to_le_bytes());
            emit(&ref_tag.to_le_bytes());
        }
        Some(SumEncoding::Tagged { tag_offset, tag_size, payload_offset, variants }) => {
            emit(&[2]);
            emit(&tag_offset.to_le_bytes());
            emit(&tag_size.to_le_bytes());
            emit(&payload_offset.to_le_bytes());
            emit(&(variants.len() as u32).to_le_bytes());
            for variant in variants {
                layout_name(&variant.name, &mut emit);
                emit(&variant.tag.to_le_bytes());
                emit(&variant.payload_size.to_le_bytes());
                layout_fields(&variant.fields, &mut emit);
                layout_offsets(&variant.ref_offsets, &mut emit);
                layout_offsets(&variant.any_offsets, &mut emit);
            }
        }
    }
}

fn layout_name(name: &str, emit: &mut impl FnMut(&[u8])) {
    emit(&(name.len() as u32).to_le_bytes());
    emit(name.as_bytes());
}

fn layout_offsets(offsets: &[u32], emit: &mut impl FnMut(&[u8])) {
    emit(&(offsets.len() as u32).to_le_bytes());
    for offset in offsets {
        emit(&offset.to_le_bytes());
    }
}

fn layout_fields(fields: &[FieldLayout], emit: &mut impl FnMut(&[u8])) {
    emit(&(fields.len() as u32).to_le_bytes());
    for field in fields {
        layout_name(&field.name, emit);
        emit(&field.offset.to_le_bytes());
        emit(&field.size.to_le_bytes());
        emit(&field.align.to_le_bytes());
        emit(&[u8::from(field.is_ref) | (u8::from(field.is_any) << 1) | (u8::from(field.mutable) << 2)]);
    }
}

fn read_offsets(data: &[u8], cur: &mut usize) -> Result<Vec<u32>, String> {
    let count = read_count(data, cur, 4)?;
    (0..count).map(|_| read_u32(data, cur)).collect()
}

fn read_fields(data: &[u8], cur: &mut usize) -> Result<Vec<FieldLayout>, String> {
    let count = read_count(data, cur, 17)?;
    (0..count).map(|_| {
        let name = read_str(data, cur)?;
        let offset = read_u32(data, cur)?;
        let size = read_u32(data, cur)?;
        let align = read_u32(data, cur)?;
        let flags = read_u8(data, cur)?;
        Ok(FieldLayout {
            name, offset, size, align,
            is_ref: flags & 1 != 0,
            is_any: flags & 2 != 0,
            mutable: flags & 4 != 0,
        })
    }).collect()
}

pub(crate) fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

pub(crate) fn read_u8(data: &[u8], cur: &mut usize) -> Result<u8, String> {
    if *cur >= data.len() {
        return Err("unexpected EOF reading u8".into());
    }
    let v = data[*cur];
    *cur += 1;
    Ok(v)
}

pub(crate) fn read_u16(data: &[u8], cur: &mut usize) -> Result<u16, String> {
    if *cur + 2 > data.len() {
        return Err("unexpected EOF reading u16".into());
    }
    let v = u16::from_le_bytes([data[*cur], data[*cur + 1]]);
    *cur += 2;
    Ok(v)
}

pub(crate) fn read_u32(data: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > data.len() {
        return Err("unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes([data[*cur], data[*cur + 1], data[*cur + 2], data[*cur + 3]]);
    *cur += 4;
    Ok(v)
}

pub(crate) fn read_u64(data: &[u8], cur: &mut usize) -> Result<u64, String> {
    if *cur + 8 > data.len() {
        return Err("unexpected EOF reading u64".into());
    }
    let v = u64::from_le_bytes([
        data[*cur], data[*cur + 1], data[*cur + 2], data[*cur + 3],
        data[*cur + 4], data[*cur + 5], data[*cur + 6], data[*cur + 7],
    ]);
    *cur += 8;
    Ok(v)
}

pub(crate) fn read_count(data: &[u8], cur: &mut usize, minimum_entry_bytes: usize) -> Result<usize, String> {
    let count = read_u32(data, cur)? as usize;
    if count > (data.len() - *cur) / minimum_entry_bytes {
        return Err("package entry count exceeds remaining data".into());
    }
    Ok(count)
}

pub(crate) fn read_fp(data: &[u8], cur: &mut usize) -> Result<Fingerprint, String> {
    if *cur + 32 > data.len() {
        return Err("unexpected EOF reading fingerprint".into());
    }
    let mut fp = [0u8; 32];
    fp.copy_from_slice(&data[*cur..*cur + 32]);
    *cur += 32;
    Ok(Fingerprint(fp))
}

fn read_str(data: &[u8], cur: &mut usize) -> Result<String, String> {
    read_str_ref(data, cur).map(str::to_owned)
}

pub(crate) fn read_str_ref<'a>(data: &'a [u8], cur: &mut usize) -> Result<&'a str, String> {
    let len = read_u32(data, cur)? as usize;
    if len > data.len() - *cur {
        return Err("unexpected EOF reading string".into());
    }
    let s = std::str::from_utf8(&data[*cur..*cur + len])
        .map_err(|_| "invalid UTF-8 in package")?;
    *cur += len;
    Ok(s)
}

fn read_bytes(data: &[u8], cur: &mut usize) -> Result<Vec<u8>, String> {
    let len = read_u32(data, cur)? as usize;
    if *cur + len > data.len() {
        return Err("unexpected EOF reading byte slice".into());
    }
    let v = data[*cur..*cur + len].to_vec();
    *cur += len;
    Ok(v)
}
