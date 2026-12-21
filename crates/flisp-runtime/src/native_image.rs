mod metadata;

use self::metadata::{Decoder, Encoder};
#[cfg(not(target_arch = "aarch64"))]
use flisp_codegen::runtime_abi::RuntimeFixup;
use flisp_codegen::runtime_abi::RuntimeHelper;
use flisp_codegen::{ConstPoolBase, HostCompiledImage, JitModule, ModuleConstPool, TrampolineOffsets};
use flisp_common::{Sha256, SymbolInterner, TargetTriple};
use flisp_ir::{FuncId, NativeTypeTags, ProtocolDef, ProtocolImpl, SsaModule, Type, TypeDef, TypeFunctionDef};
use flisp_opt::{Optimization, monomorph::{NominalInstances, NominalSeed}};
use std::collections::HashMap;

/// Linked program code and data for the native runtime embedded in the same executable.
/// As with an object file, decoding does not make untrusted machine code safe to execute.
pub struct NativeProgram {
    pub(crate) code: HostCompiledImage,
    pub(crate) symbols: SymbolInterner,
    pub(crate) tags: NativeTypeTags,
    pub(crate) eval_type_defs: Vec<TypeDef>,
    pub(crate) eval_instances: NominalInstances,
    pub(crate) eval_type_functions: Vec<TypeFunctionDef>,
    pub(crate) eval_protocol_defs: Vec<ProtocolDef>,
    pub(crate) eval_protocol_impls: Vec<ProtocolImpl>,
    pub(crate) init: Option<Type>,
    pub(crate) main: Option<Type>,
    pub(crate) optimization: Optimization,
}

fn image_nominals<'a>(
    defs: &[TypeDef], instances: &'a NominalInstances, symbols: &SymbolInterner,
) -> Result<NominalSeed<'a>, String> {
    fn valid_keys(ty: &Type, symbols: &SymbolInterner) -> bool {
        if let Type::Fn { arity, .. } = ty
            && arity.keys.iter().any(|key| key.0 as usize >= symbols.len()) {
            return false;
        }
        ty.children().all(|child| valid_keys(child, symbols))
    }
    let seed = NominalSeed::new(defs, instances)?;
    for layout in &defs[seed.declaration_count()..] {
        let (source, args) = &instances[&layout.id];
        let declaration = &defs[source.0 as usize];
        if !args.iter().all(|arg| valid_keys(arg, symbols))
            || layout.identity != declaration.specialized_identity(args, defs, symbols)
            || layout.abi_identity != declaration.specialized_abi_identity(args, defs, symbols) {
            return Err("invalid native type instance identity".into());
        }
    }
    Ok(seed)
}

impl NativeProgram {
    pub fn compile(
        ssa: &SsaModule,
        symbols: SymbolInterner,
        eval_type_defs: Vec<TypeDef>,
        eval_instances: NominalInstances,
        eval_type_functions: Vec<TypeFunctionDef>,
        eval_protocol_defs: Vec<ProtocolDef>,
        eval_protocol_impls: Vec<ProtocolImpl>,
        optimization: Optimization,
    ) -> Result<Self, String> {
        let entry_type = |id: Option<FuncId>| {
            id.map(|id| {
                let f = &ssa.functions[id.0 as usize];
                if !f.params.is_empty() {
                    return Err(format!("bundle entry `{}` must have no parameters", f.name));
                }
                Ok(f.ret_ty.clone())
            }).transpose()
        };
        let init = entry_type(ssa.init_func)?;
        let main = entry_type(ssa.entry_func)?;
        if init.is_none() && main.is_none() {
            return Err("bundle has no `main` or top-level initializer".into());
        }
        let seed = image_nominals(&eval_type_defs, &eval_instances, &symbols)?;
        for ty in init.iter().chain(&main) { seed.check_concrete(ty, &eval_type_defs)?; }
        let mut tags = NativeTypeTags::default();
        let code = JitModule::compile_runtime_image(ssa, ConstPoolBase::default(), &mut tags, Default::default())?;
        for ty in &code.const_pool.eval_types { seed.check_concrete(ty, &eval_type_defs)?; }
        Ok(Self {
            code,
            symbols,
            tags,
            eval_type_defs,
            eval_instances,
            eval_type_functions,
            eval_protocol_defs,
            eval_protocol_impls,
            init,
            main,
            optimization,
        })
    }

    const MAGIC: &'static [u8; 4] = b"FLNP";
    const FORMAT_VERSION: u32 = 11;
    const HEADER_LEN: usize = 4 + 4 + 32; // magic + version + sha256

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Encoder(Vec::with_capacity(Self::HEADER_LEN + self.code.code.len()));
        out.0.extend_from_slice(Self::MAGIC);
        out.word(Self::FORMAT_VERSION);
        out.0.resize(Self::HEADER_LEN, 0);
        out.string(TargetTriple::host().triple_str());
        out.bool(self.optimization == Optimization::Full);
        out.index(self.symbols.len());
        for id in 0..self.symbols.len() {
            out.string(self.symbols.resolve(flisp_common::SymbolId(id as u32)));
        }
        out.list(&self.eval_type_defs, Encoder::type_def);
        let base = self.eval_type_defs.len() - self.eval_instances.len();
        out.list(&self.eval_type_defs[base..], |out, layout| {
            let (def, args) = &self.eval_instances[&layout.id];
            out.word(def.0);
            out.list(args, Encoder::ty);
        });
        out.list(&self.tags.exact_types(), |out, &(tag, ty)| { out.quad(tag); out.ty(ty); });
        out.list(&self.eval_type_functions, Encoder::type_function_def);
        out.list(&self.eval_protocol_defs, Encoder::protocol_def);
        out.list(&self.eval_protocol_impls, Encoder::protocol_impl);
        out.option(self.init.as_ref(), Encoder::ty);
        out.option(self.main.as_ref(), Encoder::ty);

        let image = &self.code;
        out.bytes(&image.code);
        let mut names: Vec<_> = image.func_offsets.iter().collect();
        names.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        out.list(&names, |out, &(name, &offset)| { out.string(name); out.index(offset); });
        #[cfg(target_arch = "aarch64")]
        out.list(&image.runtime_fixups, |out, &(offset, helper)| { out.index(offset); out.byte(helper.id()); });
        #[cfg(not(target_arch = "aarch64"))]
        out.list(&image.runtime_fixups, |out, fixup| { out.index(fixup.offset); out.byte(fixup.helper.id()); });
        let tramp = image.trampolines;
        for offset in [tramp.longjmp_or_restore, tramp.exec_restore, tramp.with_delimiter, tramp.call_cc,
            tramp.invoke_cont, tramp.try_enter, tramp.raise, tramp.raise_trap, tramp.top_level_call] {
            out.index(offset);
        }
        let pool = &image.const_pool;
        out.list(&pool.strings, |out, s| out.string(s));
        out.list(&pool.bigints, Encoder::bigint);
        out.list(&pool.datums, Encoder::datum);
        out.list(&pool.syntaxes, Encoder::syntax);
        out.list(&pool.operate_operands, |out, operands| out.list(operands, Encoder::syntax));
        out.list(&pool.eval_types, Encoder::ty);
        let mut h = Sha256::new();
        h.update(&out.0[Self::HEADER_LEN..]);
        out.0[8..Self::HEADER_LEN].copy_from_slice(&h.finalize().0);
        out.0
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < Self::HEADER_LEN {
            return Err("truncated native image header".into());
        }
        if &bytes[0..4] != Self::MAGIC {
            return Err("invalid native image magic header (expected `FLNP`)".into());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != Self::FORMAT_VERSION {
            return Err(format!(
                "unsupported native image format version {version} (expected {})",
                Self::FORMAT_VERSION
            ));
        }
        let payload = &bytes[Self::HEADER_LEN..];
        let mut h = Sha256::new();
        h.update(payload);
        let actual_digest = h.finalize();
        if actual_digest.0 != bytes[8..40] {
            return Err("native image SHA-256 checksum mismatch (corrupted payload)".into());
        }
        let mut input = Decoder::new(payload);
        let target = input.string()?;
        if target != TargetTriple::host().triple_str() {
            return Err(format!("native image targets `{target}`, not {}", TargetTriple::host()));
        }
        let optimization = if input.bool()? { Optimization::Full } else { Optimization::None };
        let mut symbols = SymbolInterner::new();
        for id in 0..input.length(8)? {
            if symbols.intern(input.string()?).0 as usize != id {
                return Err("duplicate symbol in native image".into());
            }
        }
        input.set_symbol_count(symbols.len());
        let eval_type_defs = input.list(84, Decoder::type_def)?;
        let count = input.length(13)?;
        let base = eval_type_defs.len().checked_sub(count).ok_or("invalid native type instance count")?;
        let mut eval_instances = NominalInstances::with_capacity(count);
        for index in base..eval_type_defs.len() {
            let def = flisp_ir::TypeId(input.word()?);
            let args = input.type_arguments()?;
            eval_instances.insert(flisp_ir::TypeId(index as u32), (def, args));
        }
        let seed = image_nominals(&eval_type_defs, &eval_instances, &symbols)?;
        let mut tags = NativeTypeTags::default();
        for _ in 0..input.length(9)? {
            let tag = input.quad()?;
            let ty = input.ty()?;
            seed.check_concrete(&ty, &eval_type_defs)?;
            if !flisp_ir::native_tag_is_exact(tag) || tags.resolve(tag).is_some() || tags.tag(&ty) != tag {
                return Err("invalid exact type tag in native image".into());
            }
        }
        let eval_type_functions = input.type_functions(base)?;
        let eval_protocol_defs = input.list(40, Decoder::protocol_def)?;
        let eval_protocol_impls = input.list(16, Decoder::protocol_impl)?;
        let init = input.option(Decoder::ty)?;
        let main = input.option(Decoder::ty)?;
        for ty in init.iter().chain(&main) { seed.check_concrete(ty, &eval_type_defs)?; }
        if init.is_none() && main.is_none() { return Err("missing native image entry point".into()) }
        let code = input.bytes()?.to_vec();
        let code_len = code.len();
        let count = input.length(16)?;
        let mut func_offsets = HashMap::with_capacity(count);
        for _ in 0..count {
            let name = input.string()?.to_owned();
            let offset = input.index()?;
            if offset >= code_len {
                return Err(format!("function `{name}` offset {offset} out of code bounds ({code_len})"));
            }
            if func_offsets.insert(name, offset).is_some() {
                return Err("duplicate function in native image".into());
            }
        }
        if (main.is_some() && !func_offsets.contains_key("main"))
            || (init.is_some() && !func_offsets.contains_key("__module_init")) {
            return Err("native image does not define its entry point".into());
        }
        #[cfg(target_arch = "aarch64")]
        let runtime_fixups = input.list(9, |input| {
            let offset = input.index()?;
            if offset.saturating_add(4) > code_len {
                return Err("runtime fixup offset out of code bounds".into());
            }
            let helper = RuntimeHelper::from_id(input.byte()?).ok_or("invalid runtime helper in native image")?;
            Ok((offset, helper))
        })?;
        #[cfg(not(target_arch = "aarch64"))]
        let runtime_fixups = input.list(9, |input| {
            let offset = input.index()?;
            if offset.saturating_add(4) > code_len {
                return Err("runtime fixup offset out of code bounds".into());
            }
            let helper = RuntimeHelper::from_id(input.byte()?).ok_or("invalid runtime helper in native image")?;
            Ok(RuntimeFixup { offset, helper })
        })?;
        let trampolines = TrampolineOffsets {
            longjmp_or_restore: input.index()?, exec_restore: input.index()?, with_delimiter: input.index()?,
            call_cc: input.index()?, invoke_cont: input.index()?, try_enter: input.index()?,
            raise: input.index()?, raise_trap: input.index()?, top_level_call: input.index()?,
        };
        for offset in [
            trampolines.longjmp_or_restore,
            trampolines.exec_restore,
            trampolines.with_delimiter,
            trampolines.call_cc,
            trampolines.invoke_cont,
            trampolines.try_enter,
            trampolines.raise,
            trampolines.raise_trap,
            trampolines.top_level_call,
        ] {
            if offset >= code_len {
                return Err(format!("trampoline offset {offset} out of code bounds ({code_len})"));
            }
        }
        let pool = ModuleConstPool {
            strings: input.list(8, |input| Ok(input.string()?.to_owned()))?,
            bigints: input.list(9, Decoder::bigint)?,
            datums: input.list(1, Decoder::datum)?,
            syntaxes: input.list(26, Decoder::syntax)?,
            operate_operands: input.list(8, |input| input.list(26, Decoder::syntax))?,
            eval_types: input.list(1, |input| {
                let ty = input.ty()?;
                seed.check_concrete(&ty, &eval_type_defs)?;
                Ok(ty)
            })?,
        };
        input.finish()?;
        let code = HostCompiledImage::from_runtime_parts(code, func_offsets, runtime_fixups, trampolines, pool);
        Ok(Self {
            code,
            symbols,
            tags,
            eval_type_defs,
            eval_instances,
            eval_type_functions,
            eval_protocol_defs,
            eval_protocol_impls,
            init,
            main,
            optimization,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::{DiagnosticBag, OriginTable, SourceMap};
    use flisp_expand::{ExpandConfig, Expander};
    use flisp_ir::TypeId;

    #[test]
    fn native_image_rejects_invalid_and_explosive_nominal_mappings() {
        let src = "(record (Pair A B) (left A) (right B))
                   (defn main () I64
                     (let* ((p (make-Pair 42 0)) (q (make-Pair p p)))
                       (Pair-left (Pair-right q))))";
        let mut sources = SourceMap::new();
        let file = sources.add_file("pairs.fl", src);
        let mut symbols = SymbolInterner::new();
        let mut origins = OriginTable::new();
        let mut diags = DiagnosticBag::new();
        let forms = flisp_syntax::read_all(file, src, &mut symbols, &mut origins, &mut diags);
        let mut expander = Expander::new(ExpandConfig::default(), &mut symbols);
        let expanded = expander.expand_module("pairs", &forms, &mut symbols, &mut origins, &mut diags);
        let mut typed = flisp_types::TypeChecker::new().check_module(&expanded.module, &symbols, &mut diags).module;
        let report = flisp_opt::monomorphize_module(&mut typed, &mut symbols, &mut diags);
        assert!(!diags.has_errors(), "{}", diags.render_all(&sources, Some(&origins), Some(&symbols)));
        let ssa = flisp_opt::lower_to_ssa(&typed, &symbols);
        let mut program = NativeProgram::compile(
            &ssa, symbols, typed.type_defs, report.instances, vec![], vec![], vec![], Optimization::None,
        ).unwrap();
        let original = NativeProgram::decode(&program.encode()).unwrap();
        let mut rt = crate::NativeRuntime::new(crate::RuntimeConfig::default());
        assert!(matches!(rt.run_native_program(original), Ok(crate::Value::I64(42))));

        let reject = |program: &NativeProgram, expected: &str| {
            let err = NativeProgram::decode(&program.encode()).err().expect("invalid metadata accepted");
            assert!(err.contains(expected), "expected {expected}, got {err}");
        };
        let outer = program.eval_type_defs.last().unwrap().id;
        let (source, args) = program.eval_instances[&outer].clone();
        let Type::Named { def: inner, .. } = args[0] else { panic!("missing inner Pair") };
        let named = |def| Type::Named { def, args: vec![] };
        for (bad, error) in [
            (vec![Type::Cell(Box::new(named(outer))), named(inner)], "invalid nominal type reference"),
            (vec![named(source), named(inner)], "invalid nominal type application"),
            (vec![Type::GenericParam(0), named(inner)], "invalid nominal type parameter"),
            (vec![named(inner)], "invalid nominal instance arity"),
            (program.eval_instances[&inner].1.clone(), "duplicate nominal instance"),
            (vec![Type::String, Type::String], "invalid native type instance identity"),
        ] {
            program.eval_instances.insert(outer, (source, bad));
            reject(&program, error);
        }
        program.eval_instances.insert(outer, (inner, args.clone()));
        reject(&program, "invalid nominal instance declaration");
        program.eval_instances.insert(outer, (source, args));
        for _ in 0..16 {
            let mut layout = program.eval_type_defs.last().unwrap().clone();
            let previous = layout.id;
            layout.id = TypeId(previous.0 + 1);
            program.eval_instances.insert(layout.id, (source, vec![named(previous), named(previous)]));
            program.eval_type_defs.push(layout);
        }
        reject(&program, "nominal type expansion exceeds");
    }
}
