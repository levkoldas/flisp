//! Standalone runtime reflection (`vau`, `operate`, `capture-environment`,
//! `make-environment`, `env-define!`, `env-lookup`, `eval`, `Datum`, `Syntax`, `Symbol`)
//! across ALL 4 standalone targets (Windows PE32+, WasmGC, Linux x86-64, Linux AArch64).
//!
//! Runtime `eval` compiles dynamic Flisp expressions exclusively through the full
//! optimizing Rust `flisp` compiler (`flisp __compile-eval`):
//! - Native targets (`x86_64-windows`, `x86_64-linux`, `aarch64-linux`) emit `FLJX`
//!   machine-code images loaded into strict W^X RX pages via `__rt-jit-compile` and
//!   invoked directly via `__rt-jit-call` with live host environment values & callbacks.
//! - `wasm32` emits real WasmGC `.wasm` modules instantiated and executed in-process
//!   via `flisp.platform` op 40 (`__rt-jit-compile`).
//!
//! Modules that do not use runtime reflection incur zero compile-time or runtime overhead.

use flisp_common::{
    DiagnosticBag, EffectRow, EffectSet, OriginId, OriginTable, SourceMap, Span, SymbolId,
    SymbolInterner, TargetTriple,
};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_ir::{
    BindingId, FloatWidth, FnArity, ImportDeclaration, IntWidth, Intrinsic, Type, TypeDef,
    TypeDefKind, TypeId, TypedDef, TypedExpr, TypedExprKind, TypedLiteral, TypedModule, TypedParam,
    TypedPattern,
};
use flisp_opt::{Optimization, monomorphize_module};
use flisp_types::TypeChecker;
use flisp_syntax::{Datum, FloatSuffix, IntSuffix, Syntax, SyntaxKind};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

const SYM_ONLY_RT_SOURCE: &str = r##"
(module __flisp_refl_rt
  (export __ReflSym __refl_make_sym __refl_sym_name __refl_sym_eq)
  (record __ReflSym
    (name String))
  (defn __refl_make_sym ((s String)) __ReflSym
    (make-__ReflSym s))
  (defn __refl_sym_name ((s __ReflSym)) String
    (__ReflSym-name s))
  (defn __refl_sym_eq ((a __ReflSym) (b __ReflSym)) Bool
    (string=? (__ReflSym-name a) (__ReflSym-name b))))
"##;

const REFLECT_RT_SOURCE: &str = r##"
(module __flisp_refl_rt
  (export __ReflSym __ReflDatum __ReflSyntax __ReflSList __ReflValList
          __ReflEnvList __ReflEnv __ReflVau __ReflCallable
          RDNil RDBool RDChar RDInt RDFloat RDStr RDSym RDPair RDNumLit
          SLNil SLCons VLNil VLCons RENil RECons
          __refl_make_sym __refl_sym_name __refl_sym_eq
          __refl_make_syntax __refl_syntax_to_datum __refl_datum_to_syntax
          __refl_datum_cons __refl_datum_append __refl_syntax_cons __refl_syntax_append
          __refl_syntax_is_ident __refl_free_ident_eq __refl_bound_ident_eq
          __refl_datum_eq
          __refl_make_env __refl_env_define __refl_env_lookup __refl_env_push
          __refl_make_vau __refl_operate __refl_make_callable
          __refl_eval_syntax __refl_eval_datum
          __refl_slist_head __refl_slist_tail __refl_slist_len __refl_slist_expect_empty
          __refl_vlist_head __refl_vlist_tail __refl_vlist_expect_empty
          __flisp_eval_host_cb)

  (record __ReflSym
    (name String))

  (data __ReflDatum
    RDNil
    (RDBool Bool)
    (RDChar Char)
    (RDInt I64)
    (RDFloat F64)
    (RDStr String)
    (RDSym String)
    (RDPair __ReflDatum __ReflDatum)
    (RDNumLit String))

  (data __ReflSList
    SLNil
    (SLCons __ReflSyntax __ReflSList))

  (data __ReflValList
    VLNil
    (VLCons Any __ReflValList))

  (record __ReflSyntax
    (datum __ReflDatum)
    (scopes U64)
    (resolved I64)
    (is-list Bool)
    (items __ReflSList))

  (data __ReflEnvList
    RENil
    (RECons String I64 Any __ReflEnvList))

  (data __NameSet
    NSNil
    (NSCons String __NameSet))

  (data __BidSet
    BSNil
    (BSCons I64 __BidSet))

  (data __WasmCellList
    WCNil
    (WCCons String I64 Any __WasmCellList))

  (record __WasmBindResult
    (cell-binds String)
    (val-binds String)
    (fn-binds String)
    (user-binds String)
    (cells __WasmCellList)
    (fn-count USize))

  (record __NativeBindResult
    (pre-binds String)
    (user-binds String))

  (data __OptWasmCells
    WCENone
    (WCESome __WasmCellList String (Cell String)))

  (data __PinList
    PNil
    (PCons String String __PinList))

  (data __ReflDefList
    RDfNil
    (RDfCons String String __ReflSyntax Bool __ReflSyntax __ReflEnvList __PinList String __ReflDefList))

  (record __ReflEnv
    (mut entries __ReflEnvList)
    (mut defs __ReflDefList)
    (mut types String))

  (record __ReflVau
    (invoke (Fn (__ReflSList __ReflEnv) Any ! (Read Write Alloc Io Raise))))

  (record __ReflCallable
    (call (Fn (__ReflValList) Any ! (Read Write Alloc Io Raise)))
    (wrapper String))

  (data __OptHostFns
    HFNone
    (HFSome (Buffer __ReflCallable)))

  (def __FLISP_REFL_RT_INIT false)
  (def __EVAL_SEQ (cell 0i64))
  (def __NEXT_DYN_BID (cell 1000000000i64))
  (def __WASM_HOST_FNS (cell (the __OptHostFns HFNone)))
  (def __WASM_ACTIVE_CELLS (cell (the __OptWasmCells WCENone)))

  (defn __fresh_dyn_bid () I64
    (let ((id (cell-get __NEXT_DYN_BID)))
      (cell-set! __NEXT_DYN_BID (+ id 1i64))
      id))

  (defn __refl_make_sym ((s String)) __ReflSym
    (make-__ReflSym s))

  (defn __refl_sym_name ((s __ReflSym)) String
    (__ReflSym-name s))

  (defn __refl_sym_eq ((a __ReflSym) (b __ReflSym)) Bool
    (string=? (__ReflSym-name a) (__ReflSym-name b)))

  (defn __refl_make_syntax ((d __ReflDatum) (sc U64) (res I64) (is-l Bool) (it __ReflSList)) __ReflSyntax
    (make-__ReflSyntax d sc res is-l it))

  (defn __refl_syntax_to_datum ((s __ReflSyntax)) __ReflDatum
    (__ReflSyntax-datum s))

  (defn __datum_to_slist_ctx ((d __ReflDatum) (sc U64) (cname String) (crid I64)) __ReflSList
    (match d
      (RDNil SLNil)
      ((RDPair h t)
        (SLCons (__refl_datum_to_syntax_ctx h sc cname crid) (__datum_to_slist_ctx t sc cname crid)))
      (_ SLNil)))

  (defn __datum_is_proper_list ((d __ReflDatum)) Bool
    (match d
      (RDNil true)
      ((RDPair _ t) (__datum_is_proper_list t))
      (_ false)))

  (defn __refl_datum_to_syntax_ctx ((d __ReflDatum) (sc U64) (cname String) (crid I64)) __ReflSyntax
    (match d
      ((RDSym dn)
        (if (and (>= crid 0) (string=? dn cname))
            (make-__ReflSyntax d sc crid false SLNil)
            (make-__ReflSyntax d sc -1 false SLNil)))
      ((RDPair _ _)
        (if (__datum_is_proper_list d)
            (make-__ReflSyntax d sc -1 true (__datum_to_slist_ctx d sc cname crid))
            (make-__ReflSyntax d sc -1 false SLNil)))
      (_ (make-__ReflSyntax d sc -1 false SLNil))))

  (defn __refl_datum_to_syntax_sc ((d __ReflDatum) (sc U64)) __ReflSyntax
    (__refl_datum_to_syntax_ctx d sc "" -1))

  (defn __refl_datum_to_syntax ((ctx __ReflSyntax) (d __ReflDatum)) __ReflSyntax
    (let ((sc (__ReflSyntax-scopes ctx))
          (rid (__ReflSyntax-resolved ctx)))
      (if (>= rid 0)
          (match (__ReflSyntax-datum ctx)
            ((RDSym cn) (__refl_datum_to_syntax_ctx d sc cn rid))
            (_ (__refl_datum_to_syntax_sc d sc)))
          (__refl_datum_to_syntax_sc d sc))))

  (defn __refl_datum_cons ((h __ReflDatum) (t __ReflDatum)) __ReflDatum
    (RDPair h t))

  (defn __refl_datum_append ((a __ReflDatum) (b __ReflDatum)) __ReflDatum
    (match a
      (RDNil b)
      ((RDPair h t) (RDPair h (__refl_datum_append t b)))
      (_ (RDPair a b))))

  (defn __slist_append ((a __ReflSList) (b __ReflSList)) __ReflSList
    (match a
      (SLNil b)
      ((SLCons h t) (SLCons h (__slist_append t b)))))

  (defn __refl_syntax_cons ((h __ReflSyntax) (t __ReflSyntax)) __ReflSyntax
    (let ((d (RDPair (__ReflSyntax-datum h) (__ReflSyntax-datum t)))
          (sc (__ReflSyntax-scopes t)))
      (if (or (__ReflSyntax-is-list t) (match (__ReflSyntax-datum t) (RDNil true) (_ false)))
          (make-__ReflSyntax d sc -1 true (SLCons h (__ReflSyntax-items t)))
          (make-__ReflSyntax d sc -1 false SLNil))))

  (defn __refl_syntax_append ((a __ReflSyntax) (b __ReflSyntax)) __ReflSyntax
    (let ((d (__refl_datum_append (__ReflSyntax-datum a) (__ReflSyntax-datum b)))
          (sc (__ReflSyntax-scopes b)))
      (if (and (or (__ReflSyntax-is-list a) (match (__ReflSyntax-datum a) (RDNil true) (_ false)))
               (or (__ReflSyntax-is-list b) (match (__ReflSyntax-datum b) (RDNil true) (_ false))))
          (make-__ReflSyntax d sc -1 true (__slist_append (__ReflSyntax-items a) (__ReflSyntax-items b)))
          (make-__ReflSyntax d sc -1 false SLNil))))

  (defn __refl_syntax_is_ident ((s __ReflSyntax)) Bool
    (match (__ReflSyntax-datum s)
      ((RDSym _) true)
      (_ false)))

  (defn __refl_free_ident_eq ((a __ReflSyntax) (b __ReflSyntax)) Bool
    (match (__ReflSyntax-datum a)
      ((RDSym na)
        (match (__ReflSyntax-datum b)
          ((RDSym nb)
            (let ((ra (__ReflSyntax-resolved a))
                  (rb (__ReflSyntax-resolved b)))
              (if (and (>= ra 0) (>= rb 0))
                  (= ra rb)
                  (if (or (>= ra 0) (>= rb 0))
                      false
                      (string=? na nb)))))
          (_ false)))
      (_ false)))

  (defn __refl_bound_ident_eq ((a __ReflSyntax) (b __ReflSyntax)) Bool
    (match (__ReflSyntax-datum a)
      ((RDSym na)
        (match (__ReflSyntax-datum b)
          ((RDSym nb)
            (and (string=? na nb)
                 (= (__ReflSyntax-scopes a) (__ReflSyntax-scopes b))))
          (_ false)))
      (_ false)))

  (defn __refl_datum_eq ((a __ReflDatum) (b __ReflDatum)) Bool
    (match a
      (RDNil (match b (RDNil true) (_ false)))
      ((RDBool va) (match b ((RDBool vb) (= va vb)) (_ false)))
      ((RDChar va) (match b ((RDChar vb) (= va vb)) (_ false)))
      ((RDInt va) (match b ((RDInt vb) (= va vb)) (_ false)))
      ((RDFloat va) (match b ((RDFloat vb) (= va vb)) (_ false)))
      ((RDStr va) (match b ((RDStr vb) (string=? va vb)) (_ false)))
      ((RDSym va) (match b ((RDSym vb) (string=? va vb)) (_ false)))
      ((RDPair ha ta)
        (match b
          ((RDPair hb tb) (and (__refl_datum_eq ha hb) (__refl_datum_eq ta tb)))
          (_ false)))
      ((RDNumLit va) (match b ((RDNumLit vb) (string=? va vb)) (_ false)))))

  (defn __refl_make_env () __ReflEnv
    (make-__ReflEnv RENil RDfNil ""))

  (defn __render_def_entry ((iname String) (vs __ReflSyntax) (has-ty Bool) (ts __ReflSyntax) (entries __ReflEnvList) (all-defs __ReflDefList) (types String)) String
    (let* ((tmp-env (make-__ReflEnv entries all-defs types))
           (fn-src (__stx_to_src_hygienic_ex vs tmp-env NSNil true))
           (rhs-src (if has-ty
                        (string-concat "(the " (string-concat (__stx_to_src ts) (string-concat " " (string-concat fn-src ")"))))
                        fn-src)))
      (string-concat "(" (string-concat iname (string-concat " " (string-concat rhs-src ") "))))))

  (defn __pins_has ((ps __PinList) (name String)) Bool
    (match ps
      (PNil false)
      ((PCons n _ rest) (if (string=? n name) true (__pins_has rest name)))))

  (defn __pins_overlay ((ps __PinList) (base __ReflDefList) (dummy __ReflSyntax)) __ReflDefList
    (match ps
      (PNil base)
      ((PCons n iname rest)
        (RDfCons n iname dummy false dummy RENil PNil "" (__pins_overlay rest base dummy)))))

  (defn __defs_find_internal ((ds __ReflDefList) (name String)) String
    (match ds
      (RDfNil "")
      ((RDfCons n iname _ _ _ _ _ _ rest)
        (if (string=? n name) iname (__defs_find_internal rest name)))))

  (defn __defs_pin_and_shadow ((xs __ReflDefList) (name String) (old-iname String)) __ReflDefList
    (match xs
      (RDfNil RDfNil)
      ((RDfCons n iname vs has-ty ts entries pinned wtmpl rest)
        (let ((next-pins (if (__pins_has pinned name) pinned (PCons name old-iname pinned)))
              (next-n (if (string=? n name) "" n)))
          (RDfCons next-n iname vs has-ty ts entries next-pins wtmpl (__defs_pin_and_shadow rest name old-iname))))))

  (defn __defs_shadow_name ((xs __ReflDefList) (name String)) __ReflDefList
    (let ((old-iname (__defs_find_internal xs name)))
      (if (> (string-byte-len old-iname) 0usize)
          (__defs_pin_and_shadow xs name old-iname)
          xs)))

  (defn __defs_set ((xs __ReflDefList) (name String) (iname String) (vs __ReflSyntax) (has-ty Bool) (ts __ReflSyntax) (entries __ReflEnvList) (wtmpl String)) __ReflDefList
    (RDfCons name iname vs has-ty ts entries PNil wtmpl (__defs_shadow_name xs name)))

  (defn __defs_to_letrec_src ((xs __ReflDefList) (all-defs __ReflDefList) (types String)) String
    (match xs
      (RDfNil "")
      ((RDfCons _ iname vs has-ty ts entries pinned _ rest)
        (let* ((eff-defs (__pins_overlay pinned all-defs vs))
               (src (__render_def_entry iname vs has-ty ts entries eff-defs types)))
          (string-concat (__defs_to_letrec_src rest all-defs types) src)))))

  (defn __defs_to_alias_src ((xs __ReflDefList)) String
    (match xs
      (RDfNil "")
      ((RDfCons n iname _ _ _ _ _ _ rest)
        (let ((prev (__defs_to_alias_src rest)))
          (if (> (string-byte-len n) 0usize)
              (string-concat prev (string-concat "(" (string-concat n (string-concat " " (string-concat iname ") ")))))
              prev)))))

  (defn __defs_find_wrapper ((ds __ReflDefList) (name String)) String
    (match ds
      (RDfNil "")
      ((RDfCons n _ _ _ _ _ _ wtmpl rest)
        (if (string=? n name) wtmpl (__defs_find_wrapper rest name)))))

  (defn __env_shadow_name ((xs __ReflEnvList) (name String)) __ReflEnvList
    (match xs
      (RENil RENil)
      ((RECons n id v rest)
        (if (string=? n name)
            (if (>= id 0)
                (RECons "" id v (__env_shadow_name rest name))
                (__env_shadow_name rest name))
            (RECons n id v (__env_shadow_name rest name))))))

  (defn __refl_env_push ((env __ReflEnv) (name String) (sid I64) (val Any)) Unit
    (set-__ReflEnv-defs! env (__defs_shadow_name (__ReflEnv-defs env) name))
    (set-__ReflEnv-entries! env (RECons name sid val (__ReflEnv-entries env))))

  (defn __refl_env_define ((env __ReflEnv) (sym __ReflSym) (val Any)) Unit
    (let ((nm (__ReflSym-name sym)))
      (set-__ReflEnv-defs! env (__defs_shadow_name (__ReflEnv-defs env) nm))
      (set-__ReflEnv-entries! env (RECons nm (__fresh_dyn_bid) val (__ReflEnv-entries env)))))

  (defn __env_find_by_id ((xs __ReflEnvList) (sid I64)) Any
    (match xs
      (RENil (raise "BindingNotExposed: lexical binding not exposed in environment"))
      ((RECons _ id v rest)
        (if (= id sid) v (__env_find_by_id rest sid)))))

  (defn __env_has_id ((xs __ReflEnvList) (sid I64)) Bool
    (match xs
      (RENil false)
      ((RECons _ id _ rest)
        (if (= id sid) true (__env_has_id rest sid)))))

  (defn __env_find_by_name ((xs __ReflEnvList) (name String)) Any
    (match xs
      (RENil (raise (string-concat "UnboundError: unbound identifier " name)))
      ((RECons n _ v rest)
        (if (string=? n name) v (__env_find_by_name rest name)))))

  (defn __env_find_id_by_name ((xs __ReflEnvList) (name String)) I64
    (match xs
      (RENil -1i64)
      ((RECons n id _ rest)
        (if (string=? n name) id (__env_find_id_by_name rest name)))))

  (defn __env_has_name ((xs __ReflEnvList) (name String)) Bool
    (match xs
      (RENil false)
      ((RECons n _ _ rest)
        (if (string=? n name) true (__env_has_name rest name)))))

  (defn __refl_env_lookup ((env __ReflEnv) (sym __ReflSym)) Any
    (let ((name (__ReflSym-name sym))
          (xs (__ReflEnv-entries env)))
      (if (__env_has_name xs name)
          (__env_find_by_name xs name)
          (if (__defs_has_name (__ReflEnv-defs env) name)
              (__lookup_def_fn name env)
              (raise (string-concat "UnboundError: unbound identifier " name))))))

  (defn __refl_make_vau ((f (Fn (__ReflSList __ReflEnv) Any ! (Read Write Alloc Io Raise)))) __ReflVau
    (make-__ReflVau f))

  (defn __refl_operate ((op __ReflVau) (args __ReflSList) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    ((__ReflVau-invoke op) args env))

  (defn __refl_make_callable ((f (Fn (__ReflValList) Any ! (Read Write Alloc Io Raise))) (wrapper String)) __ReflCallable
    (make-__ReflCallable f wrapper))

  (defn __refl_slist_head ((xs __ReflSList)) __ReflSyntax
    (match xs
      (SLNil (raise "ArityError: expected operand"))
      ((SLCons h _) h)))

  (defn __refl_slist_tail ((xs __ReflSList)) __ReflSList
    (match xs
      (SLNil (raise "ArityError: expected operand"))
      ((SLCons _ t) t)))

  (defn __refl_slist_len ((xs __ReflSList)) I64
    (match xs
      (SLNil 0)
      ((SLCons _ t) (+ 1 (__refl_slist_len t)))))

  (defn __refl_slist_expect_empty ((xs __ReflSList)) Unit
    (match xs
      (SLNil ())
      ((SLCons _ _) (raise "ArityError: too many operands"))))

  (defn __refl_vlist_head ((xs __ReflValList)) Any
    (match xs
      (VLNil (raise "ArityError: expected argument"))
      ((VLCons h _) h)))

  (defn __refl_vlist_tail ((xs __ReflValList)) __ReflValList
    (match xs
      (VLNil (raise "ArityError: expected argument"))
      ((VLCons _ t) t)))

  (defn __refl_vlist_expect_empty ((xs __ReflValList)) Unit
    (match xs
      (VLNil ())
      ((VLCons _ _) (raise "ArityError: too many arguments"))))

  (defn __lookup_ident ((stx __ReflSyntax) (name String) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (let ((rid (__ReflSyntax-resolved stx))
          (xs (__ReflEnv-entries env)))
      (if (>= rid 0)
          (__env_find_by_id xs rid)
          (if (__env_has_name xs name)
              (__env_find_by_name xs name)
              (if (__defs_has_name (__ReflEnv-defs env) name)
                  (__lookup_def_fn name env)
                  (raise (string-concat "UnboundError: unbound identifier " name)))))))

  (defn __nameset_has ((ns __NameSet) (name String)) Bool
    (match ns
      (NSNil false)
      ((NSCons h t) (if (string=? h name) true (__nameset_has t name)))))

  (defn __bidset_has ((bs __BidSet) (bid I64)) Bool
    (match bs
      (BSNil false)
      ((BSCons h t) (if (= h bid) true (__bidset_has t bid)))))

  (defn __hyg_name ((bid I64)) String
    (string-concat "__hyg_bid_" (i64->string bid)))

  (defn __parse_u64 ((s String)) U64
    (let ((n (string-byte-len s)))
      (loop ((i 0usize) (acc 0u64))
        (if (= i n) acc
            (let ((b (string-byte-at s i)))
              (if (and (>= b 48u8) (<= b 57u8))
                  (recur (+ i 1usize) (+ (* acc 10u64) (as-u64 (- b 48u8))))
                  acc))))))

  (defn __parse_bigint ((s String)) BigInt
    (let ((n (string-byte-len s)))
      (if (= n 0usize) (i64->bigint 0)
          (let* ((neg (= (string-byte-at s 0usize) 45u8))
                 (start (if neg 1usize 0usize))
                 (ten (i64->bigint 10))
                 (mag (loop ((i start) (acc (i64->bigint 0)))
                        (if (= i n) acc
                            (let ((b (string-byte-at s i)))
                              (if (and (>= b 48u8) (<= b 57u8))
                                  (recur (+ i 1usize)
                                         (big+ (big* acc ten) (i64->bigint (as-i64 (- b 48u8)))))
                                  acc))))))
            (if neg (big-neg mag) mag)))))

  (defn __env_len ((xs __ReflEnvList)) USize
    (loop ((cur xs) (n 0usize))
      (match cur
        (RENil n)
        ((RECons _ _ _ t) (recur t (+ n 1usize))))))

  (defn __is_valid_ident ((s String)) Bool
    (let ((n (string-byte-len s)))
      (if (or (= n 0usize)
              (or (string=? s ".")
                  (or (string=? s "true")
                      (or (string=? s "false") (string=? s "nil")))))
          false
          (let ((b0 (string-byte-at s 0usize)))
            (if (or (= b0 58u8)
                    (or (and (>= b0 48u8) (<= b0 57u8))
                        (and (or (= b0 43u8) (= b0 45u8))
                             (and (> n 1usize)
                                  (let ((b1 (string-byte-at s 1usize)))
                                    (and (>= b1 48u8) (<= b1 57u8)))))))
                false
                (loop ((i 0usize))
                  (if (= i n) true
                      (let ((b (string-byte-at s i)))
                        (if (or (<= b 32u8)
                                (or (= b 127u8)
                                    (or (= b 34u8)
                                        (or (= b 35u8)
                                            (or (= b 39u8)
                                                (or (= b 40u8)
                                                    (or (= b 41u8)
                                                        (or (= b 44u8)
                                                            (or (= b 59u8)
                                                                (or (= b 91u8)
                                                                    (or (= b 93u8) (= b 96u8))))))))))))
                            false
                            (recur (+ i 1usize)))))))))))

  (defn __hex_digit ((n U8)) U8
    (if (< n 10u8) (+ 48u8 n) (+ 87u8 n)))

  (defn __escape_str ((s String)) String
    (let* ((n (string-byte-len s))
           (cap (+ (* n 4usize) 2usize))
           (buf (the (Buffer U8) (make-zeroed-buffer cap))))
      (buffer-set! buf 0usize 34u8)
      (let ((len (loop ((i 0usize) (k 1usize))
                   (if (= i n)
                       (begin (buffer-set! buf k 34u8) (+ k 1usize))
                       (let ((b (string-byte-at s i)))
                         (if (= b 34u8)
                             (begin (buffer-set! buf k 92u8) (buffer-set! buf (+ k 1usize) 34u8) (recur (+ i 1usize) (+ k 2usize)))
                             (if (= b 92u8)
                                 (begin (buffer-set! buf k 92u8) (buffer-set! buf (+ k 1usize) 92u8) (recur (+ i 1usize) (+ k 2usize)))
                                 (if (= b 10u8)
                                     (begin (buffer-set! buf k 92u8) (buffer-set! buf (+ k 1usize) 110u8) (recur (+ i 1usize) (+ k 2usize)))
                                     (if (= b 13u8)
                                         (begin (buffer-set! buf k 92u8) (buffer-set! buf (+ k 1usize) 114u8) (recur (+ i 1usize) (+ k 2usize)))
                                         (if (= b 9u8)
                                             (begin (buffer-set! buf k 92u8) (buffer-set! buf (+ k 1usize) 116u8) (recur (+ i 1usize) (+ k 2usize)))
                                             (if (= b 0u8)
                                                 (begin (buffer-set! buf k 92u8) (buffer-set! buf (+ k 1usize) 48u8) (recur (+ i 1usize) (+ k 2usize)))
                                                 (if (or (< b 32u8) (= b 127u8))
                                                     (begin
                                                       (buffer-set! buf k 92u8)
                                                       (buffer-set! buf (+ k 1usize) 120u8)
                                                       (buffer-set! buf (+ k 2usize) (__hex_digit (shr b 4u32)))
                                                       (buffer-set! buf (+ k 3usize) (__hex_digit (bit-and b 15u8)))
                                                       (recur (+ i 1usize) (+ k 4usize)))
                                                     (begin (buffer-set! buf k b) (recur (+ i 1usize) (+ k 1usize)))))))))))))))
        (let ((out (the (Buffer U8) (make-zeroed-buffer len))))
          (loop ((i 0usize))
            (if (= i len) (bytes->string out)
                (begin (buffer-set! out i (buffer-ref buf i)) (recur (+ i 1usize)))))))))

  (defn __char_to_src ((c Char)) String
    (let ((cp (char->u32 c)))
      (if (= cp 10u32) "#\\newline"
          (if (= cp 9u32) "#\\tab"
              (if (= cp 13u32) "#\\return"
                  (if (= cp 32u32) "#\\space"
                      (if (= cp 0u32) "#\\nul"
                          (if (= cp 92u32) "#\\backslash"
                              (if (= cp 34u32) "#\\quote"
                                  (if (or (< cp 32u32) (= cp 127u32))
                                      (let ((b (the (Buffer U8) (make-zeroed-buffer 6usize))))
                                        (buffer-set! b 0usize 35u8)
                                        (buffer-set! b 1usize 92u8)
                                        (buffer-set! b 2usize 117u8)
                                        (buffer-set! b 3usize 123u8)
                                        (buffer-set! b 4usize (__hex_digit (as-u8 (shr cp 4u32))))
                                        (buffer-set! b 5usize (__hex_digit (as-u8 (bit-and cp 15u32))))
                                        (string-concat (bytes->string b) "}"))
                                      (string-concat "#\\" (char->string c))))))))))))

  (defn __datum_list_to_src ((d __ReflDatum)) String
    (match d
      (RDNil "")
      ((RDPair h RDNil) (__datum_to_src h))
      ((RDPair h t)
        (match t
          ((RDPair _ _) (string-concat (__datum_to_src h) (string-concat " " (__datum_list_to_src t))))
          (_ (string-concat (__datum_to_src h) (string-concat " . " (__datum_to_src t))))))
      (_ (__datum_to_src d))))

  (defn __datum_to_src ((d __ReflDatum)) String
    (match d
      (RDNil "()")
      ((RDBool b) (if b "true" "false"))
      ((RDChar c) (__char_to_src c))
      ((RDInt n) (i64->string n))
      ((RDFloat f)
        (if (!= f f) "(/ 0.0 0.0)"
            (if (= f (/ 1.0 0.0)) "(/ 1.0 0.0)"
                (if (= f (/ -1.0 0.0)) "(/ -1.0 0.0)"
                    (f64->string f)))))
      ((RDStr s) (__escape_str s))
      ((RDSym name) name)
      ((RDPair _ _) (string-concat "(" (string-concat (__datum_list_to_src d) ")")))
      ((RDNumLit raw) raw)))

  (defn __slist_to_src ((xs __ReflSList)) String
    (match xs
      (SLNil "")
      ((SLCons h SLNil) (__stx_to_src h))
      ((SLCons h t) (string-concat (__stx_to_src h) (string-concat " " (__slist_to_src t))))))

  (defn __stx_to_src ((s __ReflSyntax)) String
    (if (__ReflSyntax-is-list s)
        (string-concat "(" (string-concat (__slist_to_src (__ReflSyntax-items s)) ")"))
        (__datum_to_src (__ReflSyntax-datum s))))

  (defn __defs_has_name ((ds __ReflDefList) (name String)) Bool
    (match ds
      (RDfNil false)
      ((RDfCons n _ _ _ _ _ _ _ rest)
        (if (string=? n name) true (__defs_has_name rest name)))))

  (defn __is_param_marker ((s String)) Bool
    (or (string=? s "&optional") (or (string=? s "&rest") (string=? s "&key"))))

  (defn __starts_upper ((s String)) Bool
    (if (> (string-byte-len s) 0usize)
        (let ((b (string-byte-at s 0usize)))
          (and (>= b 65u8) (<= b 90u8)))
        false))

  (defn __is_ident_delim ((b U8)) Bool
    (or (= b 32u8) (or (= b 10u8) (or (= b 13u8) (or (= b 9u8) (= b 41u8))))))

  (defn __str_has_prefixed_ident ((hay String) (prefix String) (name String)) Bool
    (let* ((needle (string-concat prefix name))
           (hn (string-byte-len hay))
           (nn (string-byte-len needle)))
      (if (> nn hn)
          false
          (loop ((i 0usize))
            (if (> (+ i nn) hn)
                false
                (let ((matched (loop ((j 0usize))
                                 (if (= j nn) true
                                     (if (= (string-byte-at hay (+ i j)) (string-byte-at needle j))
                                         (recur (+ j 1usize))
                                         false)))))
                  (if (and matched (or (= (+ i nn) hn) (__is_ident_delim (string-byte-at hay (+ i nn)))))
                      true
                      (recur (+ i 1usize)))))))))

  (defn __env_types_has ((env-types String) (name String)) Bool
    (if (= (string-byte-len env-types) 0usize)
        false
        (or (__str_has_prefixed_ident env-types "(record " name)
            (or (__str_has_prefixed_ident env-types "(record (" name)
                (or (__str_has_prefixed_ident env-types "(data " name)
                    (or (__str_has_prefixed_ident env-types "(data (" name)
                        (or (__str_has_prefixed_ident env-types "(deftype " name)
                            (__str_has_prefixed_ident env-types "(deftype (" name))))))))

  (defn __is_builtin_atom_type ((s String)) Bool
    (or (string=? s "I8") (or (string=? s "I16") (or (string=? s "I32") (or (string=? s "I64")
    (or (string=? s "ISize") (or (string=? s "U8") (or (string=? s "U16") (or (string=? s "U32")
    (or (string=? s "U64") (or (string=? s "USize") (or (string=? s "F32") (or (string=? s "F64")
    (or (string=? s "Bool") (or (string=? s "Char") (or (string=? s "String") (or (string=? s "Unit")
    (or (string=? s "Never") (or (string=? s "Any") (or (string=? s "BigInt") (or (string=? s "Symbol")
    (or (string=? s "Datum") (or (string=? s "Syntax") (or (string=? s "Environment") (or (string=? s "Operative")
    (or (string=? s "TaskScope") (or (string=? s "FileHandle") (or (string=? s "TcpListener")
    (or (string=? s "TcpStream") (string=? s "ProcessHandle"))))))))))))))))))))))))))))))

  (defn __is_builtin_type_ctor ((s String)) Bool
    (or (string=? s "Buffer") (or (string=? s "FrozenBuffer") (or (string=? s "Slice") (or (string=? s "ReadSlice")
    (or (string=? s "Cell") (or (string=? s "Array") (or (string=? s "Option") (or (string=? s "Result")
    (or (string=? s "Task") (or (string=? s "Channel") (or (string=? s "Continuation") (or (string=? s "ScratchSlice")
    (or (string=? s "List") (or (string=? s "Vec") (or (string=? s "Map") (or (string=? s "PersistentVec")
    (or (string=? s "PersistentMap") (or (string=? s "Pair") (string=? s "Tuple"))))))))))))))))))))

  (defn __all_type_args ((xs __ReflSList) (sh __NameSet) (env-types String)) Bool
    (match xs
      (SLNil true)
      ((SLCons h t)
        (let ((ok (match (__ReflSyntax-datum h)
                    ((RDInt _) true)
                    ((RDNumLit _) true)
                    (_ (__looks_like_type_stx h sh env-types)))))
          (if ok (__all_type_args t sh env-types) false)))))

  (defn __looks_like_type_stx ((s __ReflSyntax) (sh __NameSet) (env-types String)) Bool
    (if (__ReflSyntax-is-list s)
        (match (__ReflSyntax-items s)
          ((SLCons h tail)
            (match (__ReflSyntax-datum h)
              ((RDSym hn)
                (and (not (__nameset_has sh hn))
                     (if (or (string=? hn "Fn") (string=? hn "->"))
                         true
                         (and (or (__is_builtin_type_ctor hn) (__env_types_has env-types hn))
                              (__all_type_args tail sh env-types)))))
              (_ false)))
          (SLNil false))
        (match (__ReflSyntax-datum s)
          ((RDSym sn)
            (and (not (__nameset_has sh sn))
                 (or (__is_builtin_atom_type sn)
                     (or (__env_types_has env-types sn)
                         (and (= (string-byte-len sn) 1usize) (__starts_upper sn))))))
          (_ false))))

  (defn __is_kw_pair ((p __ReflSyntax)) Bool
    (if (__ReflSyntax-is-list p)
        (match (__ReflSyntax-items p)
          ((SLCons k (SLCons _ SLNil))
            (match (__ReflSyntax-datum k)
              ((RDSym kn)
                (and (> (string-byte-len kn) 0usize) (= (string-byte-at kn 0usize) 58u8)))
              (_ false)))
          (_ false))
        false))

  (defn __add_param_head ((p __ReflSyntax) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (if (__ReflSyntax-is-list p)
        (if (__is_kw_pair p)
            ;; Renamed keyword parameter `(:label var)`
            (match (__ReflSyntax-items p)
              ((SLCons _ (SLCons var _))
                (match (__ReflSyntax-datum var)
                  ((RDSym vn) (NSCons vn acc))
                  (_ acc)))
              (_ acc))
            ;; Destructuring pattern head `((Some v) (Option I64))`
            (__collect_pat_names p env-xs acc))
        (match (__ReflSyntax-datum p)
          ((RDSym pn) (if (or (__is_param_marker pn) (string=? pn "_")) acc (NSCons pn acc)))
          (_ acc))))

  (defn __add_param_binders ((item __ReflSyntax) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (if (__ReflSyntax-is-list item)
        (match (__ReflSyntax-items item)
          ((SLCons p rest)
            (let ((is-ctor-pat (if (__ReflSyntax-is-list p)
                                   false
                                   (match (__ReflSyntax-datum p)
                                     ((RDSym pn) (__starts_upper pn))
                                     (_ false)))))
              (if is-ctor-pat
                  ;; Destructuring constructor/record pattern `(Some v)` or `(Point (x a) (y b))`
                  (__collect_pat_names item env-xs acc)
                  (match rest
                    ((SLCons _ (SLCons _ (SLCons sup SLNil)))
                      (let ((a1 (__add_param_head p env-xs acc)))
                        (match (__ReflSyntax-datum sup)
                          ((RDSym sn) (NSCons sn a1))
                          (_ a1))))
                    (_ (__add_param_head p env-xs acc))))))
          (SLNil acc))
        (__add_param_head item env-xs acc)))

  (defn __collect_param_names ((ps __ReflSList) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (match ps
      (SLNil acc)
      ((SLCons item rest)
        (__collect_param_names rest env-xs (__add_param_binders item env-xs acc)))))

  (defn __fn_params_hygienic_ex ((ps __ReflSList) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (match ps
      (SLNil "")
      ((SLCons item rest)
        (let* ((part (if (__ReflSyntax-is-list item)
                         (let ((is-ctor-pat (match (__ReflSyntax-items item)
                                              ((SLCons p _)
                                                (if (__ReflSyntax-is-list p)
                                                    false
                                                    (match (__ReflSyntax-datum p)
                                                      ((RDSym pn) (__starts_upper pn))
                                                      (_ false))))
                                              (SLNil false))))
                           (if is-ctor-pat
                               (__stx_to_src item)
                               (match (__ReflSyntax-items item)
                                 ((SLCons p (SLCons pty (SLCons def-expr (SLCons sup SLNil))))
                                   (string-concat "(" (string-concat (__stx_to_src p)
                                     (string-concat " " (string-concat (__stx_to_src pty)
                                       (string-concat " " (string-concat (__stx_to_src_hygienic_ex def-expr env sh freeze-free)
                                         (string-concat " " (string-concat (__stx_to_src sup) ")")))))))))
                                 ((SLCons p (SLCons pty (SLCons def-expr SLNil)))
                                   (string-concat "(" (string-concat (__stx_to_src p)
                                     (string-concat " " (string-concat (__stx_to_src pty)
                                       (string-concat " " (string-concat (__stx_to_src_hygienic_ex def-expr env sh freeze-free) ")")))))))
                                 (_ (__stx_to_src item)))))
                         (__stx_to_src item)))
               (sh2 (__add_param_binders item (__ReflEnv-entries env) sh)))
          (match rest
            (SLNil part)
            (_ (string-concat part (string-concat " " (__fn_params_hygienic_ex rest env sh2 freeze-free)))))))))

  (defn __fn_rest_hygienic_ex ((rest __ReflSList) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (match rest
      ((SLCons r0 (SLCons r1 (SLCons r2 body-rest)))
        (let ((is-bang0 (match (__ReflSyntax-datum r0) ((RDSym s) (string=? s "!")) (_ false)))
              (is-bang1 (match (__ReflSyntax-datum r1) ((RDSym s) (string=? s "!")) (_ false))))
          (if (and is-bang1 (match body-rest (SLNil false) (_ true)))
              ;; `(RetTy ! Effs body...)`
              (string-concat (__stx_to_src r0)
                (string-concat " ! "
                  (string-concat (__stx_to_src r2)
                    (string-concat " " (__slist_to_src_hygienic_ex body-rest env sh freeze-free)))))
              (if is-bang0
                  ;; `(! Effs body...)`
                  (string-concat "! "
                    (string-concat (__stx_to_src r1)
                      (string-concat " " (__slist_to_src_hygienic_ex (SLCons r2 body-rest) env sh freeze-free))))
                  (if (__looks_like_type_stx r0 sh (__ReflEnv-types env))
                      ;; `(RetTy body...)`
                      (string-concat (__stx_to_src r0)
                        (string-concat " " (__slist_to_src_hygienic_ex (SLCons r1 (SLCons r2 body-rest)) env sh freeze-free)))
                      (__slist_to_src_hygienic_ex rest env sh freeze-free))))))
      ((SLCons r0 (SLCons r1 SLNil))
        (if (__looks_like_type_stx r0 sh (__ReflEnv-types env))
            (string-concat (__stx_to_src r0)
              (string-concat " " (__stx_to_src_hygienic_ex r1 env sh freeze-free)))
            (__slist_to_src_hygienic_ex rest env sh freeze-free)))
      (_ (__slist_to_src_hygienic_ex rest env sh freeze-free))))

  (defn __collect_let_bind_names ((item __ReflSyntax) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (if (__ReflSyntax-is-list item)
        (match (__ReflSyntax-items item)
          ((SLCons pat _)
            (if (__ReflSyntax-is-list pat)
                (__collect_pat_names pat env-xs acc)
                (match (__ReflSyntax-datum pat)
                  ((RDSym vn) (if (string=? vn "_") acc (NSCons vn acc)))
                  (_ acc))))
          (SLNil acc))
        acc))

  (defn __collect_let_binds_names ((bs __ReflSList) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (match bs
      (SLNil acc)
      ((SLCons item rest)
        (__collect_let_binds_names rest env-xs (__collect_let_bind_names item env-xs acc)))))

  (defn __collect_pat_list_names ((ps __ReflSList) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (match ps
      (SLNil acc)
      ((SLCons item rest)
        (__collect_pat_list_names rest env-xs (__collect_pat_names item env-xs acc)))))

  (defn __collect_pat_names ((pat __ReflSyntax) (env-xs __ReflEnvList) (acc __NameSet)) __NameSet
    (if (__ReflSyntax-is-list pat)
        (match (__ReflSyntax-items pat)
          (SLNil acc)
          ((SLCons head tail)
            (match (__ReflSyntax-datum head)
              ((RDSym hn)
                (if (string=? hn "quote")
                    acc
                    (__collect_pat_list_names tail env-xs acc)))
              (_ (__collect_pat_list_names tail env-xs acc)))))
        (match (__ReflSyntax-datum pat)
          ((RDSym pn)
            (let ((plen (string-byte-len pn)))
              (if (or (= plen 0usize) (or (string=? pn "_") (or (string=? pn "true") (string=? pn "false"))))
                  acc
                  (let ((b0 (string-byte-at pn 0usize))
                        (rid (__ReflSyntax-resolved pat)))
                    (if (and (>= b0 65u8) (<= b0 90u8))
                        (if (and (>= rid 0) (__env_has_id env-xs rid))
                            (NSCons pn acc)
                            acc)
                        (NSCons pn acc))))))
          (_ acc))))

  (defn __match_arms_hygienic_ex ((arms __ReflSList) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (match arms
      (SLNil "")
      ((SLCons arm rest)
        (let ((part (if (__ReflSyntax-is-list arm)
                        (match (__ReflSyntax-items arm)
                          ((SLCons pat body)
                            (let* ((sh2 (__collect_pat_names pat (__ReflEnv-entries env) sh))
                                   (bsrc (__slist_to_src_hygienic_ex body env sh2 freeze-free)))
                              (string-concat "(" (string-concat (__stx_to_src pat)
                                (string-concat " " (string-concat bsrc ")"))))))
                          (SLNil "()"))
                        (__stx_to_src_hygienic_ex arm env sh freeze-free))))
          (match rest
            (SLNil part)
            (_ (string-concat part (string-concat " " (__match_arms_hygienic_ex rest env sh freeze-free)))))))))

  (defn __slist_to_src_hygienic_ex ((xs __ReflSList) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (match xs
      (SLNil "")
      ((SLCons h SLNil) (__stx_to_src_hygienic_ex h env sh freeze-free))
      ((SLCons h t)
        (string-concat (__stx_to_src_hygienic_ex h env sh freeze-free)
          (string-concat " " (__slist_to_src_hygienic_ex t env sh freeze-free))))))

  (defn __let_binds_hygienic_ex ((bs __ReflSList) (env __ReflEnv) (sh __NameSet) (seq Bool) (freeze-free Bool)) String
    (match bs
      (SLNil "")
      ((SLCons item rest)
        (let* ((part (if (__ReflSyntax-is-list item)
                         (match (__ReflSyntax-items item)
                           ((SLCons v (SLCons ty (SLCons init SLNil)))
                             (string-concat "(" (string-concat (__stx_to_src v)
                               (string-concat " " (string-concat (__stx_to_src ty)
                                 (string-concat " " (string-concat (__stx_to_src_hygienic_ex init env sh freeze-free) ")")))))))
                           ((SLCons v (SLCons init SLNil))
                             (string-concat "(" (string-concat (__stx_to_src v)
                               (string-concat " " (string-concat (__stx_to_src_hygienic_ex init env sh freeze-free) ")")))))
                           (_ (__stx_to_src_hygienic_ex item env sh freeze-free)))
                         (__stx_to_src_hygienic_ex item env sh freeze-free)))
               (sh2 (if seq
                        (__collect_let_bind_names item (__ReflEnv-entries env) sh)
                        sh)))
          (match rest
            (SLNil part)
            (_ (string-concat part (string-concat " " (__let_binds_hygienic_ex rest env sh2 seq freeze-free)))))))))

  (defn __stx_to_src_hygienic ((s __ReflSyntax) (env __ReflEnv) (sh __NameSet)) String
    (__stx_to_src_hygienic_ex s env sh false))

  (defn __try_catch_hygienic_ex ((clause __ReflSyntax) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (if (__ReflSyntax-is-list clause)
        (match (__ReflSyntax-items clause)
          ((SLCons ch (SLCons bform body))
            (let ((is-catch (match (__ReflSyntax-datum ch) ((RDSym cn) (string=? cn "catch")) (_ false))))
              (if is-catch
                  (let* ((sh2 (if (__ReflSyntax-is-list bform)
                                  (match (__ReflSyntax-items bform)
                                    ((SLCons ev _)
                                      (match (__ReflSyntax-datum ev)
                                        ((RDSym en) (if (string=? en "_") sh (NSCons en sh)))
                                        (_ sh)))
                                    (SLNil sh))
                                  (match (__ReflSyntax-datum bform)
                                    ((RDSym en) (if (string=? en "_") sh (NSCons en sh)))
                                    (_ sh))))
                         (bodysrc (__slist_to_src_hygienic_ex body env sh2 freeze-free)))
                    (string-concat "(catch " (string-concat (__stx_to_src bform)
                      (string-concat " " (string-concat bodysrc ")")))))
                  (__stx_to_src_hygienic_ex clause env sh freeze-free))))
          (_ (__stx_to_src_hygienic_ex clause env sh freeze-free)))
        (__stx_to_src_hygienic_ex clause env sh freeze-free)))

  (defn __try_clauses_hygienic_ex ((xs __ReflSList) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (match xs
      (SLNil "")
      ((SLCons h SLNil) (__try_catch_hygienic_ex h env sh freeze-free))
      ((SLCons h t)
        (string-concat (__try_catch_hygienic_ex h env sh freeze-free)
          (string-concat " " (__try_clauses_hygienic_ex t env sh freeze-free))))))

  (defn __stx_to_src_hygienic_ex ((s __ReflSyntax) (env __ReflEnv) (sh __NameSet) (freeze-free Bool)) String
    (if (__ReflSyntax-is-list s)
        (match (__ReflSyntax-items s)
          ((SLCons head tail)
            (match (__ReflSyntax-datum head)
              ((RDSym hn)
                (let ((is-core (and (< (__ReflSyntax-resolved head) 0)
                                    (and (not (__nameset_has sh hn))
                                         (and (not (__env_has_name (__ReflEnv-entries env) hn))
                                              (not (__defs_has_name (__ReflEnv-defs env) hn)))))))
                  (if (and is-core (or (string=? hn "quote") (string=? hn "syntax")))
                      (__stx_to_src s)
                      (if (and is-core
                               (or (string=? hn "expect")
                                   (or (string=? hn "try-cast")
                                       (or (string=? hn "the") (string=? hn "make-array")))))
                          (match tail
                            ((SLCons ty-stx (SLCons val-stx SLNil))
                              (string-concat "(" (string-concat hn
                                (string-concat " " (string-concat (__stx_to_src ty-stx)
                                  (string-concat " " (string-concat (__stx_to_src_hygienic_ex val-stx env sh freeze-free) ")")))))))
                            (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                          (if (and is-core
                                   (or (string=? hn "let") (or (string=? hn "let*") (or (string=? hn "letrec") (string=? hn "loop")))))
                          (match tail
                            ((SLCons bform body)
                              (if (__ReflSyntax-is-list bform)
                                  (let* ((blist (__ReflSyntax-items bform))
                                         (sh-all (__collect_let_binds_names blist (__ReflEnv-entries env) sh))
                                         (init-sh (if (string=? hn "letrec") sh-all sh))
                                         (seq (string=? hn "let*"))
                                         (bsrc (__let_binds_hygienic_ex blist env init-sh seq freeze-free))
                                         (bodysrc (__slist_to_src_hygienic_ex body env sh-all freeze-free)))
                                    (string-concat "(" (string-concat hn
                                      (string-concat " (" (string-concat bsrc
                                        (string-concat ") " (string-concat bodysrc ")")))))))
                                  (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                            (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                          (if (and is-core (or (string=? hn "fn") (string=? hn "lambda")))
                              (match tail
                                ((SLCons pform rest)
                                  (if (__ReflSyntax-is-list pform)
                                      (let* ((plist (__ReflSyntax-items pform))
                                             (psrc (__fn_params_hygienic_ex plist env sh freeze-free))
                                             (sh2 (__collect_param_names plist (__ReflEnv-entries env) sh))
                                             (rest-src (__fn_rest_hygienic_ex rest env sh2 freeze-free)))
                                        (string-concat "(" (string-concat hn
                                          (string-concat " (" (string-concat psrc
                                            (string-concat ") " (string-concat rest-src ")")))))))
                                      (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                              (if (and is-core (string=? hn "vau"))
                                  (match tail
                                    ((SLCons pform (SLCons eparam body))
                                      (let* ((sh1 (if (__ReflSyntax-is-list pform)
                                                      (__collect_param_names (__ReflSyntax-items pform) (__ReflEnv-entries env) sh)
                                                      sh))
                                             (sh2 (match (__ReflSyntax-datum eparam)
                                                    ((RDSym en) (if (string=? en "_") sh1 (NSCons en sh1)))
                                                    (_ sh1)))
                                             (bodysrc (match body
                                                        ((SLCons r0 (SLCons r1 more))
                                                          (if (__looks_like_type_stx r0 sh2 (__ReflEnv-types env))
                                                              (string-concat (__stx_to_src r0)
                                                                (string-concat " " (__slist_to_src_hygienic_ex (SLCons r1 more) env sh2 freeze-free)))
                                                              (__slist_to_src_hygienic_ex body env sh2 freeze-free)))
                                                        (_ (__slist_to_src_hygienic_ex body env sh2 freeze-free)))))
                                        (string-concat "(vau " (string-concat (__stx_to_src pform)
                                          (string-concat " " (string-concat (__stx_to_src eparam)
                                            (string-concat " " (string-concat bodysrc ")"))))))))
                                    (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                  (if (and is-core (string=? hn "for"))
                                      (match tail
                                        ((SLCons bform body)
                                          (if (__ReflSyntax-is-list bform)
                                              (match (__ReflSyntax-items bform)
                                                ((SLCons iv hdr-rest)
                                                  (let* ((sh2 (match (__ReflSyntax-datum iv)
                                                                ((RDSym iname) (if (string=? iname "_") sh (NSCons iname sh)))
                                                                (_ sh)))
                                                         (hdr-src (__slist_to_src_hygienic_ex hdr-rest env sh freeze-free))
                                                         (bodysrc (__slist_to_src_hygienic_ex body env sh2 freeze-free)))
                                                    (string-concat "(for (" (string-concat (__stx_to_src iv)
                                                      (string-concat " " (string-concat hdr-src
                                                        (string-concat ") " (string-concat bodysrc ")"))))))))
                                                (SLNil (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                              (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                        (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                      (if (and is-core (string=? hn "try"))
                                          (string-concat "(try " (string-concat (__try_clauses_hygienic_ex tail env sh freeze-free) ")"))
                                          (if (and is-core (string=? hn "catch"))
                                              (match tail
                                                ((SLCons bform body)
                                                  (let* ((sh2 (if (__ReflSyntax-is-list bform)
                                                                  (match (__ReflSyntax-items bform)
                                                                    ((SLCons ev _)
                                                                      (match (__ReflSyntax-datum ev)
                                                                        ((RDSym en) (if (string=? en "_") sh (NSCons en sh)))
                                                                        (_ sh)))
                                                                    (SLNil sh))
                                                                  (match (__ReflSyntax-datum bform)
                                                                    ((RDSym en) (if (string=? en "_") sh (NSCons en sh)))
                                                                    (_ sh))))
                                                         (bodysrc (__slist_to_src_hygienic_ex body env sh2 freeze-free)))
                                                    (string-concat "(catch " (string-concat (__stx_to_src bform)
                                                      (string-concat " " (string-concat bodysrc ")"))))))
                                                (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                          (if (and is-core (string=? hn "match"))
                                              (match tail
                                                ((SLCons scrut arms)
                                                  (let* ((ssrc (__stx_to_src_hygienic_ex scrut env sh freeze-free))
                                                         (asrc (__match_arms_hygienic_ex arms env sh freeze-free)))
                                                    (string-concat "(match " (string-concat ssrc
                                                      (string-concat " " (string-concat asrc ")"))))))
                                                (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                              (if (and is-core (or (string=? hn "with-scratch") (string=? hn "with-task-scope")))
                                                  (match tail
                                                    ((SLCons bform body)
                                                      (let* ((sh2 (if (__ReflSyntax-is-list bform)
                                                                      (match (__ReflSyntax-items bform)
                                                                        ((SLCons bv _)
                                                                          (match (__ReflSyntax-datum bv)
                                                                            ((RDSym bn) (NSCons bn sh))
                                                                            (_ sh)))
                                                                        (SLNil sh))
                                                                      sh))
                                                             (bform-src
                                                               (if (and (string=? hn "with-scratch") (__ReflSyntax-is-list bform))
                                                                   (match (__ReflSyntax-items bform)
                                                                     ((SLCons bv (SLCons bty (SLCons blen SLNil)))
                                                                       (string-concat "(" (string-concat (__stx_to_src bv)
                                                                         (string-concat " " (string-concat (__stx_to_src bty)
                                                                           (string-concat " " (string-concat (__stx_to_src_hygienic_ex blen env sh freeze-free) ")")))))))
                                                                     (_ (__stx_to_src bform)))
                                                                   (__stx_to_src bform)))
                                                             (bodysrc (__slist_to_src_hygienic_ex body env sh2 freeze-free)))
                                                        (string-concat "(" (string-concat hn
                                                          (string-concat " " (string-concat bform-src
                                                            (string-concat " " (string-concat bodysrc ")"))))))))
                                                    (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))
                                                  (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")"))))))))))))))
              (_ (string-concat "(" (string-concat (__slist_to_src_hygienic_ex (__ReflSyntax-items s) env sh freeze-free) ")")))))
          (SLNil "()"))
        (let ((d (__ReflSyntax-datum s)))
          (match d
            ((RDSym name)
              (if (__nameset_has sh name)
                  name
                  (let ((rid (__ReflSyntax-resolved s)))
                    (if (>= rid 0)
                        (if (__env_has_id (__ReflEnv-entries env) rid)
                            (__hyg_name rid)
                            (raise (string-concat "BindingNotExposed: lexical binding `"
                              (string-concat name "` is not exposed in environment"))))
                        (if freeze-free
                            (let ((ebid (__env_find_id_by_name (__ReflEnv-entries env) name)))
                              (if (>= ebid 0)
                                  (__hyg_name ebid)
                                  (let ((df-in (__defs_find_internal (__ReflEnv-defs env) name)))
                                    (if (> (string-byte-len df-in) 0usize)
                                        df-in
                                        (__datum_to_src d)))))
                            (__datum_to_src d))))))
            (_ (__datum_to_src d))))))

  (defn __subst_idx ((tmpl String) (idx-str String)) String
    (let ((pos (string-index-of tmpl "__IDX__")))
      (if (< pos 0) tmpl
          (let ((p (as-usize pos))
                (n (string-byte-len tmpl)))
            (string-concat (string-slice tmpl 0usize p)
              (string-concat idx-str (string-slice tmpl (+ p 7usize) n)))))))

  (defn __is_windows_host () Bool
    (or __REFL_IS_WINDOWS_PLACEHOLDER__
        (or (env-has? "ComSpec") (env-has? "WINDIR"))))

  (defn __dirname ((p String)) String
    (let ((n (string-byte-len p)))
      (loop ((i n))
        (if (= i 0usize) ""
            (let ((b (string-byte-at p (- i 1usize))))
              (if (or (= b 47u8) (= b 92u8))
                  (string-slice p 0usize (- i 1usize))
                  (recur (- i 1usize))))))))

  (defn __find_flisp_bin () String
    (if (env-has? "FLISP_BIN")
        (let ((v (env-get "FLISP_BIN")))
          (if (> (string-byte-len v) 0usize) v "flisp"))
        (let* ((is-win (__is_windows_host))
               (exe (try (executable-path) (catch (_ Any) "")))
               (dir (__dirname exe))
               (sib (if (> (string-byte-len dir) 0usize)
                        (string-concat dir (if is-win "\\flisp.exe" "/flisp"))
                        "")))
          (if (and (> (string-byte-len sib) 0usize) (file-exists? sib))
              sib
              (let ((emb __REFL_FLISP_BIN_PLACEHOLDER__))
                (if (and (> (string-byte-len emb) 0usize) (file-exists? emb))
                    emb
                    "flisp"))))))

  (defn __eval_temp_dir () String
    (if (env-has? "TEMP") (env-get "TEMP")
        (if (env-has? "TMP") (env-get "TMP")
            (if (env-has? "TMPDIR") (env-get "TMPDIR") "/tmp"))))

  (defn __safe_delete ((p String)) Unit
    (try (if (file-exists? p) (file-delete! p) ()) (catch (_ Any) ())))

  (defn __sh_quote ((s String)) String
    (let ((n (string-byte-len s)))
      (string-concat "'"
        (string-concat
          (loop ((i 0usize) (start 0usize) (acc ""))
            (if (= i n)
                (string-concat acc (string-slice s start n))
                (if (= (string-byte-at s i) 39u8)
                    (recur (+ i 1usize) (+ i 1usize)
                      (string-concat acc (string-concat (string-slice s start i) "'\\''")))
                    (recur (+ i 1usize) start acc))))
          "'"))))

  (defn __repeat_bs ((k USize)) String
    (loop ((i 0usize) (acc ""))
      (if (= i k) acc (recur (+ i 1usize) (string-concat acc "\\")))))

  (defn __win_quote ((s String)) String
    (let ((n (string-byte-len s)))
      (string-concat "\""
        (string-concat
          (loop ((i 0usize) (start 0usize) (bs 0usize) (acc ""))
            (if (= i n)
                (if (> bs 0usize)
                    (string-concat acc (__repeat_bs (* bs 2usize)))
                    (string-concat acc (string-slice s start n)))
                (let ((b (string-byte-at s i)))
                  (if (= b 92u8)
                      (let ((acc2 (if (= bs 0usize) (string-concat acc (string-slice s start i)) acc)))
                        (recur (+ i 1usize) (+ i 1usize) (+ bs 1usize) acc2))
                      (if (= b 34u8)
                          (let ((acc2 (if (= bs 0usize) (string-concat acc (string-slice s start i)) acc)))
                            (recur (+ i 1usize) (+ i 1usize) 0usize
                              (string-concat acc2 (string-concat (__repeat_bs (+ (* bs 2usize) 1usize)) "\""))))
                          (if (= b 37u8)
                              (let ((acc2 (if (= bs 0usize) (string-concat acc (string-slice s start i)) acc)))
                                (recur (+ i 1usize) (+ i 1usize) 0usize
                                  (string-concat acc2 (string-concat (__repeat_bs bs) "\"^%\""))))
                              (if (> bs 0usize)
                                  (recur (+ i 1usize) i 0usize (string-concat acc (__repeat_bs bs)))
                                  (recur (+ i 1usize) start 0usize acc))))))))
          "\""))))

  (defn __compile_cmd ((bin String) (in-p String) (out-p String)) String
    (if (__is_windows_host)
        (string-concat "\""
          (string-concat (__win_quote bin)
            (string-concat " __compile-eval --target "
              (string-concat __REFL_TARGET_PLACEHOLDER__
                (string-concat __REFL_EXTRA_FLAGS_WIN_PLACEHOLDER__
                  (string-concat " "
                    (string-concat (__win_quote in-p)
                      (string-concat " "
                        (string-concat (__win_quote out-p) "\"")))))))))
        (string-concat (__sh_quote bin)
          (string-concat " __compile-eval --target "
            (string-concat __REFL_TARGET_PLACEHOLDER__
              (string-concat __REFL_EXTRA_FLAGS_POSIX_PLACEHOLDER__
                (string-concat " "
                  (string-concat (__sh_quote in-p)
                    (string-concat " " (__sh_quote out-p))))))))))

  (defn __bind_typed ((name String) (ty String) (slot String)) String
    (string-concat "(" (string-concat name (string-concat " (expect " (string-concat ty (string-concat " " (string-concat slot ")) ")))))))

  (defn __bind_alias ((alias String) (target String)) String
    (string-concat "(" (string-concat alias (string-concat " " (string-concat target ") ")))))

  (defn __probe_native_binding ((name String) (val Any) (idx USize)) String
    (let ((slot (string-concat "(buffer-ref __env_vals " (string-concat (u64->string (as-u64 idx)) "usize)"))))
      (let* ((r (try (begin (expect I64 val) (__bind_typed name "I64" slot)) (catch (_ Any) "")))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect F64 val) (__bind_typed name "F64" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect Bool val) (__bind_typed name "Bool" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect Unit val) (__bind_typed name "Unit" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect String val) (__bind_typed name "String" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect Char val) (__bind_typed name "Char" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect U64 val) (__bind_typed name "U64" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect USize val) (__bind_typed name "USize" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect I32 val) (__bind_typed name "I32" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect U8 val) (__bind_typed name "U8" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect BigInt val) (__bind_typed name "BigInt" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect F32 val) (__bind_typed name "F32" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect I8 val) (__bind_typed name "I8" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect I16 val) (__bind_typed name "I16" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect U16 val) (__bind_typed name "U16" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect U32 val) (__bind_typed name "U32" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect ISize val) (__bind_typed name "ISize" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell I64) val) (__bind_typed name "(Cell I64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell String) val) (__bind_typed name "(Cell String)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell F64) val) (__bind_typed name "(Cell F64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell Bool) val) (__bind_typed name "(Cell Bool)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell U64) val) (__bind_typed name "(Cell U64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell USize) val) (__bind_typed name "(Cell USize)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell I32) val) (__bind_typed name "(Cell I32)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell U32) val) (__bind_typed name "(Cell U32)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell U8) val) (__bind_typed name "(Cell U8)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell Char) val) (__bind_typed name "(Cell Char)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell BigInt) val) (__bind_typed name "(Cell BigInt)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Cell Any) val) (__bind_typed name "(Cell Any)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer I64) val) (__bind_typed name "(Buffer I64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer U8) val) (__bind_typed name "(Buffer U8)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer U64) val) (__bind_typed name "(Buffer U64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer USize) val) (__bind_typed name "(Buffer USize)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer I32) val) (__bind_typed name "(Buffer I32)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer U32) val) (__bind_typed name "(Buffer U32)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer Bool) val) (__bind_typed name "(Buffer Bool)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer F64) val) (__bind_typed name "(Buffer F64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer String) val) (__bind_typed name "(Buffer String)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (Buffer Any) val) (__bind_typed name "(Buffer Any)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (FrozenBuffer U8) val) (__bind_typed name "(FrozenBuffer U8)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (FrozenBuffer I64) val) (__bind_typed name "(FrozenBuffer I64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (FrozenBuffer U64) val) (__bind_typed name "(FrozenBuffer U64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (FrozenBuffer F64) val) (__bind_typed name "(FrozenBuffer F64)" slot)) (catch (_ Any) ""))))
             (r (if (> (string-byte-len r) 0usize) r (try (begin (expect (FrozenBuffer String) val) (__bind_typed name "(FrozenBuffer String)" slot)) (catch (_ Any) "")))))
        (if (> (string-byte-len r) 0usize)
            r
            (string-concat "(" (string-concat name (string-concat " " (string-concat slot ") "))))))))

  (defn __probe_wasm_scalar_expr ((val Any)) String
    (let* ((r (try (string-concat (i64->string (expect I64 val)) "i64") (catch (_ Any) "")))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat "(bitcast-u64-f64 " (string-concat (u64->string (bitcast-f64-u64 (expect F64 val))) "u64)")) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (if (expect Bool val) "true" "false") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (begin (expect Unit val) "()") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (__escape_str (expect String val)) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (__char_to_src (expect Char val)) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (u64->string (expect U64 val)) "u64") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (u64->string (as-u64 (expect USize val))) "usize") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat "(bitcast-u32-f32 " (string-concat (u64->string (as-u64 (bitcast-f32-u32 (expect F32 val)))) "u32)")) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (i64->string (as-i64 (expect I32 val))) "i32") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (i64->string (as-i64 (expect I16 val))) "i16") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (i64->string (as-i64 (expect I8 val))) "i8") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (i64->string (as-i64 (expect ISize val))) "isize") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (u64->string (as-u64 (expect U32 val))) "u32") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (u64->string (as-u64 (expect U16 val))) "u16") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (u64->string (as-u64 (expect U8 val))) "u8") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try (string-concat (bigint->string (expect BigInt val)) "n") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer U8) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0u8))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (u64->string (as-u64 (buffer-ref b i))) "u8) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer I64) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0i64))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (i64->string (buffer-ref b i)) "i64) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer U64) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0u64))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (u64->string (buffer-ref b i)) "u64) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer F64) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0.0))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize (bitcast-u64-f64 " (string-concat (u64->string (bitcast-f64-u64 (buffer-ref b i))) "u64)) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer String) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize \"\"))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (__escape_str (buffer-ref b i)) ") ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((fb (expect (FrozenBuffer U8) val)) (n (frozen-length fb)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0u8))) "))))
                        (if (= i n) (string-concat acc "(freeze-buffer __b))")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (u64->string (as-u64 (frozen-ref fb i))) "u8) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((fb (expect (FrozenBuffer I64) val)) (n (frozen-length fb)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0i64))) "))))
                        (if (= i n) (string-concat acc "(freeze-buffer __b))")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (i64->string (frozen-ref fb i)) "i64) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((fb (expect (FrozenBuffer U64) val)) (n (frozen-length fb)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0u64))) "))))
                        (if (= i n) (string-concat acc "(freeze-buffer __b))")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (u64->string (frozen-ref fb i)) "u64) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((fb (expect (FrozenBuffer F64) val)) (n (frozen-length fb)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0.0))) "))))
                        (if (= i n) (string-concat acc "(freeze-buffer __b))")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize (bitcast-u64-f64 " (string-concat (u64->string (bitcast-f64-u64 (frozen-ref fb i))) "u64)) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((fb (expect (FrozenBuffer String) val)) (n (frozen-length fb)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize \"\"))) "))))
                        (if (= i n) (string-concat acc "(freeze-buffer __b))")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (__escape_str (frozen-ref fb i)) ") ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer I32) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0i32))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (i64->string (as-i64 (buffer-ref b i))) "i32) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer U32) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0u32))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (u64->string (as-u64 (buffer-ref b i))) "u32) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer Bool) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize false))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (if (buffer-ref b i) "true" "false") ") ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer USize) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize 0usize))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (recur (+ i 1usize)
                              (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize " (string-concat (u64->string (as-u64 (buffer-ref b i))) "usize) ")))))))))
                    (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r
                  (try
                    (let* ((b (expect (Buffer Any) val)) (n (buffer-length b)))
                      (loop ((i 0usize) (acc (string-concat "(let ((__b (make-buffer " (string-concat (u64->string (as-u64 n)) "usize (box ())))) "))))
                        (if (= i n) (string-concat acc "__b)")
                            (let ((el (__probe_wasm_scalar_expr (buffer-ref b i))))
                              (recur (+ i 1usize)
                                (string-concat acc (string-concat "(buffer-set! __b " (string-concat (u64->string (as-u64 i)) (string-concat "usize (box " (string-concat (if (> (string-byte-len el) 0usize) el "\"__FLISP_WASM_OPAQUE__\"") ")) "))))))))))
                    (catch (_ Any) "")))))
      r))

  (defn __probe_wasm_cell_kind ((val Any)) I64
    (let* ((k (try (begin (expect (Cell I64) val) 0) (catch (_ Any) -1)))
           (k (if (>= k 0) k (try (begin (expect (Cell String) val) 1) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell Bool) val) 2) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell F64) val) 3) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell U64) val) 4) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell USize) val) 5) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell I32) val) 6) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell U32) val) 7) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell U8) val) 8) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell Char) val) 9) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell BigInt) val) 10) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer U8) val) 11) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer I64) val) 12) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer U64) val) 13) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer F64) val) 14) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer String) val) 15) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Cell Any) val) 16) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer I32) val) 17) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer U32) val) 18) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer Bool) val) 19) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer USize) val) 20) (catch (_ Any) -1))))
           (k (if (>= k 0) k (try (begin (expect (Buffer Any) val) 21) (catch (_ Any) -1)))))
      k))

  (defn __wasm_cell_init_expr ((kind I64) (val Any)) String
    (if (= kind 0) (string-concat "(cell " (string-concat (i64->string (cell-get (expect (Cell I64) val))) "i64)"))
      (if (= kind 1) (string-concat "(cell " (string-concat (__escape_str (cell-get (expect (Cell String) val))) ")"))
        (if (= kind 2) (if (cell-get (expect (Cell Bool) val)) "(cell true)" "(cell false)")
          (if (= kind 3) (string-concat "(cell (bitcast-u64-f64 " (string-concat (u64->string (bitcast-f64-u64 (cell-get (expect (Cell F64) val)))) "u64))"))
            (if (= kind 4) (string-concat "(cell " (string-concat (u64->string (cell-get (expect (Cell U64) val))) "u64)"))
              (if (= kind 5) (string-concat "(cell " (string-concat (u64->string (as-u64 (cell-get (expect (Cell USize) val)))) "usize)"))
                (if (= kind 6) (string-concat "(cell " (string-concat (i64->string (as-i64 (cell-get (expect (Cell I32) val)))) "i32)"))
                  (if (= kind 7) (string-concat "(cell " (string-concat (u64->string (as-u64 (cell-get (expect (Cell U32) val)))) "u32)"))
                    (if (= kind 8) (string-concat "(cell " (string-concat (u64->string (as-u64 (cell-get (expect (Cell U8) val)))) "u8)"))
                      (if (= kind 9) (string-concat "(cell " (string-concat (__char_to_src (cell-get (expect (Cell Char) val))) ")"))
                        (if (= kind 10) (string-concat "(cell " (string-concat (bigint->string (cell-get (expect (Cell BigInt) val))) "n)"))
                          (if (= kind 16)
                              (let ((inner (__probe_wasm_scalar_expr (cell-get (expect (Cell Any) val)))))
                                (string-concat "(cell (box " (string-concat (if (> (string-byte-len inner) 0usize) inner "\"__FLISP_WASM_OPAQUE__\"") "))")))
                              (__probe_wasm_scalar_expr val))))))))))))))

  (defn __build_wasm_cell_dump ((cells __WasmCellList)) String
    (match cells
      (WCNil "\"\"")
      ((WCCons cname kind _ rest)
        (let ((val-expr
                (if (= kind 0) (string-concat "(i64->string (cell-get " (string-concat cname "))"))
                  (if (= kind 1) (string-concat "(cell-get " (string-concat cname ")"))
                    (if (= kind 2) (string-concat "(if (cell-get " (string-concat cname ") \"1\" \"0\")"))
                      (if (= kind 3) (string-concat "(u64->string (bitcast-f64-u64 (cell-get " (string-concat cname ")))"))
                        (if (= kind 4) (string-concat "(u64->string (cell-get " (string-concat cname "))"))
                          (if (= kind 5) (string-concat "(u64->string (as-u64 (cell-get " (string-concat cname ")))"))
                            (if (= kind 6) (string-concat "(i64->string (as-i64 (cell-get " (string-concat cname ")))"))
                              (if (= kind 7) (string-concat "(u64->string (as-u64 (cell-get " (string-concat cname ")))"))
                                (if (= kind 8) (string-concat "(u64->string (as-u64 (cell-get " (string-concat cname ")))"))
                                  (if (= kind 9) (string-concat "(u64->string (as-u64 (char->u32 (cell-get " (string-concat cname "))))"))
                                    (if (= kind 10) (string-concat "(bigint->string (cell-get " (string-concat cname "))"))
                                      (if (= kind 11) (string-concat "(__enc_bu8 " (string-concat cname ")"))
                                        (if (= kind 12) (string-concat "(__enc_bi64 " (string-concat cname ")"))
                                          (if (= kind 13) (string-concat "(__enc_bu64 " (string-concat cname ")"))
                                            (if (= kind 14) (string-concat "(__enc_bf64 " (string-concat cname ")"))
                                              (if (= kind 15) (string-concat "(__enc_bstr " (string-concat cname ")"))
                                                (if (= kind 16) (string-concat "(__enc (cell-get " (string-concat cname "))"))
                                                  (if (= kind 17) (string-concat "(__enc_bi32 " (string-concat cname ")"))
                                                    (if (= kind 18) (string-concat "(__enc_bu32 " (string-concat cname ")"))
                                                      (if (= kind 19) (string-concat "(__enc_bbool " (string-concat cname ")"))
                                                        (if (= kind 20) (string-concat "(__enc_busize " (string-concat cname ")"))
                                                          (string-concat "(__enc_bany " (string-concat cname ")")))))))))))))))))))))))))
          (string-concat "(string-concat (__lp " (string-concat val-expr (string-concat ") " (string-concat (__build_wasm_cell_dump rest) ")"))))))))

  (defn __build_wasm_cell_reload ((cells __WasmCellList)) String
    (match cells
      (WCNil "()")
      ((WCCons cname kind _ rest)
        (let ((apply-expr
                (if (= kind 0) (string-concat "(cell-set! " (string-concat cname " (string->i64 __cp))"))
                  (if (= kind 1) (string-concat "(cell-set! " (string-concat cname " __cp)"))
                    (if (= kind 2) (string-concat "(cell-set! " (string-concat cname " (string=? __cp \"1\"))"))
                      (if (= kind 3) (string-concat "(cell-set! " (string-concat cname " (bitcast-u64-f64 (__parse_u64 __cp)))"))
                        (if (= kind 4) (string-concat "(cell-set! " (string-concat cname " (__parse_u64 __cp))"))
                          (if (= kind 5) (string-concat "(cell-set! " (string-concat cname " (as-usize (__parse_u64 __cp)))"))
                            (if (= kind 6) (string-concat "(cell-set! " (string-concat cname " (as-i32 (string->i64 __cp)))"))
                              (if (= kind 7) (string-concat "(cell-set! " (string-concat cname " (as-u32 (__parse_u64 __cp)))"))
                                (if (= kind 8) (string-concat "(cell-set! " (string-concat cname " (as-u8 (__parse_u64 __cp)))"))
                                  (if (= kind 9) (string-concat "(cell-set! " (string-concat cname " (u32->char (as-u32 (__parse_u64 __cp))))"))
                                    (if (= kind 10) (string-concat "(cell-set! " (string-concat cname " (__parse_bigint __cp))"))
                                      (if (= kind 11) (string-concat "(__apply_bu8 " (string-concat cname " __cp)"))
                                        (if (= kind 12) (string-concat "(__apply_bi64 " (string-concat cname " __cp)"))
                                          (if (= kind 13) (string-concat "(__apply_bu64 " (string-concat cname " __cp)"))
                                            (if (= kind 14) (string-concat "(__apply_bf64 " (string-concat cname " __cp)"))
                                              (if (= kind 15) (string-concat "(__apply_bstr " (string-concat cname " __cp)"))
                                                (if (= kind 16) (string-concat "(cell-set! " (string-concat cname " (__dec __cp))"))
                                                  (if (= kind 17) (string-concat "(__apply_bi32 " (string-concat cname " __cp)"))
                                                    (if (= kind 18) (string-concat "(__apply_bu32 " (string-concat cname " __cp)"))
                                                      (if (= kind 19) (string-concat "(__apply_bbool " (string-concat cname " __cp)"))
                                                        (if (= kind 20) (string-concat "(__apply_busize " (string-concat cname " __cp)"))
                                                          (string-concat "(__apply_bany " (string-concat cname " __cp)")))))))))))))))))))))))))
          (string-concat "(if (< __cpos __cn) (let ((__cp (__next_lp_str __craw __cpos __cn)) (__cpos (__next_lp_end __craw __cpos __cn))) "
            (string-concat apply-expr (string-concat " " (string-concat (__build_wasm_cell_reload rest) ") ())"))))))))

  (defn __next_lp_end ((raw String) (pos USize) (n USize)) USize
    (let ((colon (loop ((i pos))
                   (if (= i n) n
                       (if (= (string-byte-at raw i) 58u8) i (recur (+ i 1usize)))))))
      (if (>= colon n) n
          (let ((blen (as-usize (__parse_u64 (string-slice raw pos colon)))))
            (+ (+ colon 1usize) blen)))))

  (defn __next_lp_str ((raw String) (pos USize) (n USize)) String
    (let ((colon (loop ((i pos))
                   (if (= i n) n
                       (if (= (string-byte-at raw i) 58u8) i (recur (+ i 1usize)))))))
      (if (>= colon n) ""
          (let* ((blen (as-usize (__parse_u64 (string-slice raw pos colon))))
                 (start (+ colon 1usize))
                 (end (+ start blen)))
            (if (> end n) "" (string-slice raw start end))))))

  (defn __apply_wasm_buf_u8 ((b (Buffer U8)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (as-u8 (__parse_u64 item)))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_i64 ((b (Buffer I64)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (string->i64 item))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_u64 ((b (Buffer U64)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (__parse_u64 item))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_f64 ((b (Buffer F64)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (bitcast-u64-f64 (__parse_u64 item)))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_str ((b (Buffer String)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i item)
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_i32 ((b (Buffer I32)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (as-i32 (string->i64 item)))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_u32 ((b (Buffer U32)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (as-u32 (__parse_u64 item)))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_bool ((b (Buffer Bool)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (string=? item "1"))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_usize ((b (Buffer USize)) (payload String)) Unit
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (buffer-set! b i (as-usize (__parse_u64 item)))
              (recur (+ i 1usize) next))))))

  (defn __apply_wasm_buf_any ((b (Buffer Any)) (payload String)) Unit ! (Read Write Alloc Io Raise)
    (let ((n (string-byte-len payload)) (blen (buffer-length b)))
      (loop ((i 0usize) (pos 0usize))
        (if (or (>= i blen) (>= pos n)) ()
            (let ((item (__next_lp_str payload pos n))
                  (next (__next_lp_end payload pos n)))
              (if (not (string=? item "S:__FLISP_WASM_OPAQUE__"))
                  (buffer-set! b i (__decode_wasm_res item))
                  ())
              (recur (+ i 1usize) next))))))

  (defn __count_lp_items ((payload String)) USize
    (let ((n (string-byte-len payload)))
      (loop ((pos 0usize) (cnt 0usize))
        (if (>= pos n) cnt
            (let ((next (__next_lp_end payload pos n)))
              (if (<= next pos) cnt (recur next (+ cnt 1usize))))))))

  (defn __host_lp ((s String)) String
    (string-concat (u64->string (as-u64 (string-byte-len s))) (string-concat ":" s)))

  (defn __host_enc_bu8 ((b (Buffer U8))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (as-u64 (buffer-ref b i))))))))))

  (defn __host_enc_bi64 ((b (Buffer I64))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (i64->string (buffer-ref b i)))))))))

  (defn __host_enc_bu64 ((b (Buffer U64))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (buffer-ref b i)))))))))

  (defn __host_enc_bf64 ((b (Buffer F64))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (bitcast-f64-u64 (buffer-ref b i))))))))))

  (defn __host_enc_bstr ((b (Buffer String))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (buffer-ref b i))))))))

  (defn __host_enc_fu8 ((b (FrozenBuffer U8))) String
    (let ((n (frozen-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (as-u64 (frozen-ref b i))))))))))

  (defn __host_enc_fi64 ((b (FrozenBuffer I64))) String
    (let ((n (frozen-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (i64->string (frozen-ref b i)))))))))

  (defn __host_enc_fu64 ((b (FrozenBuffer U64))) String
    (let ((n (frozen-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (frozen-ref b i)))))))))

  (defn __host_enc_ff64 ((b (FrozenBuffer F64))) String
    (let ((n (frozen-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (bitcast-f64-u64 (frozen-ref b i))))))))))

  (defn __host_enc_fstr ((b (FrozenBuffer String))) String
    (let ((n (frozen-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (frozen-ref b i))))))))

  (defn __host_enc_bi32 ((b (Buffer I32))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (i64->string (as-i64 (buffer-ref b i))))))))))

  (defn __host_enc_bu32 ((b (Buffer U32))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (as-u64 (buffer-ref b i))))))))))

  (defn __host_enc_bbool ((b (Buffer Bool))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (if (buffer-ref b i) "1" "0"))))))))

  (defn __host_enc_busize ((b (Buffer USize))) String
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a (recur (+ i 1usize) (string-concat a (__host_lp (u64->string (as-u64 (buffer-ref b i))))))))))

  (defn __host_enc_bany ((b (Buffer Any))) String ! (Read Write Alloc Io Raise)
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (a ""))
        (if (= i n) a
            (let* ((ev (__enc_host_val (buffer-ref b i)))
                   (norm (if (string=? ev "Q:") "S:__FLISP_WASM_OPAQUE__" ev)))
              (recur (+ i 1usize) (string-concat a (__host_lp norm))))))))

  (defn __enc_host_val ((v Any)) String ! (Read Write Alloc Io Raise)
    (let* ((r (try (string-concat "I:" (i64->string (expect I64 v))) (catch (_ Any) "")))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "F:" (u64->string (bitcast-f64-u64 (expect F64 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "D:" (u64->string (as-u64 (bitcast-f32-u32 (expect F32 v))))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (if (expect Bool v) "B:1" "B:0") (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "S:" (expect String v)) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "C:" (u64->string (as-u64 (char->u32 (expect Char v))))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "W:" (u64->string (expect U64 v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "Z:" (u64->string (as-u64 (expect USize v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "J:" (i64->string (as-i64 (expect I32 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "H:" (i64->string (as-i64 (expect I16 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "A:" (i64->string (as-i64 (expect I8 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "X:" (i64->string (as-i64 (expect ISize v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "V:" (u64->string (as-u64 (expect U32 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "K:" (u64->string (as-u64 (expect U16 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "Y:" (u64->string (as-u64 (expect U8 v)))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "N:" (bigint->string (expect BigInt v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:0" (__host_enc_bu8 (expect (Buffer U8) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:1" (__host_enc_bi64 (expect (Buffer I64) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:2" (__host_enc_bu64 (expect (Buffer U64) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:3" (__host_enc_bf64 (expect (Buffer F64) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:4" (__host_enc_bstr (expect (Buffer String) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:5" (__host_enc_bi32 (expect (Buffer I32) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:6" (__host_enc_bu32 (expect (Buffer U32) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:7" (__host_enc_bbool (expect (Buffer Bool) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:8" (__host_enc_busize (expect (Buffer USize) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "b:9" (__host_enc_bany (expect (Buffer Any) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "f:0" (__host_enc_fu8 (expect (FrozenBuffer U8) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "f:1" (__host_enc_fi64 (expect (FrozenBuffer I64) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "f:2" (__host_enc_fu64 (expect (FrozenBuffer U64) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "f:3" (__host_enc_ff64 (expect (FrozenBuffer F64) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (string-concat "f:4" (__host_enc_fstr (expect (FrozenBuffer String) v))) (catch (_ Any) ""))))
           (r (if (> (string-byte-len r) 0usize) r (try (begin (expect Unit v) "U:") (catch (_ Any) "")))))
      (if (> (string-byte-len r) 0usize) r "Q:")))

  (defn __encode_wasm_cells_host ((cells __WasmCellList)) String ! (Read Write Alloc Io Raise)
    (match cells
      (WCNil "")
      ((WCCons _ kind cell-any rest)
        (let ((val-str
                (if (= kind 0) (i64->string (cell-get (expect (Cell I64) cell-any)))
                  (if (= kind 1) (cell-get (expect (Cell String) cell-any))
                    (if (= kind 2) (if (cell-get (expect (Cell Bool) cell-any)) "1" "0")
                      (if (= kind 3) (u64->string (bitcast-f64-u64 (cell-get (expect (Cell F64) cell-any))))
                        (if (= kind 4) (u64->string (cell-get (expect (Cell U64) cell-any)))
                          (if (= kind 5) (u64->string (as-u64 (cell-get (expect (Cell USize) cell-any))))
                            (if (= kind 6) (i64->string (as-i64 (cell-get (expect (Cell I32) cell-any))))
                              (if (= kind 7) (u64->string (as-u64 (cell-get (expect (Cell U32) cell-any))))
                                (if (= kind 8) (u64->string (as-u64 (cell-get (expect (Cell U8) cell-any))))
                                  (if (= kind 9) (u64->string (as-u64 (char->u32 (cell-get (expect (Cell Char) cell-any)))))
                                    (if (= kind 10) (bigint->string (cell-get (expect (Cell BigInt) cell-any)))
                                      (if (= kind 11) (__host_enc_bu8 (expect (Buffer U8) cell-any))
                                        (if (= kind 12) (__host_enc_bi64 (expect (Buffer I64) cell-any))
                                          (if (= kind 13) (__host_enc_bu64 (expect (Buffer U64) cell-any))
                                            (if (= kind 14) (__host_enc_bf64 (expect (Buffer F64) cell-any))
                                              (if (= kind 15) (__host_enc_bstr (expect (Buffer String) cell-any))
                                                (if (= kind 16)
                                                    (let ((ev (__enc_host_val (cell-get (expect (Cell Any) cell-any)))))
                                                      (if (string=? ev "Q:") "S:__FLISP_WASM_OPAQUE__" ev))
                                                  (if (= kind 17) (__host_enc_bi32 (expect (Buffer I32) cell-any))
                                                    (if (= kind 18) (__host_enc_bu32 (expect (Buffer U32) cell-any))
                                                      (if (= kind 19) (__host_enc_bbool (expect (Buffer Bool) cell-any))
                                                        (if (= kind 20) (__host_enc_busize (expect (Buffer USize) cell-any))
                                                          (__host_enc_bany (expect (Buffer Any) cell-any)))))))))))))))))))))))))
          (string-concat (__host_lp val-str) (__encode_wasm_cells_host rest))))))

  (defn __apply_wasm_cells ((cells __WasmCellList) (raw String) (init-raw String)) Unit ! (Read Write Alloc Io Raise)
    (let ((n (string-byte-len raw))
          (in-n (string-byte-len init-raw)))
      (loop ((cur cells) (pos 0usize) (ipos 0usize))
        (match cur
          (WCNil ())
          ((WCCons _ kind cell-any rest)
            (if (>= pos n) ()
                (let ((payload (__next_lp_str raw pos n))
                      (end (__next_lp_end raw pos n))
                      (init-payload (if (< ipos in-n) (__next_lp_str init-raw ipos in-n) ""))
                      (iend (if (< ipos in-n) (__next_lp_end init-raw ipos in-n) ipos)))
                  (if (or (>= ipos in-n) (not (string=? payload init-payload)))
                      (if (= kind 0) (cell-set! (expect (Cell I64) cell-any) (string->i64 payload))
                        (if (= kind 1) (cell-set! (expect (Cell String) cell-any) payload)
                          (if (= kind 2) (cell-set! (expect (Cell Bool) cell-any) (string=? payload "1"))
                            (if (= kind 3) (cell-set! (expect (Cell F64) cell-any) (bitcast-u64-f64 (__parse_u64 payload)))
                              (if (= kind 4) (cell-set! (expect (Cell U64) cell-any) (__parse_u64 payload))
                                (if (= kind 5) (cell-set! (expect (Cell USize) cell-any) (as-usize (__parse_u64 payload)))
                                  (if (= kind 6) (cell-set! (expect (Cell I32) cell-any) (as-i32 (string->i64 payload)))
                                    (if (= kind 7) (cell-set! (expect (Cell U32) cell-any) (as-u32 (__parse_u64 payload)))
                                      (if (= kind 8) (cell-set! (expect (Cell U8) cell-any) (as-u8 (__parse_u64 payload)))
                                        (if (= kind 9) (cell-set! (expect (Cell Char) cell-any) (u32->char (as-u32 (__parse_u64 payload))))
                                          (if (= kind 10) (cell-set! (expect (Cell BigInt) cell-any) (__parse_bigint payload))
                                            (if (= kind 11) (__apply_wasm_buf_u8 (expect (Buffer U8) cell-any) payload)
                                              (if (= kind 12) (__apply_wasm_buf_i64 (expect (Buffer I64) cell-any) payload)
                                                (if (= kind 13) (__apply_wasm_buf_u64 (expect (Buffer U64) cell-any) payload)
                                                  (if (= kind 14) (__apply_wasm_buf_f64 (expect (Buffer F64) cell-any) payload)
                                                    (if (= kind 15) (__apply_wasm_buf_str (expect (Buffer String) cell-any) payload)
                                                      (if (= kind 16)
                                                          (if (not (string=? payload "S:__FLISP_WASM_OPAQUE__"))
                                                              (cell-set! (expect (Cell Any) cell-any) (__decode_wasm_res payload))
                                                              ())
                                                        (if (= kind 17) (__apply_wasm_buf_i32 (expect (Buffer I32) cell-any) payload)
                                                          (if (= kind 18) (__apply_wasm_buf_u32 (expect (Buffer U32) cell-any) payload)
                                                            (if (= kind 19) (__apply_wasm_buf_bool (expect (Buffer Bool) cell-any) payload)
                                                              (if (= kind 20) (__apply_wasm_buf_usize (expect (Buffer USize) cell-any) payload)
                                                                (__apply_wasm_buf_any (expect (Buffer Any) cell-any) payload))))))))))))))))))))))
                      ())
                  (recur rest end iend))))))))

  (defn __decode_wasm_args ((raw String)) __ReflValList ! (Read Write Alloc Io Raise)
    (let ((n (string-byte-len raw)))
      (let ((rev (loop ((pos 0usize) (acc (the __ReflValList VLNil)))
                   (if (>= pos n) acc
                       (let ((item (__next_lp_str raw pos n))
                             (next (__next_lp_end raw pos n)))
                         (if (<= next pos) acc
                             (recur next (VLCons (__decode_wasm_res item) acc))))))))
        (loop ((cur rev) (out (the __ReflValList VLNil)))
          (match cur
            (VLNil out)
            ((VLCons h t) (recur t (VLCons h out))))))))

  __REFL_WASM_HOST_CB_PLACEHOLDER__

  (defn __is_refl_meta_val ((v Any)) Bool
    (try (begin (expect __ReflVau v) true)
      (catch (_ Any)
        (try (begin (expect __ReflEnv v) true)
          (catch (_ Any)
            (try (begin (expect __ReflSyntax v) true)
              (catch (_ Any)
                (try (begin (expect __ReflDatum v) true)
                  (catch (_ Any)
                    (try (begin (expect __ReflSym v) true)
                      (catch (_ Any) false)))))))))))

  (defn __wrap_user_scope ((user-binds String) (defs-lr String) (defs-al String) (expr-src String)) String
    (let* ((body0 (if (> (string-byte-len defs-al) 0usize)
                      (string-concat "(let (" (string-concat defs-al (string-concat ") " (string-concat expr-src ")"))))
                      expr-src))
           (body1 (if (> (string-byte-len defs-lr) 0usize)
                      (string-concat "(letrec (" (string-concat defs-lr (string-concat ") " (string-concat body0 ")"))))
                      body0))
           (body2 (if (> (string-byte-len user-binds) 0usize)
                      (string-concat "(let (" (string-concat user-binds (string-concat ") " (string-concat body1 ")"))))
                      body1)))
      body2))

  (defn __wrap_pre_scope ((pre-binds String) (body-src String)) String
    (if (> (string-byte-len pre-binds) 0usize)
        (string-concat "(let* (" (string-concat pre-binds (string-concat ") " (string-concat body-src ")"))))
        body-src))

  (defn __eval_via_native_compiler ((stx __ReflSyntax) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (let* ((entries (__ReflEnv-entries env))
           (cap (+ (__env_len entries) 1usize))
           (env-vals (make-buffer cap (box ())))
           (dummy-cb (make-__ReflCallable (fn ((_ __ReflValList)) Any ! (Read Write Alloc Io Raise) (raise "invalid callback")) ""))
           (host-fns (make-buffer cap dummy-cb))
           (nb-res (loop ((cur entries) (seen (the __NameSet NSNil)) (seen-bids (the __BidSet BSNil)) (vi 0usize) (fi 0usize) (pre "") (ub ""))
                     (match cur
                       (RENil (make-__NativeBindResult pre ub))
                       ((RECons name bid val rest)
                         (let ((need-name (and (__is_valid_ident name) (not (__nameset_has seen name))))
                               (need-bid (and (>= bid 0) (not (__bidset_has seen-bids bid)))))
                           (if (and (not need-name) (not need-bid))
                               (recur rest seen seen-bids vi fi pre ub)
                               (let ((seen2 (if need-name (NSCons name seen) seen))
                                     (seen-bids2 (if need-bid (BSCons bid seen-bids) seen-bids))
                                     (primary (if need-name name (__hyg_name bid))))
                                 (let ((cb-w (try
                                               (let* ((c (expect __ReflCallable val))
                                                      (w (__ReflCallable-wrapper c)))
                                                 (if (> (string-byte-len w) 0usize)
                                                     (begin
                                                       (buffer-set! host-fns fi c)
                                                       (__subst_idx w (i64->string (as-i64 fi))))
                                                     ""))
                                               (catch (_ Any) ""))))
                                   (if (> (string-byte-len cb-w) 0usize)
                                       (let* ((tname (string-concat "__tf_" (u64->string (as-u64 fi))))
                                              (pinit (string-concat "(" (string-concat tname (string-concat " " (string-concat cb-w ") ")))))
                                              (u1 (__bind_alias primary tname))
                                              (u2 (if (and need-name need-bid) (string-concat u1 (__bind_alias (__hyg_name bid) tname)) u1)))
                                         (recur rest seen2 seen-bids2 vi (+ fi 1usize) (string-concat pre pinit) (string-concat ub u2)))
                                       (if (__is_refl_meta_val val)
                                           (recur rest seen2 seen-bids2 vi fi pre ub)
                                           (begin
                                             (buffer-set! env-vals vi val)
                                             (let* ((tname (string-concat "__tv_" (u64->string (as-u64 vi))))
                                                    (pinit (__probe_native_binding tname val vi))
                                                    (u1 (__bind_alias primary tname))
                                                    (u2 (if (and need-name need-bid) (string-concat u1 (__bind_alias (__hyg_name bid) tname)) u1)))
                                               (recur rest seen2 seen-bids2 (+ vi 1usize) fi (string-concat pre pinit) (string-concat ub u2))))))))))))))
           (user-expr (__wrap_user_scope (__NativeBindResult-user-binds nb-res) (__defs_to_letrec_src (__ReflEnv-defs env) (__ReflEnv-defs env) (__ReflEnv-types env)) (__defs_to_alias_src (__ReflEnv-defs env)) (__stx_to_src_hygienic stx env NSNil)))
           (body-src (__wrap_pre_scope (__NativeBindResult-pre-binds nb-res) (string-concat "(box " (string-concat user-expr ")"))))
           (mod-src (string-concat "(module __eval_unit\n  (export __eval_entry)\n"
                      (string-concat (__ReflEnv-types env)
                        (string-concat "\n  (defn __eval_entry ((__env_vals (Buffer Any)) (__host_call (Fn (I64 (Buffer Any)) Any ! (Read Write Alloc Io Raise)))) Any\n    "
                          (string-concat body-src "))\n")))))
           (seq (+ (cell-get __EVAL_SEQ) 1i64))
           (_ (cell-set! __EVAL_SEQ seq))
           (tag (string-concat "flisp_eval_" (string-concat (i64->string seq) (string-concat "_" (u64->string (entropy-u64))))))
           (dir (__eval_temp_dir))
           (in-p (string-concat dir (string-concat "/" (string-concat tag ".fl"))))
           (out-p (string-concat dir (string-concat "/" (string-concat tag ".fljx"))))
           (cmd (__compile_cmd (__find_flisp_bin) in-p out-p)))
      (file-write in-p mod-src)
      (let ((fljx (try
                    (begin
                      (process-run cmd)
                      (let ((bytes (file-read-bytes out-p)))
                        (__safe_delete in-p)
                        (__safe_delete out-p)
                        bytes))
                    (catch (e Any)
                      (__safe_delete in-p)
                      (__safe_delete out-p)
                      (raise e)))))
        (let* ((fn-ptr (__rt-jit-compile fljx))
               (host-call (fn ((idx I64) (ab (Buffer Any))) Any ! (Read Write Alloc Io Raise)
                            (let* ((c (buffer-ref host-fns (as-usize idx)))
                                   (n (buffer-length ab))
                                   (vl (loop ((i n) (acc (the __ReflValList VLNil)))
                                         (if (= i 0usize) acc
                                             (recur (- i 1usize) (VLCons (buffer-ref ab (- i 1usize)) acc))))))
                              ((__ReflCallable-call c) vl)))))
          (__rt-jit-call fn-ptr env-vals host-call)))))

  (defn __decode_wasm_res ((raw String)) Any ! (Read Write Alloc Io Raise)
    (let ((n (string-byte-len raw)))
      (if (< n 2usize) (box ())
          (let ((tag (string-byte-at raw 0usize))
                (payload (string-slice raw 2usize n)))
            (if (= tag 73u8) (box (string->i64 payload))
                (if (= tag 70u8) (box (bitcast-u64-f64 (__parse_u64 payload)))
                    (if (= tag 68u8) (box (bitcast-u32-f32 (as-u32 (__parse_u64 payload))))
                        (if (= tag 66u8) (box (string=? payload "1"))
                            (if (= tag 83u8) (box payload)
                                (if (= tag 67u8) (box (u32->char (as-u32 (__parse_u64 payload))))
                                    (if (= tag 87u8) (box (__parse_u64 payload))
                                        (if (= tag 90u8) (box (as-usize (__parse_u64 payload)))
                                            (if (= tag 74u8) (box (as-i32 (string->i64 payload)))
                                                (if (= tag 72u8) (box (as-i16 (string->i64 payload)))
                                                    (if (= tag 65u8) (box (as-i8 (string->i64 payload)))
                                                        (if (= tag 88u8) (box (as-isize (string->i64 payload)))
                                                            (if (= tag 86u8) (box (as-u32 (__parse_u64 payload)))
                                                                (if (= tag 75u8) (box (as-u16 (__parse_u64 payload)))
                                                                    (if (= tag 89u8) (box (as-u8 (__parse_u64 payload)))
                                                                        (if (= tag 78u8) (box (__parse_bigint payload))
                                                                            (if (= tag 98u8)
                                                                                (let ((sub (string-byte-at payload 0usize))
                                                                                      (body (string-slice payload 1usize (string-byte-len payload))))
                                                                                  (let ((cnt (__count_lp_items body)))
                                                                                    (if (= sub 48u8)
                                                                                        (let ((b (make-buffer cnt 0u8))) (__apply_wasm_buf_u8 b body) (box b))
                                                                                        (if (= sub 49u8)
                                                                                            (let ((b (make-buffer cnt 0i64))) (__apply_wasm_buf_i64 b body) (box b))
                                                                                            (if (= sub 50u8)
                                                                                                (let ((b (make-buffer cnt 0u64))) (__apply_wasm_buf_u64 b body) (box b))
                                                                                                (if (= sub 51u8)
                                                                                                    (let ((b (make-buffer cnt 0.0))) (__apply_wasm_buf_f64 b body) (box b))
                                                                                                    (if (= sub 52u8)
                                                                                                        (let ((b (make-buffer cnt ""))) (__apply_wasm_buf_str b body) (box b))
                                                                                                        (if (= sub 53u8)
                                                                                                            (let ((b (make-buffer cnt 0i32))) (__apply_wasm_buf_i32 b body) (box b))
                                                                                                            (if (= sub 54u8)
                                                                                                                (let ((b (make-buffer cnt 0u32))) (__apply_wasm_buf_u32 b body) (box b))
                                                                                                                (if (= sub 55u8)
                                                                                                                    (let ((b (make-buffer cnt false))) (__apply_wasm_buf_bool b body) (box b))
                                                                                                                    (if (= sub 56u8)
                                                                                                                        (let ((b (make-buffer cnt 0usize))) (__apply_wasm_buf_usize b body) (box b))
                                                                                                                        (let ((b (make-buffer cnt (box ())))) (__apply_wasm_buf_any b body) (box b)))))))))))))
                                                                                (if (= tag 102u8)
                                                                                    (let ((sub (string-byte-at payload 0usize))
                                                                                          (body (string-slice payload 1usize (string-byte-len payload))))
                                                                                      (let ((cnt (__count_lp_items body)))
                                                                                        (if (= sub 48u8)
                                                                                            (let ((b (make-buffer cnt 0u8))) (__apply_wasm_buf_u8 b body) (box (freeze-buffer b)))
                                                                                            (if (= sub 49u8)
                                                                                                (let ((b (make-buffer cnt 0i64))) (__apply_wasm_buf_i64 b body) (box (freeze-buffer b)))
                                                                                                (if (= sub 50u8)
                                                                                                    (let ((b (make-buffer cnt 0u64))) (__apply_wasm_buf_u64 b body) (box (freeze-buffer b)))
                                                                                                    (if (= sub 51u8)
                                                                                                        (let ((b (make-buffer cnt 0.0))) (__apply_wasm_buf_f64 b body) (box (freeze-buffer b)))
                                                                                                        (let ((b (make-buffer cnt ""))) (__apply_wasm_buf_str b body) (box (freeze-buffer b)))))))))
                                                                                    (if (= tag 69u8) (raise (__decode_wasm_res payload))
                                                                                        (if (= tag 81u8) (raise "EvalError: unsupported return value type across Wasm eval boundary")
                                                                                            (box ())))))))))))))))))))))))))

  (defn __wasm_cell_same ((kind I64) (a Any) (b Any)) Bool
    (if (= kind 0) (identical? (expect (Cell I64) a) (expect (Cell I64) b))
      (if (= kind 1) (identical? (expect (Cell String) a) (expect (Cell String) b))
        (if (= kind 2) (identical? (expect (Cell Bool) a) (expect (Cell Bool) b))
          (if (= kind 3) (identical? (expect (Cell F64) a) (expect (Cell F64) b))
            (if (= kind 4) (identical? (expect (Cell U64) a) (expect (Cell U64) b))
              (if (= kind 5) (identical? (expect (Cell USize) a) (expect (Cell USize) b))
                (if (= kind 6) (identical? (expect (Cell I32) a) (expect (Cell I32) b))
                  (if (= kind 7) (identical? (expect (Cell U32) a) (expect (Cell U32) b))
                    (if (= kind 8) (identical? (expect (Cell U8) a) (expect (Cell U8) b))
                      (if (= kind 9) (identical? (expect (Cell Char) a) (expect (Cell Char) b))
                        (if (= kind 10) (identical? (expect (Cell BigInt) a) (expect (Cell BigInt) b))
                          (if (= kind 11) (identical? (expect (Buffer U8) a) (expect (Buffer U8) b))
                            (if (= kind 12) (identical? (expect (Buffer I64) a) (expect (Buffer I64) b))
                              (if (= kind 13) (identical? (expect (Buffer U64) a) (expect (Buffer U64) b))
                                (if (= kind 14) (identical? (expect (Buffer F64) a) (expect (Buffer F64) b))
                                  (if (= kind 15) (identical? (expect (Buffer String) a) (expect (Buffer String) b))
                                    (if (= kind 16) (identical? (expect (Cell Any) a) (expect (Cell Any) b))
                                      (if (= kind 17) (identical? (expect (Buffer I32) a) (expect (Buffer I32) b))
                                        (if (= kind 18) (identical? (expect (Buffer U32) a) (expect (Buffer U32) b))
                                          (if (= kind 19) (identical? (expect (Buffer Bool) a) (expect (Buffer Bool) b))
                                            (if (= kind 20) (identical? (expect (Buffer USize) a) (expect (Buffer USize) b))
                                              (if (= kind 21) (identical? (expect (Buffer Any) a) (expect (Buffer Any) b))
                                                false)))))))))))))))))))))))

  (defn __find_wasm_cell_alias ((cells __WasmCellList) (ckind I64) (val Any)) String
    (match cells
      (WCNil "")
      ((WCCons cname ekind existing rest)
        (if (and (= ekind ckind) (__wasm_cell_same ckind existing val))
            cname
            (__find_wasm_cell_alias rest ckind val)))))

  (defn __eval_via_wasm_compiler ((stx __ReflSyntax) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (let* ((entries (__ReflEnv-entries env))
           (cap (+ (__env_len entries) 1usize))
           (dummy-cb (make-__ReflCallable (fn ((_ __ReflValList)) Any ! (Read Write Alloc Io Raise) (raise "invalid callback")) ""))
           (host-fns (make-buffer cap dummy-cb))
           (bind-res (loop ((cur entries) (seen (the __NameSet NSNil)) (seen-bids (the __BidSet BSNil)) (ci 0usize) (vi 0usize) (fi 0usize) (cb "") (vb "") (fb "") (ub "") (cells (the __WasmCellList WCNil)))
                       (match cur
                         (RENil (make-__WasmBindResult cb vb fb ub cells fi))
                         ((RECons name bid val rest)
                           (let ((need-name (and (__is_valid_ident name) (not (__nameset_has seen name))))
                                 (need-bid (and (>= bid 0) (not (__bidset_has seen-bids bid)))))
                             (if (and (not need-name) (not need-bid))
                                 (recur rest seen seen-bids ci vi fi cb vb fb ub cells)
                                 (let ((seen2 (if need-name (NSCons name seen) seen))
                                       (seen-bids2 (if need-bid (BSCons bid seen-bids) seen-bids))
                                       (primary (if need-name name (__hyg_name bid))))
                                   (let ((cb-w (try
                                                 (let* ((c (expect __ReflCallable val))
                                                        (w (__ReflCallable-wrapper c)))
                                                   (if (> (string-byte-len w) 0usize)
                                                       (let ((tagged-idx (bit-or (shl __REFL_PKG_TAG_PLACEHOLDER__ 32u32) (as-i64 fi))))
                                                         (buffer-set! host-fns fi c)
                                                         (__subst_idx w (i64->string tagged-idx)))
                                                       ""))
                                                 (catch (_ Any) ""))))
                                     (if (> (string-byte-len cb-w) 0usize)
                                         (let* ((tname (string-concat "__tf_" (u64->string (as-u64 fi))))
                                                (finit (string-concat "(" (string-concat tname (string-concat " " (string-concat cb-w ") ")))))
                                                (u1 (__bind_alias primary tname))
                                                (u2 (if (and need-name need-bid) (string-concat u1 (__bind_alias (__hyg_name bid) tname)) u1)))
                                           (recur rest seen2 seen-bids2 ci vi (+ fi 1usize) cb vb (string-concat fb finit) (string-concat ub u2) cells))
                                         (let ((ckind (__probe_wasm_cell_kind val)))
                                           (if (>= ckind 0)
                                               (let ((existing-alias (__find_wasm_cell_alias cells ckind val)))
                                                 (if (> (string-byte-len existing-alias) 0usize)
                                                     (let* ((u1 (__bind_alias primary existing-alias))
                                                            (u2 (if (and need-name need-bid) (string-concat u1 (__bind_alias (__hyg_name bid) existing-alias)) u1)))
                                                       (recur rest seen2 seen-bids2 ci vi fi cb vb fb (string-concat ub u2) cells))
                                                     (let* ((cname (string-concat "__wc_" (u64->string (as-u64 ci))))
                                                            (cinit (string-concat "(" (string-concat cname (string-concat " " (string-concat (__wasm_cell_init_expr ckind val) ") ")))))
                                                            (u1 (__bind_alias primary cname))
                                                            (u2 (if (and need-name need-bid) (string-concat u1 (__bind_alias (__hyg_name bid) cname)) u1)))
                                                       (recur rest seen2 seen-bids2 (+ ci 1usize) vi fi (string-concat cb cinit) vb fb (string-concat ub u2) (WCCons cname ckind val cells)))))
                                               (let ((expr (__probe_wasm_scalar_expr val)))
                                                 (if (> (string-byte-len expr) 0usize)
                                                     (let* ((tname (string-concat "__tv_" (u64->string (as-u64 vi))))
                                                            (vinit (string-concat "(" (string-concat tname (string-concat " " (string-concat expr ") ")))))
                                                            (u1 (__bind_alias primary tname))
                                                            (u2 (if (and need-name need-bid) (string-concat u1 (__bind_alias (__hyg_name bid) tname)) u1)))
                                                       (recur rest seen2 seen-bids2 ci (+ vi 1usize) fi cb (string-concat vb vinit) fb (string-concat ub u2) cells))
                                                     (recur rest seen2 seen-bids2 ci vi fi cb vb fb ub cells))))))))))))))
           (cell-binds (__WasmBindResult-cell-binds bind-res))
           (val-binds (__WasmBindResult-val-binds bind-res))
           (fn-binds (__WasmBindResult-fn-binds bind-res))
           (user-binds (__WasmBindResult-user-binds bind-res))
           (cells (__WasmBindResult-cells bind-res))
           (fn-count (__WasmBindResult-fn-count bind-res))
           (has-cells (match cells (WCNil false) ((WCCons _ _ _ _) true)))
           (need-dec (or (> fn-count 0usize) has-cells))
           (host-cb-prelude
             (if need-dec
                 "\n  (defn __parse_u64 ((s String)) U64 (let ((n (string-byte-len s))) (loop ((i 0usize) (acc 0u64)) (if (= i n) acc (let ((b (string-byte-at s i))) (if (and (>= b 48u8) (<= b 57u8)) (recur (+ i 1usize) (+ (* acc 10u64) (as-u64 (- b 48u8)))) acc))))))\n  (defn __parse_bigint ((s String)) BigInt (let ((n (string-byte-len s))) (if (= n 0usize) (i64->bigint 0) (let* ((neg (= (string-byte-at s 0usize) 45u8)) (start (if neg 1usize 0usize)) (ten (i64->bigint 10)) (mag (loop ((i start) (acc (i64->bigint 0))) (if (= i n) acc (let ((b (string-byte-at s i))) (if (and (>= b 48u8) (<= b 57u8)) (recur (+ i 1usize) (big+ (big* acc ten) (i64->bigint (as-i64 (- b 48u8))))) acc)))))) (if neg (big-neg mag) mag)))))\n  (defn __next_lp_end ((raw String) (pos USize) (n USize)) USize (let ((colon (loop ((i pos)) (if (= i n) n (if (= (string-byte-at raw i) 58u8) i (recur (+ i 1usize))))))) (if (>= colon n) n (+ (+ colon 1usize) (as-usize (__parse_u64 (string-slice raw pos colon)))))))\n  (defn __next_lp_str ((raw String) (pos USize) (n USize)) String (let ((colon (loop ((i pos)) (if (= i n) n (if (= (string-byte-at raw i) 58u8) i (recur (+ i 1usize))))))) (if (>= colon n) \"\" (let* ((blen (as-usize (__parse_u64 (string-slice raw pos colon)))) (start (+ colon 1usize)) (end (+ start blen))) (if (> end n) \"\" (string-slice raw start end))))))\n  (defn __count_lp_items ((payload String)) USize (let ((n (string-byte-len payload))) (loop ((pos 0usize) (cnt 0usize)) (if (>= pos n) cnt (let ((next (__next_lp_end payload pos n))) (if (<= next pos) cnt (recur next (+ cnt 1usize))))))))\n  (defn __apply_bu8 ((b (Buffer U8)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (as-u8 (__parse_u64 (__next_lp_str p pos n)))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bi64 ((b (Buffer I64)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (string->i64 (__next_lp_str p pos n))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bu64 ((b (Buffer U64)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (__parse_u64 (__next_lp_str p pos n))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bf64 ((b (Buffer F64)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (bitcast-u64-f64 (__parse_u64 (__next_lp_str p pos n)))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bstr ((b (Buffer String)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (__next_lp_str p pos n)) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bi32 ((b (Buffer I32)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (as-i32 (string->i64 (__next_lp_str p pos n)))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bu32 ((b (Buffer U32)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (as-u32 (__parse_u64 (__next_lp_str p pos n)))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bbool ((b (Buffer Bool)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (string=? (__next_lp_str p pos n) \"1\")) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_busize ((b (Buffer USize)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (as-usize (__parse_u64 (__next_lp_str p pos n)))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __apply_bany ((b (Buffer Any)) (p String)) Unit (let ((n (string-byte-len p)) (bl (buffer-length b))) (loop ((i 0usize) (pos 0usize)) (if (or (>= i bl) (>= pos n)) () (begin (buffer-set! b i (__dec (__next_lp_str p pos n))) (recur (+ i 1usize) (__next_lp_end p pos n)))))))\n  (defn __dec ((raw String)) Any (let ((n (string-byte-len raw))) (if (< n 2usize) (box ()) (let ((tag (string-byte-at raw 0usize)) (payload (string-slice raw 2usize n))) (if (= tag 73u8) (box (string->i64 payload)) (if (= tag 70u8) (box (bitcast-u64-f64 (__parse_u64 payload))) (if (= tag 68u8) (box (bitcast-u32-f32 (as-u32 (__parse_u64 payload)))) (if (= tag 66u8) (box (string=? payload \"1\")) (if (= tag 83u8) (box payload) (if (= tag 67u8) (box (u32->char (as-u32 (__parse_u64 payload)))) (if (= tag 87u8) (box (__parse_u64 payload)) (if (= tag 90u8) (box (as-usize (__parse_u64 payload))) (if (= tag 74u8) (box (as-i32 (string->i64 payload))) (if (= tag 72u8) (box (as-i16 (string->i64 payload))) (if (= tag 65u8) (box (as-i8 (string->i64 payload))) (if (= tag 88u8) (box (as-isize (string->i64 payload))) (if (= tag 86u8) (box (as-u32 (__parse_u64 payload))) (if (= tag 75u8) (box (as-u16 (__parse_u64 payload))) (if (= tag 89u8) (box (as-u8 (__parse_u64 payload))) (if (= tag 78u8) (box (__parse_bigint payload)) (if (= tag 98u8) (let* ((sub (string-byte-at payload 0usize)) (body (string-slice payload 1usize (string-byte-len payload))) (cnt (__count_lp_items body))) (if (= sub 48u8) (let ((b (make-buffer cnt 0u8))) (__apply_bu8 b body) (box b)) (if (= sub 49u8) (let ((b (make-buffer cnt 0i64))) (__apply_bi64 b body) (box b)) (if (= sub 50u8) (let ((b (make-buffer cnt 0u64))) (__apply_bu64 b body) (box b)) (if (= sub 51u8) (let ((b (make-buffer cnt 0.0))) (__apply_bf64 b body) (box b)) (if (= sub 52u8) (let ((b (make-buffer cnt \"\"))) (__apply_bstr b body) (box b)) (if (= sub 53u8) (let ((b (make-buffer cnt 0i32))) (__apply_bi32 b body) (box b)) (if (= sub 54u8) (let ((b (make-buffer cnt 0u32))) (__apply_bu32 b body) (box b)) (if (= sub 55u8) (let ((b (make-buffer cnt false))) (__apply_bbool b body) (box b)) (if (= sub 56u8) (let ((b (make-buffer cnt 0usize))) (__apply_busize b body) (box b)) (let ((b (make-buffer cnt (box ())))) (__apply_bany b body) (box b)))))))))))) (if (= tag 102u8) (let* ((sub (string-byte-at payload 0usize)) (body (string-slice payload 1usize (string-byte-len payload))) (cnt (__count_lp_items body))) (if (= sub 48u8) (let ((b (make-buffer cnt 0u8))) (__apply_bu8 b body) (box (freeze-buffer b))) (if (= sub 49u8) (let ((b (make-buffer cnt 0i64))) (__apply_bi64 b body) (box (freeze-buffer b))) (if (= sub 50u8) (let ((b (make-buffer cnt 0u64))) (__apply_bu64 b body) (box (freeze-buffer b))) (if (= sub 51u8) (let ((b (make-buffer cnt 0.0))) (__apply_bf64 b body) (box (freeze-buffer b))) (let ((b (make-buffer cnt \"\"))) (__apply_bstr b body) (box (freeze-buffer b)))))))) (if (= tag 69u8) (raise (__dec payload)) (if (= tag 81u8) (raise \"EvalError: unsupported return value type across Wasm eval boundary\") (box ())))))))))))))))))))))))))"
                 ""))
           (seq (+ (cell-get __EVAL_SEQ) 1i64))
           (_ (cell-set! __EVAL_SEQ seq))
           (tag (string-concat "flisp_eval_" (string-concat (i64->string seq) (string-concat "_" (u64->string (entropy-u64))))))
           (dir (__eval_temp_dir))
           (in-p (string-concat dir (string-concat "/" (string-concat tag ".fl"))))
           (out-p (string-concat dir (string-concat "/" (string-concat tag ".wasm"))))
           (res-p (string-concat dir (string-concat "/" (string-concat tag ".res"))))
           (cells-p (string-concat dir (string-concat "/" (string-concat tag ".cells"))))
           (cell-write-src (if has-cells
                               (string-concat "(file-write " (string-concat (__escape_str cells-p) (string-concat " " (string-concat (__build_wasm_cell_dump cells) ")"))))
                               "()"))
           (cell-reload-src (if has-cells
                                (string-concat "(let* ((__craw (try (file-read " (string-concat (__escape_str cells-p) (string-concat ") (catch (_ Any) \"\"))) (__cn (string-byte-len __craw)) (__cpos 0usize)) " (string-concat (__build_wasm_cell_reload cells) ")"))))
                                "()"))
           (host-call-bind (if (> fn-count 0usize)
                               (string-concat "(__host_call (fn ((__idx I64) (__ab (Buffer Any))) Any (let* ((__n (buffer-length __ab)) (__args-enc (loop ((__i 0usize) (__a \"\")) (if (= __i __n) __a (recur (+ __i 1usize) (string-concat __a (__lp (__enc (buffer-ref __ab __i))))))))) "
                                 (string-concat cell-write-src
                                   (string-concat " (let ((__hres (__rt-wasm-host-call __idx __args-enc))) "
                                     (string-concat cell-reload-src " (__dec __hres))))) "))))
                               ""))
           (pre-binds (string-concat cell-binds (string-concat host-call-bind (string-concat fn-binds val-binds))))
           (user-expr (__wrap_user_scope user-binds (__defs_to_letrec_src (__ReflEnv-defs env) (__ReflEnv-defs env) (__ReflEnv-types env)) (__defs_to_alias_src (__ReflEnv-defs env)) (__stx_to_src_hygienic stx env NSNil)))
           (exec-src (string-concat "(try (let ((__r (box "
                       (string-concat user-expr
                         (string-concat "))) "
                           (string-concat cell-write-src
                             (string-concat " (file-write "
                               (string-concat (__escape_str res-p)
                                 (string-concat " (__enc __r)) 0) (catch (__e Any) "
                                   (string-concat cell-write-src
                                     (string-concat " (let ((__em (__enc __e))) (file-write "
                                       (string-concat (__escape_str res-p) " (if (string=? __em \"Q:\") \"E:S:RuntimeError\" (string-concat \"E:\" __em))) 1)))")))))))))))
           (body-src (__wrap_pre_scope pre-binds exec-src))
           (mod-src (string-concat "(module __eval_unit\n  (export main)\n"
                      (string-concat (__ReflEnv-types env)
                        (string-concat "\n  (defn __lp ((s String)) String (string-concat (u64->string (as-u64 (string-byte-len s))) (string-concat \":\" s)))\n  (defn __enc_bu8 ((b (Buffer U8))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (as-u64 (buffer-ref b i))))))))))\n  (defn __enc_bi64 ((b (Buffer I64))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (i64->string (buffer-ref b i)))))))))\n  (defn __enc_bu64 ((b (Buffer U64))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (buffer-ref b i)))))))))\n  (defn __enc_bf64 ((b (Buffer F64))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (bitcast-f64-u64 (buffer-ref b i))))))))))\n  (defn __enc_bstr ((b (Buffer String))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (buffer-ref b i))))))))\n  (defn __enc_bi32 ((b (Buffer I32))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (i64->string (as-i64 (buffer-ref b i))))))))))\n  (defn __enc_bu32 ((b (Buffer U32))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (as-u64 (buffer-ref b i))))))))))\n  (defn __enc_bbool ((b (Buffer Bool))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (if (buffer-ref b i) \"1\" \"0\"))))))))\n  (defn __enc_busize ((b (Buffer USize))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (as-u64 (buffer-ref b i))))))))))\n  (defn __enc_bany ((b (Buffer Any))) String (let ((n (buffer-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (__enc (buffer-ref b i)))))))))\n  (defn __enc_fu8 ((b (FrozenBuffer U8))) String (let ((n (frozen-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (as-u64 (frozen-ref b i))))))))))\n  (defn __enc_fi64 ((b (FrozenBuffer I64))) String (let ((n (frozen-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (i64->string (frozen-ref b i)))))))))\n  (defn __enc_fu64 ((b (FrozenBuffer U64))) String (let ((n (frozen-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (frozen-ref b i)))))))))\n  (defn __enc_ff64 ((b (FrozenBuffer F64))) String (let ((n (frozen-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (u64->string (bitcast-f64-u64 (frozen-ref b i))))))))))\n  (defn __enc_fstr ((b (FrozenBuffer String))) String (let ((n (frozen-length b))) (loop ((i 0usize) (a \"\")) (if (= i n) a (recur (+ i 1usize) (string-concat a (__lp (frozen-ref b i))))))))\n  (defn __enc ((v Any)) String\n    (let* ((r (try (string-concat \"I:\" (i64->string (expect I64 v))) (catch (_ Any) \"\")))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"F:\" (u64->string (bitcast-f64-u64 (expect F64 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"D:\" (u64->string (as-u64 (bitcast-f32-u32 (expect F32 v))))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (if (expect Bool v) \"B:1\" \"B:0\") (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"S:\" (expect String v)) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"C:\" (u64->string (as-u64 (char->u32 (expect Char v))))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"W:\" (u64->string (expect U64 v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"Z:\" (u64->string (as-u64 (expect USize v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"J:\" (i64->string (as-i64 (expect I32 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"H:\" (i64->string (as-i64 (expect I16 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"A:\" (i64->string (as-i64 (expect I8 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"X:\" (i64->string (as-i64 (expect ISize v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"V:\" (u64->string (as-u64 (expect U32 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"K:\" (u64->string (as-u64 (expect U16 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"Y:\" (u64->string (as-u64 (expect U8 v)))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"N:\" (bigint->string (expect BigInt v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:0\" (__enc_bu8 (expect (Buffer U8) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:1\" (__enc_bi64 (expect (Buffer I64) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:2\" (__enc_bu64 (expect (Buffer U64) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:3\" (__enc_bf64 (expect (Buffer F64) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:4\" (__enc_bstr (expect (Buffer String) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:5\" (__enc_bi32 (expect (Buffer I32) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:6\" (__enc_bu32 (expect (Buffer U32) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:7\" (__enc_bbool (expect (Buffer Bool) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:8\" (__enc_busize (expect (Buffer USize) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"b:9\" (__enc_bany (expect (Buffer Any) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"f:0\" (__enc_fu8 (expect (FrozenBuffer U8) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"f:1\" (__enc_fi64 (expect (FrozenBuffer I64) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"f:2\" (__enc_fu64 (expect (FrozenBuffer U64) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"f:3\" (__enc_ff64 (expect (FrozenBuffer F64) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (string-concat \"f:4\" (__enc_fstr (expect (FrozenBuffer String) v))) (catch (_ Any) \"\"))))\n           (r (if (> (string-byte-len r) 0usize) r (try (begin (expect Unit v) \"U:\") (catch (_ Any) \"\")))))\n      (if (> (string-byte-len r) 0usize) r \"Q:\")))"
                          (string-concat host-cb-prelude
                            (string-concat "\n  (defn main () I64\n    "
                              (string-concat body-src "))\n")))))))
           (cmd (__compile_cmd (__find_flisp_bin) in-p out-p)))
      (file-write in-p mod-src)
      (let* ((wasm-bytes (try
                          (begin
                            (process-run cmd)
                            (let ((bytes (file-read-bytes out-p)))
                              (__safe_delete in-p)
                              (__safe_delete out-p)
                              bytes))
                          (catch (e Any)
                            (__safe_delete in-p)
                            (__safe_delete out-p)
                            (raise e))))
            (init-cells-raw (if has-cells (__encode_wasm_cells_host cells) ""))
            (last-cells-raw (cell init-cells-raw))
            (prev-fns (cell-get __WASM_HOST_FNS))
            (prev-cells (cell-get __WASM_ACTIVE_CELLS)))
        (cell-set! __WASM_HOST_FNS (HFSome host-fns))
        (cell-set! __WASM_ACTIVE_CELLS (if has-cells (WCESome cells cells-p last-cells-raw) WCENone))
        (try
          (let* ((_ (__rt-jit-compile wasm-bytes))
                 (_ (cell-set! __WASM_HOST_FNS prev-fns))
                 (_ (cell-set! __WASM_ACTIVE_CELLS prev-cells))
                 (_ (if has-cells
                        (let ((craw (try (file-read cells-p) (catch (_ Any) ""))))
                          (__safe_delete cells-p)
                          (__apply_wasm_cells cells craw (cell-get last-cells-raw)))
                        ()))
                 (raw (try (file-read res-p) (catch (_ Any) "U:"))))
            (__safe_delete res-p)
            (__decode_wasm_res raw))
          (catch (e Any)
            (cell-set! __WASM_HOST_FNS prev-fns)
            (cell-set! __WASM_ACTIVE_CELLS prev-cells)
            (__safe_delete cells-p)
            (__safe_delete res-p)
            (raise e))))))

  (defn __build_fn_wrapper_tmpl ((vs __ReflSyntax) (has-ty Bool) (ts __ReflSyntax) (env-xs __ReflEnvList) (env-types String)) String
    (let* ((ann-ptys (if (and has-ty (__ReflSyntax-is-list ts))
                         (match (__ReflSyntax-items ts)
                           ((SLCons h (SLCons pform _))
                             (match (__ReflSyntax-datum h)
                               ((RDSym hn)
                                 (if (and (or (string=? hn "Fn") (string=? hn "->")) (__ReflSyntax-is-list pform))
                                     (__ReflSyntax-items pform)
                                     SLNil))
                               (_ SLNil)))
                           (_ SLNil))
                         SLNil))
           (ann-ret (if (and has-ty (__ReflSyntax-is-list ts))
                        (match (__ReflSyntax-items ts)
                          ((SLCons h (SLCons _ (SLCons rform _)))
                            (match (__ReflSyntax-datum h)
                              ((RDSym hn)
                                (if (or (string=? hn "Fn") (string=? hn "->"))
                                    (__stx_to_src rform)
                                    ""))
                              (_ "")))
                          (_ ""))
                        "")))
      (match (__ReflSyntax-items vs)
        ((SLCons _ (SLCons pform rest))
          (if (not (__ReflSyntax-is-list pform))
              ""
              (let* ((plist (__ReflSyntax-items pform))
                     (sh2 (__collect_param_names plist env-xs NSNil))
                     (ret-s (match rest
                              ((SLCons r0 (SLCons _ _))
                                (if (__looks_like_type_stx r0 sh2 env-types) (__stx_to_src r0) ann-ret))
                              (_ ann-ret))))
                (if (= (string-byte-len ret-s) 0usize)
                    ""
                    (loop ((ps plist) (aps ann-ptys) (i 0usize) (pstr "") (sets "") (ok true))
                      (if (not ok)
                          ""
                          (match ps
                            (SLNil
                              (let* ((call-body (if (= i 0usize)
                                                    "(__host_call __IDX__ (make-buffer 0usize (box ())))"
                                                    (string-concat "(let ((__ab (make-buffer "
                                                      (string-concat (u64->string (as-u64 i))
                                                        (string-concat "usize (box ()))))"
                                                          (string-concat sets " (__host_call __IDX__ __ab))"))))))
                                     (ret-expr (if (string=? ret-s "Any")
                                                   call-body
                                                   (if (string=? ret-s "Unit")
                                                       (string-concat "(begin " (string-concat call-body " ())"))
                                                       (string-concat "(expect " (string-concat ret-s (string-concat " " (string-concat call-body ")"))))))))
                                (string-concat "(fn (" (string-concat pstr (string-concat ") " (string-concat ret-s (string-concat " " (string-concat ret-expr ")"))))))))
                            ((SLCons item prest)
                              (let* ((ap-head (match aps ((SLCons ah _) (__stx_to_src ah)) (SLNil "")))
                                     (ap-tail (match aps ((SLCons _ at) at) (SLNil SLNil)))
                                     (pty-s (if (__ReflSyntax-is-list item)
                                                (match (__ReflSyntax-items item)
                                                  ((SLCons p (SLCons pty SLNil))
                                                    (if (__ReflSyntax-is-list p)
                                                        (__stx_to_src pty)
                                                        (match (__ReflSyntax-datum p)
                                                          ((RDSym pn)
                                                            (if (__starts_upper pn) ap-head (__stx_to_src pty)))
                                                          (_ ap-head))))
                                                  (_ ap-head))
                                                (match (__ReflSyntax-datum item)
                                                  ((RDSym pn) (if (__is_param_marker pn) "" ap-head))
                                                  (_ "")))))
                                (if (= (string-byte-len pty-s) 0usize)
                                    (recur SLNil SLNil i pstr sets false)
                                    (let* ((aname (string-concat "__a" (u64->string (as-u64 i))))
                                           (pitem (string-concat "(" (string-concat aname (string-concat " " (string-concat pty-s ")")))))
                                           (pstr2 (if (= i 0usize) pitem (string-concat pstr (string-concat " " pitem))))
                                           (sitem (string-concat " (buffer-set! __ab " (string-concat (u64->string (as-u64 i)) (string-concat "usize (box " (string-concat aname "))"))))))
                                      (recur prest ap-tail (+ i 1usize) pstr2 (string-concat sets sitem) true))))))))))))
        (_ ""))))

  (defn __call_def_fn ((iname String) (vl __ReflValList) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (let* ((tmp-env (make-__ReflEnv (__ReflEnv-entries env) (__ReflEnv-defs env) (__ReflEnv-types env)))
           (arg-slist (let ((rev (loop ((cur vl) (i 0i64) (acc (the __ReflSList SLNil)))
                                   (match cur
                                     (VLNil acc)
                                     ((VLCons v rest)
                                       (let ((aname (string-concat "__def_arg_" (i64->string i))))
                                         (__refl_env_push tmp-env aname (__fresh_dyn_bid) v)
                                         (recur rest (+ i 1i64) (SLCons (make-__ReflSyntax (RDSym aname) 0u64 -1 false SLNil) acc))))))))
                        (loop ((cur rev) (out (the __ReflSList SLNil)))
                          (match cur
                            (SLNil out)
                            ((SLCons h t) (recur t (SLCons h out)))))))
           (call-items (SLCons (make-__ReflSyntax (RDSym iname) 0u64 -1 false SLNil) arg-slist))
           (call-stx (make-__ReflSyntax RDNil 0u64 -1 true call-items)))
      (if __REFL_IS_WASM_PLACEHOLDER__
          (__eval_via_wasm_compiler call-stx tmp-env)
          (__eval_via_native_compiler call-stx tmp-env))))

  (defn __lookup_def_fn ((name String) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (let ((iname (__defs_find_internal (__ReflEnv-defs env) name))
          (wtmpl (__defs_find_wrapper (__ReflEnv-defs env) name))
          (snap (make-__ReflEnv (__ReflEnv-entries env) (__ReflEnv-defs env) (__ReflEnv-types env))))
      (box (make-__ReflCallable (fn ((vl __ReflValList)) Any ! (Read Write Alloc Io Raise) (__call_def_fn iname vl snap)) wtmpl))))

  (defn __eval_args_to_vlist ((xs __ReflSList) (env __ReflEnv)) __ReflValList ! (Read Write Alloc Io Raise)
    (match xs
      (SLNil VLNil)
      ((SLCons h t) (VLCons (__refl_eval_syntax h env) (__eval_args_to_vlist t env)))))

  (defn __eval_seq ((xs __ReflSList) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (match xs
      (SLNil (box ()))
      ((SLCons h SLNil) (__refl_eval_syntax h env))
      ((SLCons h t)
        (__refl_eval_syntax h env)
        (__eval_seq t env))))

  (defn __is_fn_form ((stx __ReflSyntax)) Bool
    (if (__ReflSyntax-is-list stx)
        (match (__ReflSyntax-items stx)
          ((SLCons h _)
            (match (__ReflSyntax-datum h)
              ((RDSym n) (or (string=? n "fn") (string=? n "lambda")))
              (_ false)))
          (SLNil false))
        false))

  (defn __refl_eval_syntax ((stx __ReflSyntax) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (if (__ReflSyntax-is-list stx)
        (match (__ReflSyntax-items stx)
          (SLNil (box ()))
          ((SLCons head args)
            (match (__ReflSyntax-datum head)
              ((RDSym hname)
                (let* ((hrid (__ReflSyntax-resolved head))
                       (entries (__ReflEnv-entries env))
                       (in-entries (if (>= hrid 0)
                                       (__env_has_id entries hrid)
                                       (__env_has_name entries hname)))
                       (in-defs (and (< hrid 0) (__defs_has_name (__ReflEnv-defs env) hname))))
                  (if in-entries
                      (let ((hv (__lookup_ident head hname env)))
                        (let ((is-vau (try (begin (expect __ReflVau hv) true) (catch (_ Any) false))))
                          (if is-vau
                              ((__ReflVau-invoke (expect __ReflVau hv)) args env)
                              (let ((is-cb (try (begin (expect __ReflCallable hv) true) (catch (_ Any) false))))
                                (if is-cb
                                    (let* ((cb (expect __ReflCallable hv))
                                           (w (__ReflCallable-wrapper cb))
                                           (is-complex (and (> (string-byte-len w) 1usize) (= (string-byte-at w 1usize) 108u8))))
                                      (if is-complex
                                          (if __REFL_IS_WASM_PLACEHOLDER__
                                              (__eval_via_wasm_compiler stx env)
                                              (__eval_via_native_compiler stx env))
                                          ((__ReflCallable-call cb) (__eval_args_to_vlist args env))))
                                    (if __REFL_IS_WASM_PLACEHOLDER__
                                        (__eval_via_wasm_compiler stx env)
                                        (__eval_via_native_compiler stx env)))))))
                      (if in-defs
                          (if __REFL_IS_WASM_PLACEHOLDER__
                              (__eval_via_wasm_compiler stx env)
                              (__eval_via_native_compiler stx env))
                      (if (>= hrid 0)
                          (raise (string-concat "BindingNotExposed: lexical binding `"
                            (string-concat hname "` is not exposed in environment")))
                          (if (string=? hname "quote")
                              (box (__ReflSyntax-datum (__refl_slist_head args)))
                              (if (string=? hname "syntax")
                                  (box (__refl_slist_head args))
                                  (if (string=? hname "begin")
                                      (__eval_seq args env)
                                      (if (or (string=? hname "record") (or (string=? hname "data") (or (string=? hname "deftype") (or (string=? hname "import") (string=? hname "import-syntax")))))
                                          (begin
                                            (set-__ReflEnv-types! env
                                              (string-concat (__ReflEnv-types env) (string-concat "\n  " (__stx_to_src stx))))
                                            (box ()))
                                          (if (string=? hname "defn")
                                              (let* ((ns (__refl_slist_head args))
                                                     (fn-tail (__refl_slist_tail args))
                                                     (fn-sym (make-__ReflSyntax (RDSym "fn") 0u64 -1 false SLNil))
                                                     (vs (make-__ReflSyntax RDNil 0u64 -1 true (SLCons fn-sym fn-tail))))
                                                (match (__ReflSyntax-datum ns)
                                                  ((RDSym dname)
                                                    (let* ((iname (string-concat "__df_" (i64->string (__fresh_dyn_bid))))
                                                           (shadowed-entries (__env_shadow_name entries dname))
                                                           (empty-ts (make-__ReflSyntax RDNil 0u64 -1 false SLNil))
                                                           (wtmpl (__build_fn_wrapper_tmpl vs false empty-ts shadowed-entries (__ReflEnv-types env))))
                                                      (set-__ReflEnv-entries! env shadowed-entries)
                                                      (set-__ReflEnv-defs! env (__defs_set (__ReflEnv-defs env) dname iname vs false empty-ts shadowed-entries wtmpl))
                                                      (box ())))
                                                  (_ (raise "EvalError: defn expects identifier"))))
                                              (if (or (string=? hname "def") (string=? hname "define"))
                                                  (let* ((ns (__refl_slist_head args))
                                                         (tail1 (__refl_slist_tail args))
                                                         (tail2 (__refl_slist_tail tail1))
                                                         (has-ty (match tail2 (SLNil false) ((SLCons _ _) true)))
                                                         (vs (if has-ty (__refl_slist_head tail2) (__refl_slist_head tail1))))
                                                    (match (__ReflSyntax-datum ns)
                                                      ((RDSym dname)
                                                        (if (__is_fn_form vs)
                                                            (let* ((iname (string-concat "__df_" (i64->string (__fresh_dyn_bid))))
                                                                   (shadowed-entries (__env_shadow_name entries dname))
                                                                   (ts-stx (if has-ty (__refl_slist_head tail1) (make-__ReflSyntax RDNil 0u64 -1 false SLNil)))
                                                                   (wtmpl (__build_fn_wrapper_tmpl vs has-ty ts-stx shadowed-entries (__ReflEnv-types env))))
                                                              (set-__ReflEnv-entries! env shadowed-entries)
                                                              (set-__ReflEnv-defs! env (__defs_set (__ReflEnv-defs env) dname iname vs has-ty ts-stx shadowed-entries wtmpl))
                                                              (box ()))
                                                            (let ((eval-expr
                                                                    (if has-ty
                                                                        (let ((ts (__refl_slist_head tail1))
                                                                              (the-sym (make-__ReflSyntax (RDSym "the") 0u64 -1 false SLNil)))
                                                                          (make-__ReflSyntax
                                                                            (RDPair (RDSym "the") (RDPair (__ReflSyntax-datum ts) (RDPair (__ReflSyntax-datum vs) RDNil)))
                                                                            0u64 -1 true
                                                                            (SLCons the-sym (SLCons ts (SLCons vs SLNil)))))
                                                                        vs)))
                                                              (__refl_env_push env dname (__fresh_dyn_bid) (__refl_eval_syntax eval-expr env))
                                                              (box ()))))
                                                      (_ (raise "EvalError: def expects identifier"))))
                                                  (if __REFL_IS_WASM_PLACEHOLDER__
                                                      (__eval_via_wasm_compiler stx env)
                                                      (__eval_via_native_compiler stx env)))))))))))))
              (_
                (if __REFL_IS_WASM_PLACEHOLDER__
                    (__eval_via_wasm_compiler stx env)
                    (__eval_via_native_compiler stx env))))))
        (match (__ReflSyntax-datum stx)
          (RDNil (box ()))
          ((RDBool b) (box b))
          ((RDChar c) (box c))
          ((RDInt n) (box n))
          ((RDFloat f) (box f))
          ((RDStr s) (box s))
          ((RDSym name)
            (if (and (< (__ReflSyntax-resolved stx) 0) (> (string-byte-len (__ReflEnv-types env)) 0usize))
                (try (__lookup_ident stx name env)
                     (catch (_ Any)
                       (if __REFL_IS_WASM_PLACEHOLDER__
                           (__eval_via_wasm_compiler stx env)
                           (__eval_via_native_compiler stx env))))
                (__lookup_ident stx name env)))
          ((RDPair _ _) (raise "EvalError: cannot evaluate improper pair"))
          ((RDNumLit _)
            (if __REFL_IS_WASM_PLACEHOLDER__
                (__eval_via_wasm_compiler stx env)
                (__eval_via_native_compiler stx env))))))

  (defn __refl_eval_datum ((d __ReflDatum) (env __ReflEnv)) Any ! (Read Write Alloc Io Raise)
    (__refl_eval_syntax (__refl_datum_to_syntax_sc d 0u64) env))
)
"##;

fn flisp_type_surface_exact(ty: &Type) -> Option<String> {
    match ty {
        Type::Unit => Some("Unit".into()),
        Type::Bool => Some("Bool".into()),
        Type::Char => Some("Char".into()),
        Type::String => Some("String".into()),
        Type::BigInt => Some("BigInt".into()),
        Type::Any => Some("Any".into()),
        Type::Int(w) => Some(match w {
            IntWidth::I8 => "I8",
            IntWidth::I16 => "I16",
            IntWidth::I32 => "I32",
            IntWidth::I64 => "I64",
            IntWidth::ISize => "ISize",
            IntWidth::U8 => "U8",
            IntWidth::U16 => "U16",
            IntWidth::U32 => "U32",
            IntWidth::U64 => "U64",
            IntWidth::USize => "USize",
        }.into()),
        Type::Float(FloatWidth::F32) => Some("F32".into()),
        Type::Float(FloatWidth::F64) => Some("F64".into()),
        Type::Cell(inner) => Some(format!("(Cell {})", flisp_type_surface_exact(inner)?)),
        Type::Buffer(inner) => Some(format!("(Buffer {})", flisp_type_surface_exact(inner)?)),
        Type::FrozenBuffer(inner) => Some(format!("(FrozenBuffer {})", flisp_type_surface_exact(inner)?)),
        _ => None,
    }
}

fn flisp_type_surface(ty: &Type) -> String {
    flisp_type_surface_exact(ty).unwrap_or_else(|| "Any".into())
}

fn flisp_type_default_surface(ty: &Type) -> String {
    match ty {
        Type::Unit => "()".into(),
        Type::Bool => "false".into(),
        Type::Char => "#\\a".into(),
        Type::String => "\"\"".into(),
        Type::BigInt => "0".into(),
        Type::Any => "(box ())".into(),
        Type::Int(w) => match w {
            IntWidth::I8 => "0i8",
            IntWidth::I16 => "0i16",
            IntWidth::I32 => "0i32",
            IntWidth::I64 => "0i64",
            IntWidth::ISize => "0isize",
            IntWidth::U8 => "0u8",
            IntWidth::U16 => "0u16",
            IntWidth::U32 => "0u32",
            IntWidth::U64 => "0u64",
            IntWidth::USize => "0usize",
        }
        .into(),
        Type::Float(FloatWidth::F32) => "0.0f32".into(),
        Type::Float(FloatWidth::F64) => "0.0".into(),
        Type::Cell(inner) if flisp_type_surface_exact(inner).is_some() => {
            format!("(cell {})", flisp_type_default_surface(inner))
        }
        Type::Buffer(inner) if flisp_type_surface_exact(inner).is_some() => {
            format!("(make-buffer 0usize {})", flisp_type_default_surface(inner))
        }
        Type::FrozenBuffer(inner) if flisp_type_surface_exact(inner).is_some() => {
            format!(
                "(freeze-buffer (make-buffer 0usize {}))",
                flisp_type_default_surface(inner)
            )
        }
        _ => "(box ())".into(),
    }
}

fn generate_host_fn_wrapper(
    params: &[Type],
    arity: &FnArity,
    rest: Option<&Type>,
    ret: &Type,
    syms: &SymbolInterner,
) -> String {
    let ret_s = flisp_type_surface(ret);
    let positional = params.len().saturating_sub(arity.keys.len());
    let required = positional.saturating_sub(arity.optional);
    let is_complex = arity.optional > 0 || !arity.keys.is_empty() || rest.is_some();

    if !is_complex {
        let mut param_strs = Vec::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            let ts = flisp_type_surface(p);
            param_strs.push(format!("(__a{i} {ts})"));
        }
        let n = params.len();
        let call_body = if n == 0 {
            "(__host_call __IDX__ (make-buffer 0usize (box ())))".to_owned()
        } else {
            let mut sets = String::new();
            for i in 0..n {
                sets.push_str(&format!(" (buffer-set! __ab {i}usize (box __a{i}))"));
            }
            format!("(let ((__ab (make-buffer {n}usize (box ())))){sets} (__host_call __IDX__ __ab))")
        };
        let ret_expr = if ret_s == "Any" {
            call_body
        } else if ret_s == "Unit" {
            format!("(begin {call_body} ())")
        } else {
            format!("(expect {ret_s} {call_body})")
        };
        return format!("(fn ({}) {ret_s} {ret_expr})", param_strs.join(" "));
    }

    let n_flags = arity.optional + arity.keys.len();
    let mut param_strs = Vec::new();
    let mut ab_items: Vec<String> = Vec::new();
    let mut flag_idx = 0usize;

    for (i, p) in params[..required].iter().enumerate() {
        let ts = flisp_type_surface(p);
        param_strs.push(format!("(__a{i} {ts})"));
        ab_items.push(format!("(box __a{i})"));
    }
    if arity.optional > 0 {
        param_strs.push("&optional".into());
        for (offset, p) in params[required..positional].iter().enumerate() {
            let i = required + offset;
            let ts = flisp_type_surface(p);
            let def = flisp_type_default_surface(p);
            let fidx = flag_idx;
            flag_idx += 1;
            param_strs.push(format!(
                "(__a{i} {ts} (begin (buffer-set! __present {fidx}usize false) {def}))"
            ));
            ab_items.push(format!("(box __p{fidx})"));
            let val_item = if flisp_type_surface_exact(p).is_some() {
                format!("(box __a{i})")
            } else {
                format!("(if __p{fidx} (box __a{i}) (box ()))")
            };
            ab_items.push(val_item);
        }
    }
    if let Some(rest_ty) = rest {
        let ts = flisp_type_surface(rest_ty);
        param_strs.push("&rest".into());
        param_strs.push(format!("(__rest_args {ts})"));
        ab_items.push("(box __rest_args)".into());
    }
    if !arity.keys.is_empty() {
        param_strs.push("&key".into());
        for (&key_sym, p) in arity.keys.iter().zip(&params[positional..]) {
            let kname = syms.resolve(key_sym);
            let kname = kname.strip_prefix(':').unwrap_or(kname);
            let ts = flisp_type_surface(p);
            let def = flisp_type_default_surface(p);
            let fidx = flag_idx;
            flag_idx += 1;
            param_strs.push(format!(
                "({kname} {ts} (begin (buffer-set! __present {fidx}usize false) {def}))"
            ));
            ab_items.push(format!("(box __p{fidx})"));
            let val_item = if flisp_type_surface_exact(p).is_some() {
                format!("(box {kname})")
            } else {
                format!("(if __p{fidx} (box {kname}) (box ()))")
            };
            ab_items.push(val_item);
        }
    }

    let n_ab = ab_items.len();
    let mut sets = String::new();
    for (slot, item) in ab_items.iter().enumerate() {
        sets.push_str(&format!(" (buffer-set! __ab {slot}usize {item})"));
    }
    let call_body = if n_ab == 0 {
        "(__host_call __IDX__ (make-buffer 0usize (box ())))".to_owned()
    } else {
        format!("(let ((__ab (make-buffer {n_ab}usize (box ())))){sets} (__host_call __IDX__ __ab))")
    };
    let ret_expr = if ret_s == "Any" {
        call_body
    } else if ret_s == "Unit" {
        format!("(begin {call_body} ())")
    } else {
        format!("(expect {ret_s} {call_body})")
    };

    if n_flags == 0 {
        // Prefix with `(let () ...)` so `__refl_eval_syntax` recognizes complex arity (`&rest`) in O(1).
        format!("(let () (fn ({}) {ret_s} {ret_expr}))", param_strs.join(" "))
    } else {
        let mut p_binds = Vec::with_capacity(n_flags);
        let mut resets = String::new();
        for f in 0..n_flags {
            p_binds.push(format!("(__p{f} (buffer-ref __present {f}usize))"));
            resets.push_str(&format!(" (buffer-set! __present {f}usize true)"));
        }
        format!(
            "(let ((__present (make-buffer {n_flags}usize true))) (fn ({}) {ret_s} (let ({}){resets} {ret_expr})))",
            param_strs.join(" "),
            p_binds.join(" "),
        )
    }
}

fn is_refl_intrinsic(op: Intrinsic) -> bool {
    use Intrinsic::*;
    matches!(
        op,
        MakeEnv
            | EnvDefine
            | EnvLookup
            | Eval
            | SyntaxToDatum
            | DatumToSyntax
            | DatumCons
            | DatumAppend
            | SyntaxCons
            | SyntaxAppend
            | SyntaxIsIdent
            | FreeIdentEq
            | BoundIdentEq
            | SymName
            | SymIntern
    )
}

fn scan_type_refl(ty: &Type, sym_needed: &mut bool, full_needed: &mut bool) {
    if *full_needed {
        return;
    }
    match ty {
        Type::Datum | Type::Syntax | Type::Environment | Type::Operative => {
            *full_needed = true;
            *sym_needed = true;
        }
        Type::Symbol => *sym_needed = true,
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::FrozenBuffer(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Continuation(t)
        | Type::Channel(t)
        | Type::Task(t) => scan_type_refl(t, sym_needed, full_needed),
        Type::Fn { params, rest, ret, .. } => {
            for p in params {
                scan_type_refl(p, sym_needed, full_needed);
            }
            if let Some(r) = rest {
                scan_type_refl(r, sym_needed, full_needed);
            }
            scan_type_refl(ret, sym_needed, full_needed);
        }
        Type::Named { args, .. } => {
            for a in args {
                scan_type_refl(a, sym_needed, full_needed);
            }
        }
        _ => {}
    }
}

fn scan_expr_refl(expr: &TypedExpr, sym_needed: &mut bool, full_needed: &mut bool) {
    if *full_needed {
        return;
    }
    scan_type_refl(&expr.ty, sym_needed, full_needed);
    if *full_needed {
        return;
    }
    match &expr.kind {
        TypedExprKind::Vau { .. }
        | TypedExprKind::Operate { .. }
        | TypedExprKind::CaptureEnv { .. } => {
            *full_needed = true;
            *sym_needed = true;
        }
        TypedExprKind::Lit(TypedLiteral::Datum(_) | TypedLiteral::Syntax(_)) => {
            *full_needed = true;
            *sym_needed = true;
        }
        TypedExprKind::Lit(TypedLiteral::Symbol(_)) => {
            *sym_needed = true;
        }
        TypedExprKind::Intrinsic { op, args, .. } => {
            if matches!(op, Intrinsic::SymName | Intrinsic::SymIntern) {
                *sym_needed = true;
            } else if is_refl_intrinsic(*op) {
                *full_needed = true;
                *sym_needed = true;
                return;
            }
            for a in args {
                scan_expr_refl(a, sym_needed, full_needed);
            }
        }
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => scan_expr_refl(body, sym_needed, full_needed),
        TypedExprKind::App { callee, args } => {
            scan_expr_refl(callee, sym_needed, full_needed);
            for a in args {
                scan_expr_refl(a, sym_needed, full_needed);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            scan_expr_refl(cond, sym_needed, full_needed);
            scan_expr_refl(then_branch, sym_needed, full_needed);
            scan_expr_refl(else_branch, sym_needed, full_needed);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. } => {
            scan_expr_refl(init, sym_needed, full_needed);
            scan_expr_refl(body, sym_needed, full_needed);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, init) in bindings {
                scan_expr_refl(init, sym_needed, full_needed);
            }
            scan_expr_refl(body, sym_needed, full_needed);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                scan_expr_refl(e, sym_needed, full_needed);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            scan_expr_refl(scrutinee, sym_needed, full_needed);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    scan_expr_refl(g, sym_needed, full_needed);
                }
                scan_expr_refl(&arm.body, sym_needed, full_needed);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            scan_expr_refl(enter, sym_needed, full_needed);
            scan_expr_refl(body, sym_needed, full_needed);
            scan_expr_refl(exit, sym_needed, full_needed);
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } => {}
    }
}

fn visit_expr_bids(expr: &TypedExpr, f: &mut impl FnMut(BindingId)) {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => f(*id),
        TypedExprKind::Fn { params, body, .. } => {
            for p in params {
                f(p.id);
            }
            visit_expr_bids(body, f);
        }
        TypedExprKind::App { callee, args } => {
            visit_expr_bids(callee, f);
            for a in args {
                visit_expr_bids(a, f);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            visit_expr_bids(cond, f);
            visit_expr_bids(then_branch, f);
            visit_expr_bids(else_branch, f);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            f(*id);
            visit_expr_bids(init, f);
            visit_expr_bids(body, f);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (id, _, _, init) in bindings {
                f(*id);
                visit_expr_bids(init, f);
            }
            visit_expr_bids(body, f);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                visit_expr_bids(e, f);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => visit_expr_bids(target, f),
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            visit_expr_bids(target, f);
            visit_expr_bids(value, f);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            visit_expr_bids(scrutinee, f);
            for arm in arms {
                visit_pat_bids(&arm.pattern, f);
                if let Some(g) = &arm.guard {
                    visit_expr_bids(g, f);
                }
                visit_expr_bids(&arm.body, f);
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            f(*err_id);
            visit_expr_bids(body, f);
            visit_expr_bids(handler, f);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            visit_expr_bids(enter, f);
            visit_expr_bids(body, f);
            visit_expr_bids(exit, f);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            f(*buf_id);
            visit_expr_bids(len, f);
            visit_expr_bids(body, f);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            f(*scope_id);
            visit_expr_bids(body, f);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            for (id, _) in syntax_params {
                f(*id);
            }
            f(env_param.0);
            visit_expr_bids(body, f);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                f(b.lookup_id);
            }
        }
        TypedExprKind::Lit(_) => {}
    }
}

fn visit_pat_bids(pat: &TypedPattern, f: &mut impl FnMut(BindingId)) {
    match pat {
        TypedPattern::Bind(id) => f(*id),
        TypedPattern::Variant { fields, .. } => {
            for p in fields {
                visit_pat_bids(p, f);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, p) in fields {
                visit_pat_bids(p, f);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn collect_used_bids(module: &TypedModule) -> HashSet<u32> {
    let mut used = HashSet::new();
    for d in &module.defs {
        used.insert(d.id.0);
        visit_expr_bids(&d.init, &mut |id| {
            used.insert(id.0);
        });
    }
    used
}

fn remap_rt_type(ty: &mut Type, tid_off: u32) {
    ty.map_nominals(&mut |id| TypeId(id.0 + tid_off));
}

fn remap_rt_pat(pat: &mut TypedPattern, bid_map: &HashMap<u32, u32>) {
    match pat {
        TypedPattern::Bind(id) => {
            if let Some(&m) = bid_map.get(&id.0) {
                id.0 = m;
            }
        }
        TypedPattern::Variant { fields, .. } => {
            for p in fields {
                remap_rt_pat(p, bid_map);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, p) in fields {
                remap_rt_pat(p, bid_map);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn remap_rt_expr(expr: &mut TypedExpr, bid_map: &HashMap<u32, u32>, tid_off: u32) {
    let map_bid = |id: &mut BindingId| {
        if let Some(&m) = bid_map.get(&id.0) {
            id.0 = m;
        }
    };
    remap_rt_type(&mut expr.ty, tid_off);
    match &mut expr.kind {
        TypedExprKind::Var { id, type_args, .. } => {
            map_bid(id);
            for t in type_args {
                remap_rt_type(t, tid_off);
            }
        }
        TypedExprKind::Fn { params, ret_ty, body, .. } => {
            for p in params {
                map_bid(&mut p.id);
                remap_rt_type(&mut p.ty, tid_off);
            }
            remap_rt_type(ret_ty, tid_off);
            remap_rt_expr(body, bid_map, tid_off);
        }
        TypedExprKind::App { callee, args } => {
            remap_rt_expr(callee, bid_map, tid_off);
            for a in args {
                remap_rt_expr(a, bid_map, tid_off);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            remap_rt_expr(cond, bid_map, tid_off);
            remap_rt_expr(then_branch, bid_map, tid_off);
            remap_rt_expr(else_branch, bid_map, tid_off);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            map_bid(id);
            remap_rt_expr(init, bid_map, tid_off);
            remap_rt_expr(body, bid_map, tid_off);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (id, _, ty, init) in bindings {
                map_bid(id);
                remap_rt_type(ty, tid_off);
                remap_rt_expr(init, bid_map, tid_off);
            }
            remap_rt_expr(body, bid_map, tid_off);
        }
        TypedExprKind::Begin(es) => {
            for e in es {
                remap_rt_expr(e, bid_map, tid_off);
            }
        }
        TypedExprKind::Intrinsic { args, type_args, .. } => {
            for a in args {
                remap_rt_expr(a, bid_map, tid_off);
            }
            for t in type_args {
                remap_rt_type(t, tid_off);
            }
        }
        TypedExprKind::MakeRecord { type_id, type_args, fields }
        | TypedExprKind::MakeVariant { type_id, type_args, fields, .. } => {
            type_id.0 += tid_off;
            for t in type_args {
                remap_rt_type(t, tid_off);
            }
            for f in fields {
                remap_rt_expr(f, bid_map, tid_off);
            }
        }
        TypedExprKind::FieldGet { target, type_id, .. } => {
            type_id.0 += tid_off;
            remap_rt_expr(target, bid_map, tid_off);
        }
        TypedExprKind::FieldSet { target, type_id, value, .. } => {
            type_id.0 += tid_off;
            remap_rt_expr(target, bid_map, tid_off);
            remap_rt_expr(value, bid_map, tid_off);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            remap_rt_expr(scrutinee, bid_map, tid_off);
            for arm in arms {
                remap_rt_pat(&mut arm.pattern, bid_map);
                if let Some(g) = &mut arm.guard {
                    remap_rt_expr(g, bid_map, tid_off);
                }
                remap_rt_expr(&mut arm.body, bid_map, tid_off);
            }
        }
        TypedExprKind::Try { body, err_id, err_ty, handler, .. } => {
            map_bid(err_id);
            remap_rt_type(err_ty, tid_off);
            remap_rt_expr(body, bid_map, tid_off);
            remap_rt_expr(handler, bid_map, tid_off);
        }
        TypedExprKind::Raise(v)
        | TypedExprKind::WithDelimiter { body: v }
        | TypedExprKind::CallCC { func: v } => remap_rt_expr(v, bid_map, tid_off),
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            remap_rt_expr(enter, bid_map, tid_off);
            remap_rt_expr(body, bid_map, tid_off);
            remap_rt_expr(exit, bid_map, tid_off);
        }
        TypedExprKind::WithScratch { buf_id, elem_ty, len, body, .. } => {
            map_bid(buf_id);
            remap_rt_type(elem_ty, tid_off);
            remap_rt_expr(len, bid_map, tid_off);
            remap_rt_expr(body, bid_map, tid_off);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            map_bid(scope_id);
            remap_rt_expr(body, bid_map, tid_off);
        }
        TypedExprKind::TryCast { target_ty, value } | TypedExprKind::Expect { target_ty, value } => {
            remap_rt_type(target_ty, tid_off);
            remap_rt_expr(value, bid_map, tid_off);
        }
        TypedExprKind::Vau { syntax_params, env_param, ret_ty, body } => {
            for (id, _) in syntax_params {
                map_bid(id);
            }
            map_bid(&mut env_param.0);
            remap_rt_type(ret_ty, tid_off);
            remap_rt_expr(body, bid_map, tid_off);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            remap_rt_expr(operative, bid_map, tid_off);
            remap_rt_expr(env, bid_map, tid_off);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

#[derive(Clone)]
struct HelperRef {
    id: BindingId,
    sym: SymbolId,
    ty: Type,
}

struct ReflCtx<'a> {
    syms: &'a mut SymbolInterner,
    sym_tid: TypeId,
    datum_tid: TypeId,
    syntax_tid: TypeId,
    slist_tid: TypeId,
    vlist_tid: TypeId,
    env_tid: TypeId,
    vau_tid: TypeId,
    callable_tid: TypeId,
    helpers: HashMap<String, HelperRef>,
    next_bid: u32,
}

impl<'a> ReflCtx<'a> {
    fn sym_ty(&self) -> Type { Type::Named { def: self.sym_tid, args: Vec::new() } }
    fn datum_ty(&self) -> Type { Type::Named { def: self.datum_tid, args: Vec::new() } }
    fn syntax_ty(&self) -> Type { Type::Named { def: self.syntax_tid, args: Vec::new() } }
    fn slist_ty(&self) -> Type { Type::Named { def: self.slist_tid, args: Vec::new() } }
    fn vlist_ty(&self) -> Type { Type::Named { def: self.vlist_tid, args: Vec::new() } }
    fn env_ty(&self) -> Type { Type::Named { def: self.env_tid, args: Vec::new() } }
    fn vau_ty(&self) -> Type { Type::Named { def: self.vau_tid, args: Vec::new() } }
    fn callable_ty(&self) -> Type { Type::Named { def: self.callable_tid, args: Vec::new() } }

    fn fresh_bid(&mut self) -> BindingId {
        let id = BindingId(self.next_bid);
        self.next_bid += 1;
        id
    }

    fn rewrite_type(&self, ty: &Type) -> Type {
        match ty {
            Type::Symbol => self.sym_ty(),
            Type::Datum => self.datum_ty(),
            Type::Syntax => self.syntax_ty(),
            Type::Environment => self.env_ty(),
            Type::Operative => self.vau_ty(),
            Type::Cell(t) => Type::Cell(Box::new(self.rewrite_type(t))),
            Type::Buffer(t) => Type::Buffer(Box::new(self.rewrite_type(t))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(self.rewrite_type(elem)), len: *len },
            Type::Slice(t) => Type::Slice(Box::new(self.rewrite_type(t))),
            Type::ReadSlice(t) => Type::ReadSlice(Box::new(self.rewrite_type(t))),
            Type::FrozenBuffer(t) => Type::FrozenBuffer(Box::new(self.rewrite_type(t))),
            Type::ScratchSlice { elem, region } => Type::ScratchSlice { elem: Box::new(self.rewrite_type(elem)), region: *region },
            Type::Continuation(t) => Type::Continuation(Box::new(self.rewrite_type(t))),
            Type::Channel(t) => Type::Channel(Box::new(self.rewrite_type(t))),
            Type::Task(t) => Type::Task(Box::new(self.rewrite_type(t))),
            Type::Named { def, args } => {
                Type::Named { def: *def, args: args.iter().map(|a| self.rewrite_type(a)).collect() }
            }
            Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
                params: params.iter().map(|p| self.rewrite_type(p)).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(self.rewrite_type(r))),
                ret: Box::new(self.rewrite_type(ret)),
                effects: effects.clone(),
            },
            other => other.clone(),
        }
    }

    fn rewrite_typedef(&self, td: &mut TypeDef) {
        match &mut td.kind {
            TypeDefKind::Record(r) => {
                for f in &mut r.fields {
                    f.ty = self.rewrite_type(&f.ty);
                }
            }
            TypeDefKind::Sum(s) => {
                for v in &mut s.variants {
                    for f in &mut v.fields {
                        *f = self.rewrite_type(f);
                    }
                }
            }
            TypeDefKind::Opaque { underlying } => {
                if let Some(u) = underlying {
                    let mut tmp = TypeDef {
                        id: td.id,
                        identity: td.identity,
                        abi_identity: td.abi_identity,
                        name: td.name,
                        type_params: Vec::new(),
                        kind: (**u).clone(),
                        derived_eq: false,
                        is_sendable: td.is_sendable,
                    };
                    self.rewrite_typedef(&mut tmp);
                    **u = tmp.kind;
                }
            }
        }
    }

    fn call(&self, name: &str, args: Vec<TypedExpr>, ret_ty: Type, effects: EffectSet, span: Span, origin: OriginId) -> TypedExpr {
        let h = &self.helpers[name];
        let callee = TypedExpr {
            kind: TypedExprKind::Var { id: h.id, name: h.sym, type_args: Vec::new() },
            ty: h.ty.clone(),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        TypedExpr {
            kind: TypedExprKind::App { callee: Box::new(callee), args },
            ty: ret_ty,
            effects,
            is_tail: false,
            span,
            origin,
        }
    }

    fn lit_str(s: String, span: Span, origin: OriginId) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::String(s.into())),
            ty: Type::String,
            effects: EffectSet::ALLOC,
            is_tail: false,
            span,
            origin,
        }
    }

    fn lit_i64(n: i64, span: Span, origin: OriginId) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Int(n.into(), IntWidth::I64)),
            ty: Type::Int(IntWidth::I64),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        }
    }

    fn lit_u64(n: u64, span: Span, origin: OriginId) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::UInt(n, IntWidth::U64)),
            ty: Type::Int(IntWidth::U64),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        }
    }

    fn lit_bool(b: bool, span: Span, origin: OriginId) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Bool(b)),
            ty: Type::Bool,
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        }
    }

    fn box_any(e: TypedExpr) -> TypedExpr {
        if e.ty == Type::Any {
            return e;
        }
        let span = e.span;
        let origin = e.origin;
        let eff = e.effects.union(EffectSet::ALLOC);
        TypedExpr {
            kind: TypedExprKind::Intrinsic { op: Intrinsic::Box, args: vec![e], type_args: Vec::new() },
            ty: Type::Any,
            effects: eff,
            is_tail: false,
            span,
            origin,
        }
    }

    fn unbox_any(e: TypedExpr, target_ty: Type) -> TypedExpr {
        if target_ty == Type::Any {
            return e;
        }
        let span = e.span;
        let origin = e.origin;
        let eff = e.effects.union(EffectSet::RAISE);
        TypedExpr {
            kind: TypedExprKind::Expect { target_ty: target_ty.clone(), value: Box::new(e) },
            ty: target_ty,
            effects: eff,
            is_tail: false,
            span,
            origin,
        }
    }

    fn mk_variant(&self, tid: TypeId, tag: u32, fields: Vec<TypedExpr>, ty: Type, span: Span, origin: OriginId) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::MakeVariant { type_id: tid, tag, type_args: Vec::new(), fields },
            ty,
            effects: EffectSet::ALLOC,
            is_tail: false,
            span,
            origin,
        }
    }

    fn build_datum(&self, d: &Datum, span: Span, origin: OriginId) -> TypedExpr {
        let dty = self.datum_ty();
        match d {
            Datum::Nil => self.mk_variant(self.datum_tid, 0, Vec::new(), dty, span, origin),
            Datum::Bool(b) => self.mk_variant(self.datum_tid, 1, vec![Self::lit_bool(*b, span, origin)], dty, span, origin),
            Datum::Char(c) => self.mk_variant(
                self.datum_tid,
                2,
                vec![TypedExpr {
                    kind: TypedExprKind::Lit(TypedLiteral::Char(*c)),
                    ty: Type::Char,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                }],
                dty,
                span,
                origin,
            ),
            Datum::Int(n, suffix) => {
                if *suffix == IntSuffix::None {
                    if let Some(v) = n.to_i64() {
                        return self.mk_variant(self.datum_tid, 3, vec![Self::lit_i64(v, span, origin)], dty, span, origin);
                    }
                }
                let raw = format!("{n}{}", suffix.as_str());
                self.mk_variant(self.datum_tid, 8, vec![Self::lit_str(raw, span, origin)], dty, span, origin)
            }
            Datum::Float(f, suffix) => {
                if *suffix == FloatSuffix::F32 {
                    let raw = format!("{f}f32");
                    return self.mk_variant(self.datum_tid, 8, vec![Self::lit_str(raw, span, origin)], dty, span, origin);
                }
                self.mk_variant(
                    self.datum_tid,
                    4,
                    vec![TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::Float(*f, flisp_ir::FloatWidth::F64)),
                        ty: Type::Float(flisp_ir::FloatWidth::F64),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    }],
                    dty,
                    span,
                    origin,
                )
            }
            Datum::String(s) => self.mk_variant(self.datum_tid, 5, vec![Self::lit_str(s.to_string(), span, origin)], dty, span, origin),
            Datum::Symbol(sym) => {
                let s = self.syms.resolve(*sym).to_owned();
                self.mk_variant(self.datum_tid, 6, vec![Self::lit_str(s, span, origin)], dty, span, origin)
            }
            Datum::QualifiedSymbol { module, name } => {
                let s = format!("{}::{}", self.syms.resolve(*module), self.syms.resolve(*name));
                self.mk_variant(self.datum_tid, 6, vec![Self::lit_str(s, span, origin)], dty, span, origin)
            }
            Datum::Pair(h, t) => {
                let he = self.build_datum(h, span, origin);
                let te = self.build_datum(t, span, origin);
                self.mk_variant(self.datum_tid, 7, vec![he, te], dty, span, origin)
            }
        }
    }

    fn hash_scopes(s: &Syntax) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for sc in s.0.scopes.as_slice() {
            h ^= sc.0 as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn build_slist(&self, items: &[Syntax], span: Span, origin: OriginId) -> TypedExpr {
        let slty = self.slist_ty();
        let mut acc = self.mk_variant(self.slist_tid, 0, Vec::new(), slty.clone(), span, origin);
        for item in items.iter().rev() {
            let e = self.build_syntax(item, span, origin);
            acc = self.mk_variant(self.slist_tid, 1, vec![e, acc], slty.clone(), span, origin);
        }
        acc
    }

    fn build_syntax(&self, s: &Syntax, span: Span, origin: OriginId) -> TypedExpr {
        let datum = s.to_datum();
        let d_expr = self.build_datum(&datum, span, origin);
        let sc_hash = Self::hash_scopes(s);
        let res_id = s.0.resolved.map_or(-1i64, i64::from);
        let (is_list, items_expr) = match &s.0.kind {
            SyntaxKind::List(items) => (true, self.build_slist(items, span, origin)),
            _ => (false, self.mk_variant(self.slist_tid, 0, Vec::new(), self.slist_ty(), span, origin)),
        };
        self.call(
            "__refl_make_syntax",
            vec![
                d_expr,
                Self::lit_u64(sc_hash, span, origin),
                Self::lit_i64(res_id, span, origin),
                Self::lit_bool(is_list, span, origin),
                items_expr,
            ],
            self.syntax_ty(),
            EffectSet::ALLOC,
            span,
            origin,
        )
    }

    fn wrap_captured_fn(
        &mut self,
        fn_var: TypedExpr,
        params: &[Type],
        arity: &FnArity,
        rest: Option<&Type>,
        ret: &Type,
        has_capture: bool,
        span: Span,
        origin: OriginId,
    ) -> TypedExpr {
        let wrapper_src = generate_host_fn_wrapper(params, arity, rest, ret, self.syms);
        let vl_id = self.fresh_bid();
        let vl_sym = self.syms.intern("__refl_args");
        let vl_ty = self.vlist_ty();

        let positional = params.len().saturating_sub(arity.keys.len());
        let required = positional.saturating_sub(arity.optional);

        // Each slot read from `__ReflValList`:
        // - Required(r_pty) -> 1 ABI arg
        // - Optional(r_pty) -> 2 vlist items (present: Bool, val: Any) -> 2 ABI args (present, if present unbox else Absent)
        // - Rest(r_buf_ty) -> 1 vlist item (Buffer T) -> 1 ABI arg
        enum SlotSpec {
            Required(Type),
            OptPairExact(Type),
            OptPairAbsent(Type),
            RestExact(Type),
            RestAnyToTyped(Type),
        }
        let mut slots: Vec<SlotSpec> = Vec::new();
        for pty in &params[..required] {
            slots.push(SlotSpec::Required(self.rewrite_type(pty)));
        }
        for pty in &params[required..positional] {
            let r_pty = self.rewrite_type(pty);
            if flisp_type_surface_exact(pty).is_some() {
                slots.push(SlotSpec::OptPairExact(r_pty));
            } else {
                slots.push(SlotSpec::OptPairAbsent(r_pty));
            }
        }
        if let Some(rest_elem) = rest {
            let r_elem = self.rewrite_type(rest_elem);
            if flisp_type_surface_exact(rest_elem).is_some() {
                slots.push(SlotSpec::RestExact(Type::Buffer(Box::new(r_elem))));
            } else {
                slots.push(SlotSpec::RestAnyToTyped(r_elem));
            }
        }
        for pty in &params[positional..] {
            let r_pty = self.rewrite_type(pty);
            if flisp_type_surface_exact(pty).is_some() {
                slots.push(SlotSpec::OptPairExact(r_pty));
            } else {
                slots.push(SlotSpec::OptPairAbsent(r_pty));
            }
        }

        // Flatten into individual vlist pulls (each pull binds an Any value + next tail).
        enum PullKind {
            Plain(BindingId, SymbolId, Type),
            RestAnyToTyped(BindingId, SymbolId, Type),
            OptFlag(BindingId, SymbolId),
            OptVal(BindingId, SymbolId, BindingId, SymbolId, Type),
        }
        let mut pulls: Vec<(BindingId, PullKind)> = Vec::new();
        let mut abi_args: Vec<TypedExpr> = Vec::new();
        let mut arg_idx = 0usize;
        for slot in slots {
            match slot {
                SlotSpec::Required(r_pty) | SlotSpec::RestExact(r_pty) => {
                    let aid = self.fresh_bid();
                    let asym = self.syms.intern(&format!("__refl_arg_{arg_idx}"));
                    let tid = self.fresh_bid();
                    arg_idx += 1;
                    abi_args.push(TypedExpr {
                        kind: TypedExprKind::Var { id: aid, name: asym, type_args: Vec::new() },
                        ty: r_pty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    pulls.push((tid, PullKind::Plain(aid, asym, r_pty)));
                }
                SlotSpec::RestAnyToTyped(r_elem) => {
                    let aid = self.fresh_bid();
                    let asym = self.syms.intern(&format!("__refl_arg_{arg_idx}"));
                    let tid = self.fresh_bid();
                    let r_buf_ty = Type::Buffer(Box::new(r_elem.clone()));
                    arg_idx += 1;
                    abi_args.push(TypedExpr {
                        kind: TypedExprKind::Var { id: aid, name: asym, type_args: Vec::new() },
                        ty: r_buf_ty,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    pulls.push((tid, PullKind::RestAnyToTyped(aid, asym, r_elem)));
                }
                SlotSpec::OptPairExact(r_pty) => {
                    let pid = self.fresh_bid();
                    let psym = self.syms.intern(&format!("__refl_pres_{arg_idx}"));
                    let ptid = self.fresh_bid();
                    let aid = self.fresh_bid();
                    let asym = self.syms.intern(&format!("__refl_arg_{arg_idx}"));
                    let vtid = self.fresh_bid();
                    arg_idx += 1;
                    abi_args.push(TypedExpr {
                        kind: TypedExprKind::Var { id: pid, name: psym, type_args: Vec::new() },
                        ty: Type::Bool,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    abi_args.push(TypedExpr {
                        kind: TypedExprKind::Var { id: aid, name: asym, type_args: Vec::new() },
                        ty: r_pty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    pulls.push((ptid, PullKind::OptFlag(pid, psym)));
                    pulls.push((vtid, PullKind::Plain(aid, asym, r_pty)));
                }
                SlotSpec::OptPairAbsent(r_pty) => {
                    let pid = self.fresh_bid();
                    let psym = self.syms.intern(&format!("__refl_pres_{arg_idx}"));
                    let ptid = self.fresh_bid();
                    let aid = self.fresh_bid();
                    let asym = self.syms.intern(&format!("__refl_arg_{arg_idx}"));
                    let vtid = self.fresh_bid();
                    arg_idx += 1;
                    abi_args.push(TypedExpr {
                        kind: TypedExprKind::Var { id: pid, name: psym, type_args: Vec::new() },
                        ty: Type::Bool,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    abi_args.push(TypedExpr {
                        kind: TypedExprKind::Var { id: aid, name: asym, type_args: Vec::new() },
                        ty: r_pty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    pulls.push((ptid, PullKind::OptFlag(pid, psym)));
                    pulls.push((vtid, PullKind::OptVal(aid, asym, pid, psym, r_pty)));
                }
            }
        }

        let r_ret = self.rewrite_type(ret);
        let refl_direct_eff = EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND);
        let raw_call_eff = match &fn_var.ty {
            Type::Fn { effects, .. } => effects.upper_bound().without(EffectSet::SUSPEND),
            _ => refl_direct_eff,
        };
        let raw_call = TypedExpr {
            kind: TypedExprKind::App { callee: Box::new(fn_var), args: abi_args },
            ty: r_ret.clone(),
            effects: raw_call_eff,
            is_tail: false,
            span,
            origin,
        };
        let (call, call_eff) = if has_capture || raw_call_eff.contains(flisp_common::Effect::Capture) {
            let eff_delim = raw_call_eff.without(EffectSet::CAPTURE);
            (
                TypedExpr {
                    kind: TypedExprKind::WithDelimiter { body: Box::new(raw_call) },
                    ty: r_ret,
                    effects: eff_delim,
                    is_tail: false,
                    span,
                    origin,
                },
                eff_delim,
            )
        } else {
            (raw_call, raw_call_eff)
        };
        let boxed = Self::box_any(call);
        let final_tail_id = pulls.last().map(|(tid, _)| *tid).unwrap_or(vl_id);
        let check_empty = self.call(
            "__refl_vlist_expect_empty",
            vec![TypedExpr {
                kind: TypedExprKind::Var { id: final_tail_id, name: vl_sym, type_args: Vec::new() },
                ty: vl_ty.clone(),
                effects: EffectSet::PURE,
                is_tail: false,
                span,
                origin,
            }],
            Type::Unit,
            EffectSet::RAISE,
            span,
            origin,
        );
        let mut inner = TypedExpr {
            kind: TypedExprKind::Begin(vec![check_empty, boxed]),
            ty: Type::Any,
            effects: call_eff.union(EffectSet::RAISE),
            is_tail: false,
            span,
            origin,
        };
        for i in (0..pulls.len()).rev() {
            let src_id = if i == 0 { vl_id } else { pulls[i - 1].0 };
            let src_var = TypedExpr {
                kind: TypedExprKind::Var { id: src_id, name: vl_sym, type_args: Vec::new() },
                ty: vl_ty.clone(),
                effects: EffectSet::PURE,
                is_tail: false,
                span,
                origin,
            };
            let hd = self.call("__refl_vlist_head", vec![src_var.clone()], Type::Any, EffectSet::RAISE, span, origin);
            let tl = self.call("__refl_vlist_tail", vec![src_var], vl_ty.clone(), EffectSet::RAISE, span, origin);
            let (tid, ref kind) = pulls[i];
            inner = TypedExpr {
                kind: TypedExprKind::Let {
                    id: tid,
                    name: vl_sym,
                    generic_params: 0..0,
                    init: Box::new(tl),
                    body: Box::new(inner),
                },
                ty: Type::Any,
                effects: call_eff.union(EffectSet::RAISE),
                is_tail: false,
                span,
                origin,
            };
            match kind {
                PullKind::Plain(aid, asym, r_pty) => {
                    let unboxed = Self::unbox_any(hd, r_pty.clone());
                    inner = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: *aid,
                            name: *asym,
                            generic_params: 0..0,
                            init: Box::new(unboxed),
                            body: Box::new(inner),
                        },
                        ty: Type::Any,
                        effects: call_eff.union(EffectSet::RAISE),
                        is_tail: false,
                        span,
                        origin,
                    };
                }
                PullKind::RestAnyToTyped(aid, asym, r_elem) => {
                    // Convert boxed `(Buffer Any)` from eval wrapper into typed `(Buffer r_elem)`.
                    let buf_any_ty = Type::Buffer(Box::new(Type::Any));
                    let buf_elem_ty = Type::Buffer(Box::new(r_elem.clone()));
                    let usize_ty = Type::Int(IntWidth::USize);
                    let src_id = self.fresh_bid();
                    let src_sym = self.syms.intern("__refl_rest_src");
                    let len_id = self.fresh_bid();
                    let len_sym = self.syms.intern("__refl_rest_len");
                    let dst_id = self.fresh_bid();
                    let dst_sym = self.syms.intern("__refl_rest_dst");
                    let fill_id = self.fresh_bid();
                    let fill_sym = self.syms.intern("__refl_rest_fill");
                    let idx_id = self.fresh_bid();
                    let idx_sym = self.syms.intern("__refl_rest_i");
                    let mk_var = |id, name, ty: Type| TypedExpr {
                        kind: TypedExprKind::Var { id, name, type_args: Vec::new() },
                        ty,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let fill_eff = EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::RAISE);
                    let fill_ty = Type::Fn {
                        params: vec![usize_ty.clone()],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Unit),
                        effects: EffectRow::concrete(fill_eff),
                    };
                    let cond = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::Lt,
                            type_args: Vec::new(),
                            args: vec![
                                mk_var(idx_id, idx_sym, usize_ty.clone()),
                                mk_var(len_id, len_sym, usize_ty.clone()),
                            ],
                        },
                        ty: Type::Bool,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let elem_any = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::BufRef,
                            type_args: Vec::new(),
                            args: vec![
                                mk_var(src_id, src_sym, buf_any_ty.clone()),
                                mk_var(idx_id, idx_sym, usize_ty.clone()),
                            ],
                        },
                        ty: Type::Any,
                        effects: EffectSet::READ.union(EffectSet::RAISE),
                        is_tail: false,
                        span,
                        origin,
                    };
                    let elem_typed = Self::unbox_any(elem_any, r_elem.clone());
                    let set_call = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::BufSet,
                            type_args: Vec::new(),
                            args: vec![
                                mk_var(dst_id, dst_sym, buf_elem_ty.clone()),
                                mk_var(idx_id, idx_sym, usize_ty.clone()),
                                elem_typed,
                            ],
                        },
                        ty: Type::Unit,
                        effects: EffectSet::WRITE.union(EffectSet::RAISE),
                        is_tail: false,
                        span,
                        origin,
                    };
                    let next_i = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::IntAdd,
                            type_args: Vec::new(),
                            args: vec![
                                mk_var(idx_id, idx_sym, usize_ty.clone()),
                                TypedExpr {
                                    kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::USize)),
                                    ty: usize_ty.clone(),
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span,
                                    origin,
                                },
                            ],
                        },
                        ty: usize_ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let rec_call = TypedExpr {
                        kind: TypedExprKind::App {
                            callee: Box::new(mk_var(fill_id, fill_sym, fill_ty.clone())),
                            args: vec![next_i],
                        },
                        ty: Type::Unit,
                        effects: fill_eff,
                        is_tail: true,
                        span,
                        origin,
                    };
                    let fill_body = TypedExpr {
                        kind: TypedExprKind::If {
                            cond: Box::new(cond),
                            then_branch: Box::new(TypedExpr {
                                kind: TypedExprKind::Begin(vec![set_call, rec_call]),
                                ty: Type::Unit,
                                effects: fill_eff,
                                is_tail: true,
                                span,
                                origin,
                            }),
                            else_branch: Box::new(TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::Unit),
                                ty: Type::Unit,
                                effects: EffectSet::PURE,
                                is_tail: true,
                                span,
                                origin,
                            }),
                        },
                        ty: Type::Unit,
                        effects: fill_eff,
                        is_tail: true,
                        span,
                        origin,
                    };
                    let fill_fn = TypedExpr {
                        kind: TypedExprKind::Fn {
                            params: vec![TypedParam {
                                id: idx_id,
                                name: idx_sym,
                                ty: usize_ty.clone(),
                                span,
                            }],
                            ret_ty: Type::Unit,
                            effect_row: EffectRow::concrete(fill_eff),
                            body: Box::new(fill_body),
                        },
                        ty: fill_ty.clone(),
                        effects: EffectSet::ALLOC,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let start_call = TypedExpr {
                        kind: TypedExprKind::App {
                            callee: Box::new(mk_var(fill_id, fill_sym, fill_ty.clone())),
                            args: vec![TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                                ty: usize_ty.clone(),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            }],
                        },
                        ty: Type::Unit,
                        effects: fill_eff,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let loop_and_ret = TypedExpr {
                        kind: TypedExprKind::LetRec {
                            bindings: vec![(fill_id, fill_sym, fill_ty, fill_fn)],
                            body: Box::new(TypedExpr {
                                kind: TypedExprKind::Begin(vec![
                                    start_call,
                                    mk_var(dst_id, dst_sym, buf_elem_ty.clone()),
                                ]),
                                ty: buf_elem_ty.clone(),
                                effects: fill_eff,
                                is_tail: false,
                                span,
                                origin,
                            }),
                        },
                        ty: buf_elem_ty.clone(),
                        effects: fill_eff.union(EffectSet::ALLOC),
                        is_tail: false,
                        span,
                        origin,
                    };
                    let make_dst = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::BufNewZeroed,
                            type_args: Vec::new(),
                            args: vec![mk_var(len_id, len_sym, usize_ty.clone())],
                        },
                        ty: buf_elem_ty.clone(),
                        effects: EffectSet::ALLOC,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let let_dst = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: dst_id,
                            name: dst_sym,
                            generic_params: 0..0,
                            init: Box::new(make_dst),
                            body: Box::new(loop_and_ret),
                        },
                        ty: buf_elem_ty.clone(),
                        effects: fill_eff.union(EffectSet::ALLOC),
                        is_tail: false,
                        span,
                        origin,
                    };
                    let buf_len = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::BufLen,
                            type_args: Vec::new(),
                            args: vec![mk_var(src_id, src_sym, buf_any_ty.clone())],
                        },
                        ty: usize_ty,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let let_len = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: len_id,
                            name: len_sym,
                            generic_params: 0..0,
                            init: Box::new(buf_len),
                            body: Box::new(let_dst),
                        },
                        ty: buf_elem_ty.clone(),
                        effects: fill_eff.union(EffectSet::ALLOC),
                        is_tail: false,
                        span,
                        origin,
                    };
                    let conv_expr = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: src_id,
                            name: src_sym,
                            generic_params: 0..0,
                            init: Box::new(Self::unbox_any(hd, buf_any_ty)),
                            body: Box::new(let_len),
                        },
                        ty: buf_elem_ty,
                        effects: fill_eff.union(EffectSet::ALLOC),
                        is_tail: false,
                        span,
                        origin,
                    };
                    inner = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: *aid,
                            name: *asym,
                            generic_params: 0..0,
                            init: Box::new(conv_expr),
                            body: Box::new(inner),
                        },
                        ty: Type::Any,
                        effects: call_eff.union(fill_eff).union(EffectSet::ALLOC),
                        is_tail: false,
                        span,
                        origin,
                    };
                }
                PullKind::OptFlag(pid, psym) => {
                    let unboxed = Self::unbox_any(hd, Type::Bool);
                    inner = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: *pid,
                            name: *psym,
                            generic_params: 0..0,
                            init: Box::new(unboxed),
                            body: Box::new(inner),
                        },
                        ty: Type::Any,
                        effects: call_eff.union(EffectSet::RAISE),
                        is_tail: false,
                        span,
                        origin,
                    };
                }
                PullKind::OptVal(aid, asym, pid, psym, r_pty) => {
                    let unboxed = Self::unbox_any(hd, r_pty.clone());
                    let absent = TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::Absent),
                        ty: r_pty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let cond_init = TypedExpr {
                        kind: TypedExprKind::If {
                            cond: Box::new(TypedExpr {
                                kind: TypedExprKind::Var { id: *pid, name: *psym, type_args: Vec::new() },
                                ty: Type::Bool,
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            }),
                            then_branch: Box::new(unboxed),
                            else_branch: Box::new(absent),
                        },
                        ty: r_pty.clone(),
                        effects: EffectSet::RAISE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    inner = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: *aid,
                            name: *asym,
                            generic_params: 0..0,
                            init: Box::new(cond_init),
                            body: Box::new(inner),
                        },
                        ty: Type::Any,
                        effects: call_eff.union(EffectSet::RAISE),
                        is_tail: false,
                        span,
                        origin,
                    };
                }
            }
        }
        let row = EffectRow::concrete(refl_direct_eff);
        let lam = TypedExpr {
            kind: TypedExprKind::Fn {
                params: vec![TypedParam { id: vl_id, name: vl_sym, ty: vl_ty.clone(), span }],
                ret_ty: Type::Any,
                effect_row: row.clone(),
                body: Box::new(inner),
            },
            ty: Type::Fn {
                params: vec![vl_ty],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Any),
                effects: row,
            },
            effects: EffectSet::ALLOC,
            is_tail: false,
            span,
            origin,
        };
        let c = self.call(
            "__refl_make_callable",
            vec![lam, Self::lit_str(wrapper_src, span, origin)],
            self.callable_ty(),
            EffectSet::ALLOC,
            span,
            origin,
        );
        Self::box_any(c)
    }

    fn rewrite_expr(&mut self, expr: TypedExpr) -> TypedExpr {
        let span = expr.span;
        let origin = expr.origin;
        let is_tail = expr.is_tail;
        let new_ty = self.rewrite_type(&expr.ty);
        let eff = expr.effects;

        match expr.kind {
            TypedExprKind::Lit(TypedLiteral::Symbol(sym)) => {
                let s = self.syms.resolve(sym).to_owned();
                self.call("__refl_make_sym", vec![Self::lit_str(s, span, origin)], self.sym_ty(), EffectSet::ALLOC, span, origin)
            }
            TypedExprKind::Lit(TypedLiteral::Datum(d)) => self.build_datum(&d, span, origin),
            TypedExprKind::Lit(TypedLiteral::Syntax(s)) => self.build_syntax(&s, span, origin),
            TypedExprKind::CaptureEnv { bindings } => {
                let env_id = self.fresh_bid();
                let env_sym = self.syms.intern("__cap_env");
                let env_ty = self.env_ty();
                let init_env = self.call("__refl_make_env", Vec::new(), env_ty.clone(), EffectSet::ALLOC, span, origin);
                let mut stmts = Vec::with_capacity(bindings.len() + 1);
                for b in bindings {
                    let b_rty = self.rewrite_type(&b.ty);
                    let var_e = TypedExpr {
                        kind: TypedExprKind::Var { id: b.lookup_id, name: b.name, type_args: Vec::new() },
                        ty: b_rty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let boxed_val = match &b.ty {
                        Type::Fn { params, arity, rest, ret, effects, .. }
                            if !effects.concrete.contains(flisp_common::Effect::Suspend) =>
                        {
                            let has_cap = effects.concrete.contains(flisp_common::Effect::Capture);
                            self.wrap_captured_fn(
                                var_e,
                                params,
                                arity,
                                rest.as_deref(),
                                ret,
                                has_cap,
                                span,
                                origin,
                            )
                        }
                        _ => Self::box_any(var_e),
                    };
                    let b_name = self.syms.resolve(b.name).to_owned();
                    let push = self.call(
                        "__refl_env_push",
                        vec![
                            TypedExpr {
                                kind: TypedExprKind::Var { id: env_id, name: env_sym, type_args: Vec::new() },
                                ty: env_ty.clone(),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            },
                            Self::lit_str(b_name, span, origin),
                            Self::lit_i64(b.source_id.0 as i64, span, origin),
                            boxed_val,
                        ],
                        Type::Unit,
                        EffectSet::ALLOC.union(EffectSet::WRITE),
                        span,
                        origin,
                    );
                    stmts.push(push);
                }
                stmts.push(TypedExpr {
                    kind: TypedExprKind::Var { id: env_id, name: env_sym, type_args: Vec::new() },
                    ty: env_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                });
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: env_id,
                        name: env_sym,
                        generic_params: 0..0,
                        init: Box::new(init_env),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Begin(stmts),
                            ty: env_ty.clone(),
                            effects: EffectSet::ALLOC.union(EffectSet::WRITE),
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: env_ty,
                    effects: EffectSet::ALLOC.union(EffectSet::WRITE),
                    is_tail,
                    span,
                    origin,
                }
            }
            TypedExprKind::Vau { syntax_params, env_param, ret_ty: _, body } => {
                let r_body = self.rewrite_expr(*body);
                let boxed_body = Self::box_any(r_body);
                let ops_id = self.fresh_bid();
                let ops_sym = self.syms.intern("__vau_ops");
                let sl_ty = self.slist_ty();
                let env_ty = self.env_ty();
                let stx_ty = self.syntax_ty();

                let mut cur_tail_ids = Vec::with_capacity(syntax_params.len());
                for _ in 0..syntax_params.len() {
                    cur_tail_ids.push(self.fresh_bid());
                }
                let final_tail_id = cur_tail_ids.last().copied().unwrap_or(ops_id);
                let check_empty = self.call(
                    "__refl_slist_expect_empty",
                    vec![TypedExpr {
                        kind: TypedExprKind::Var { id: final_tail_id, name: ops_sym, type_args: Vec::new() },
                        ty: sl_ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    }],
                    Type::Unit,
                    EffectSet::RAISE,
                    span,
                    origin,
                );
                let body_eff = boxed_body.effects.union(EffectSet::RAISE);
                let refl_direct_eff = EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND);
                let mut inner = TypedExpr {
                    kind: TypedExprKind::Begin(vec![check_empty, boxed_body]),
                    ty: Type::Any,
                    effects: body_eff,
                    is_tail: false,
                    span,
                    origin,
                };
                for i in (0..syntax_params.len()).rev() {
                    let (pid, pname) = syntax_params[i];
                    let src_id = if i == 0 { ops_id } else { cur_tail_ids[i - 1] };
                    let src_var = TypedExpr {
                        kind: TypedExprKind::Var { id: src_id, name: ops_sym, type_args: Vec::new() },
                        ty: sl_ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let head_e = self.call("__refl_slist_head", vec![src_var.clone()], stx_ty.clone(), EffectSet::RAISE, span, origin);
                    let tail_e = self.call("__refl_slist_tail", vec![src_var], sl_ty.clone(), EffectSet::RAISE, span, origin);
                    inner = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: cur_tail_ids[i],
                            name: ops_sym,
                            generic_params: 0..0,
                            init: Box::new(tail_e),
                            body: Box::new(inner),
                        },
                        ty: Type::Any,
                        effects: body_eff,
                        is_tail: false,
                        span,
                        origin,
                    };
                    inner = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: pid,
                            name: pname,
                            generic_params: 0..0,
                            init: Box::new(head_e),
                            body: Box::new(inner),
                        },
                        ty: Type::Any,
                        effects: body_eff,
                        is_tail: false,
                        span,
                        origin,
                    };
                }
                let row = EffectRow::concrete(refl_direct_eff);
                let lam = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: vec![
                            TypedParam { id: ops_id, name: ops_sym, ty: sl_ty.clone(), span },
                            TypedParam { id: env_param.0, name: env_param.1, ty: env_ty.clone(), span },
                        ],
                        ret_ty: Type::Any,
                        effect_row: row.clone(),
                        body: Box::new(inner),
                    },
                    ty: Type::Fn {
                        params: vec![sl_ty, env_ty],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Any),
                        effects: row,
                    },
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                self.call("__refl_make_vau", vec![lam], self.vau_ty(), EffectSet::ALLOC, span, origin)
            }
            TypedExprKind::Operate { operative, env, operands } => {
                let r_op = self.rewrite_expr(*operative);
                let r_env = self.rewrite_expr(*env);
                let ops_expr = self.build_slist(&operands, span, origin);
                let refl_direct_eff = EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND);
                let res = self.call("__refl_operate", vec![r_op, ops_expr, r_env], Type::Any, refl_direct_eff, span, origin);
                Self::unbox_any(res, new_ty)
            }
            TypedExprKind::Intrinsic { op, args, type_args } => {
                let orig_arg0_ty = args.first().map(|a| a.ty.clone());
                let r_args: Vec<TypedExpr> = args.into_iter().map(|a| self.rewrite_expr(a)).collect();
                match op {
                    Intrinsic::SymIntern => {
                        self.call("__refl_make_sym", r_args, self.sym_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::SymName => {
                        self.call("__refl_sym_name", r_args, Type::String, EffectSet::PURE, span, origin)
                    }
                    Intrinsic::MakeEnv => {
                        self.call("__refl_make_env", Vec::new(), self.env_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::EnvDefine => {
                        self.call("__refl_env_define", r_args, Type::Unit, EffectSet::WRITE.union(EffectSet::ALLOC), span, origin)
                    }
                    Intrinsic::EnvLookup => {
                        self.call("__refl_env_lookup", r_args, Type::Any, EffectSet::READ.union(EffectSet::RAISE), span, origin)
                    }
                    Intrinsic::Eval => {
                        let helper = if matches!(orig_arg0_ty, Some(Type::Datum)) {
                            "__refl_eval_datum"
                        } else {
                            "__refl_eval_syntax"
                        };
                        let refl_direct_eff = EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND);
                        self.call(helper, r_args, Type::Any, refl_direct_eff, span, origin)
                    }
                    Intrinsic::SyntaxToDatum => {
                        self.call("__refl_syntax_to_datum", r_args, self.datum_ty(), EffectSet::PURE, span, origin)
                    }
                    Intrinsic::DatumToSyntax => {
                        self.call("__refl_datum_to_syntax", r_args, self.syntax_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::DatumCons => {
                        self.call("__refl_datum_cons", r_args, self.datum_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::DatumAppend => {
                        self.call("__refl_datum_append", r_args, self.datum_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::SyntaxCons => {
                        self.call("__refl_syntax_cons", r_args, self.syntax_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::SyntaxAppend => {
                        self.call("__refl_syntax_append", r_args, self.syntax_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::SyntaxIsIdent => {
                        self.call("__refl_syntax_is_ident", r_args, Type::Bool, EffectSet::PURE, span, origin)
                    }
                    Intrinsic::FreeIdentEq => {
                        self.call("__refl_free_ident_eq", r_args, Type::Bool, EffectSet::PURE, span, origin)
                    }
                    Intrinsic::BoundIdentEq => {
                        self.call("__refl_bound_ident_eq", r_args, Type::Bool, EffectSet::PURE, span, origin)
                    }
                    Intrinsic::Eq | Intrinsic::StructuralEq if orig_arg0_ty == Some(Type::Symbol) => {
                        self.call("__refl_sym_eq", r_args, Type::Bool, EffectSet::PURE, span, origin)
                    }
                    Intrinsic::Ne if orig_arg0_ty == Some(Type::Symbol) => {
                        let eq = self.call("__refl_sym_eq", r_args, Type::Bool, EffectSet::PURE, span, origin);
                        TypedExpr {
                            kind: TypedExprKind::Intrinsic { op: Intrinsic::BoolNot, args: vec![eq], type_args: Vec::new() },
                            ty: Type::Bool,
                            effects: EffectSet::PURE,
                            is_tail,
                            span,
                            origin,
                        }
                    }
                    Intrinsic::Eq | Intrinsic::StructuralEq if orig_arg0_ty == Some(Type::Datum) => {
                        self.call("__refl_datum_eq", r_args, Type::Bool, EffectSet::PURE, span, origin)
                    }
                    Intrinsic::Ne if orig_arg0_ty == Some(Type::Datum) => {
                        let eq = self.call("__refl_datum_eq", r_args, Type::Bool, EffectSet::PURE, span, origin);
                        TypedExpr {
                            kind: TypedExprKind::Intrinsic { op: Intrinsic::BoolNot, args: vec![eq], type_args: Vec::new() },
                            ty: Type::Bool,
                            effects: EffectSet::PURE,
                            is_tail,
                            span,
                            origin,
                        }
                    }
                    _ => TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op,
                            args: r_args,
                            type_args: type_args.iter().map(|t| self.rewrite_type(t)).collect(),
                        },
                        ty: new_ty,
                        effects: eff,
                        is_tail,
                        span,
                        origin,
                    },
                }
            }
            TypedExprKind::Var { id, name, type_args } => TypedExpr {
                kind: TypedExprKind::Var {
                    id,
                    name,
                    type_args: type_args.iter().map(|t| self.rewrite_type(t)).collect(),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => TypedExpr {
                kind: TypedExprKind::Fn {
                    params: params.into_iter().map(|mut p| { p.ty = self.rewrite_type(&p.ty); p }).collect(),
                    ret_ty: self.rewrite_type(&ret_ty),
                    effect_row,
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::App { callee, args } => TypedExpr {
                kind: TypedExprKind::App {
                    callee: Box::new(self.rewrite_expr(*callee)),
                    args: args.into_iter().map(|a| self.rewrite_expr(a)).collect(),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::If { cond, then_branch, else_branch } => TypedExpr {
                kind: TypedExprKind::If {
                    cond: Box::new(self.rewrite_expr(*cond)),
                    then_branch: Box::new(self.rewrite_expr(*then_branch)),
                    else_branch: Box::new(self.rewrite_expr(*else_branch)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Let { id, name, generic_params, init, body } => TypedExpr {
                kind: TypedExprKind::Let {
                    id,
                    name,
                    generic_params,
                    init: Box::new(self.rewrite_expr(*init)),
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::LetRec { bindings, body } => TypedExpr {
                kind: TypedExprKind::LetRec {
                    bindings: bindings
                        .into_iter()
                        .map(|(id, nm, ty, init)| (id, nm, self.rewrite_type(&ty), self.rewrite_expr(init)))
                        .collect(),
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Begin(es) => TypedExpr {
                kind: TypedExprKind::Begin(es.into_iter().map(|e| self.rewrite_expr(e)).collect()),
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::MakeRecord { type_id, type_args, fields } => TypedExpr {
                kind: TypedExprKind::MakeRecord {
                    type_id,
                    type_args: type_args.iter().map(|t| self.rewrite_type(t)).collect(),
                    fields: fields.into_iter().map(|f| self.rewrite_expr(f)).collect(),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::MakeVariant { type_id, tag, type_args, fields } => TypedExpr {
                kind: TypedExprKind::MakeVariant {
                    type_id,
                    tag,
                    type_args: type_args.iter().map(|t| self.rewrite_type(t)).collect(),
                    fields: fields.into_iter().map(|f| self.rewrite_expr(f)).collect(),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::FieldGet { target, type_id, field_idx } => TypedExpr {
                kind: TypedExprKind::FieldGet {
                    target: Box::new(self.rewrite_expr(*target)),
                    type_id,
                    field_idx,
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::FieldSet { target, type_id, field_idx, value } => TypedExpr {
                kind: TypedExprKind::FieldSet {
                    target: Box::new(self.rewrite_expr(*target)),
                    type_id,
                    field_idx,
                    value: Box::new(self.rewrite_expr(*value)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Match { scrutinee, mut arms } => {
                let s = self.rewrite_expr(*scrutinee);
                for arm in &mut arms {
                    if let Some(g) = arm.guard.take() {
                        arm.guard = Some(self.rewrite_expr(g));
                    }
                    let b = std::mem::replace(
                        &mut arm.body,
                        TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::Unit),
                            ty: Type::Unit,
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        },
                    );
                    arm.body = self.rewrite_expr(b);
                }
                TypedExpr {
                    kind: TypedExprKind::Match { scrutinee: Box::new(s), arms },
                    ty: new_ty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            TypedExprKind::Try { body, err_id, err_name, err_ty, handler } => TypedExpr {
                kind: TypedExprKind::Try {
                    body: Box::new(self.rewrite_expr(*body)),
                    err_id,
                    err_name,
                    err_ty: self.rewrite_type(&err_ty),
                    handler: Box::new(self.rewrite_expr(*handler)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Raise(v) => TypedExpr {
                kind: TypedExprKind::Raise(Box::new(self.rewrite_expr(*v))),
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::WithDelimiter { body } => TypedExpr {
                kind: TypedExprKind::WithDelimiter { body: Box::new(self.rewrite_expr(*body)) },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::CallCC { func } => TypedExpr {
                kind: TypedExprKind::CallCC { func: Box::new(self.rewrite_expr(*func)) },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::WithExtent { enter, body, exit, protected } => TypedExpr {
                kind: TypedExprKind::WithExtent {
                    enter: Box::new(self.rewrite_expr(*enter)),
                    body: Box::new(self.rewrite_expr(*body)),
                    exit: Box::new(self.rewrite_expr(*exit)),
                    protected,
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::WithScratch { region, buf_id, buf_name, elem_ty, len, body } => TypedExpr {
                kind: TypedExprKind::WithScratch {
                    region,
                    buf_id,
                    buf_name,
                    elem_ty: self.rewrite_type(&elem_ty),
                    len: Box::new(self.rewrite_expr(*len)),
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => TypedExpr {
                kind: TypedExprKind::WithTaskScope {
                    scope_id,
                    scope_name,
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::TryCast { target_ty, value } => TypedExpr {
                kind: TypedExprKind::TryCast {
                    target_ty: self.rewrite_type(&target_ty),
                    value: Box::new(self.rewrite_expr(*value)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Expect { target_ty, value } => TypedExpr {
                kind: TypedExprKind::Expect {
                    target_ty: self.rewrite_type(&target_ty),
                    value: Box::new(self.rewrite_expr(*value)),
                },
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Lit(l) => TypedExpr {
                kind: TypedExprKind::Lit(l),
                ty: new_ty,
                effects: eff,
                is_tail,
                span,
                origin,
            },
        }
    }
}

fn flisp_str_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn win_quote_cmd_arg(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in s.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            '%' => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                out.push_str("\"^%\"");
                backslashes = 0;
            }
            c => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                out.push(c);
                backslashes = 0;
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

/// Lower standalone runtime reflection (`vau`, `operate`, `eval`, `Environment`, `Datum`,
/// `Syntax`, `Symbol`) across all 4 standalone targets using the full optimizing Rust compiler.
pub fn lower_standalone_reflection(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    target: TargetTriple,
    optimization: Optimization,
    search_paths: &[PathBuf],
    external_declarations: &[ImportDeclaration],
) -> Result<bool, String> {
    let mut sym_needed = false;
    let mut full_needed = false;
    for td in &module.type_defs {
        match td.kind.effective() {
            TypeDefKind::Record(r) => {
                for f in &r.fields {
                    scan_type_refl(&f.ty, &mut sym_needed, &mut full_needed);
                }
            }
            TypeDefKind::Sum(s) => {
                for v in &s.variants {
                    for f in &v.fields {
                        scan_type_refl(f, &mut sym_needed, &mut full_needed);
                    }
                }
            }
            TypeDefKind::Opaque { .. } => {}
        }
        if full_needed {
            break;
        }
    }
    if !full_needed {
        for decl in external_declarations {
            scan_type_refl(&decl.signature.ty, &mut sym_needed, &mut full_needed);
            if let Some(entry) = &decl.signature.entry {
                for p in &entry.params {
                    scan_type_refl(p, &mut sym_needed, &mut full_needed);
                }
                scan_type_refl(&entry.ret, &mut sym_needed, &mut full_needed);
            }
            if full_needed {
                break;
            }
        }
    }
    if !full_needed {
        for d in &module.defs {
            scan_type_refl(&d.ty, &mut sym_needed, &mut full_needed);
            scan_expr_refl(&d.init, &mut sym_needed, &mut full_needed);
            if full_needed {
                break;
            }
        }
    }
    if !sym_needed && !full_needed {
        return Ok(false);
    }

    let mut sources = SourceMap::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let refl_src = if full_needed {
        let target_str = match target {
            TargetTriple::LinuxX86_64 => "\"x86_64-linux\"",
            TargetTriple::WindowsX86_64 => "\"x86_64-windows\"",
            TargetTriple::LinuxAarch64 => "\"aarch64-linux\"",
            TargetTriple::Wasm32 => "\"wasm32\"",
        };
        let is_wasm = if target == TargetTriple::Wasm32 { "true" } else { "false" };
        let is_win = if target == TargetTriple::WindowsX86_64 { "true" } else { "false" };
        let embedded_flisp = std::env::var("FLISP_BIN")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .filter(|p| p.file_stem().and_then(|s| s.to_str()) == Some("flisp"))
                    .and_then(|p| p.to_str().map(str::to_owned))
            })
            .unwrap_or_default();
        let mut extra_win = String::new();
        let mut extra_posix = String::new();
        if optimization == Optimization::None {
            extra_win.push_str(" -O0");
            extra_posix.push_str(" -O0");
        }
        for sp in search_paths {
            let p_str = sp.to_string_lossy();
            extra_win.push_str(&format!(" -I {}", win_quote_cmd_arg(&p_str)));
            extra_posix.push_str(&format!(" -I '{}'", p_str.replace('\'', "'\\''")));
        }
        let pkg_tag = flisp_ir::wasm_worker_pkg_tag(syms.resolve(module.name));
        let wasm_host_cb_src = if target == TargetTriple::Wasm32 {
            r##"(defn __flisp_eval_host_cb ((idx I64)) I64 ! (Read Write Alloc Io Raise)
    (let* ((local-idx (bit-and idx 4294967295i64))
           (raw (__rt-wasm-host-arg))
           (vl (__decode_wasm_args raw))
           (c (match (cell-get __WASM_HOST_FNS)
                (HFNone (raise "EvalError: no active Wasm host callback table"))
                ((HFSome tbl) (buffer-ref tbl (as-usize local-idx)))))
           (_ (match (cell-get __WASM_ACTIVE_CELLS)
                (WCENone ())
                ((WCESome acells apath alast)
                  (let ((craw (try (file-read apath) (catch (_ Any) ""))))
                    (if (> (string-byte-len craw) 0usize)
                        (__apply_wasm_cells acells craw (cell-get alast))
                        ())))))
           (res-str (try (__enc_host_val ((__ReflCallable-call c) vl))
                      (catch (e Any)
                        (let ((em (__enc_host_val e)))
                          (if (string=? em "Q:") "E:S:RuntimeError" (string-concat "E:" em)))))))
      (match (cell-get __WASM_ACTIVE_CELLS)
        (WCENone ())
        ((WCESome acells apath alast)
          (let ((new-raw (__encode_wasm_cells_host acells)))
            (cell-set! alast new-raw)
            (file-write apath new-raw))))
      (__rt-wasm-host-ret res-str)
      0))"##
        } else {
            "(defn __flisp_eval_host_cb ((_ I64)) I64 ! (Read Write Alloc Io Raise) 0)"
        };
        REFLECT_RT_SOURCE
            .replace("__REFL_TARGET_PLACEHOLDER__", target_str)
            .replace("__REFL_IS_WASM_PLACEHOLDER__", is_wasm)
            .replace("__REFL_IS_WINDOWS_PLACEHOLDER__", is_win)
            .replace("__REFL_PKG_TAG_PLACEHOLDER__", &format!("{pkg_tag}i64"))
            .replace("__REFL_FLISP_BIN_PLACEHOLDER__", &flisp_str_literal(&embedded_flisp))
            .replace("__REFL_EXTRA_FLAGS_WIN_PLACEHOLDER__", &flisp_str_literal(&extra_win))
            .replace("__REFL_EXTRA_FLAGS_POSIX_PLACEHOLDER__", &flisp_str_literal(&extra_posix))
            .replace("__REFL_WASM_HOST_CB_PLACEHOLDER__", wasm_host_cb_src)
    } else {
        SYM_ONLY_RT_SOURCE.to_owned()
    };

    let mut expanded = load_and_expand_graph(
        "__flisp_refl_rt",
        None,
        &refl_src,
        &[],
        ExpandConfig { target, ..ExpandConfig::default() },
        &mut sources,
        syms,
        &mut origins,
        &mut diags,
    );
    if diags.has_errors() {
        return Err(format!(
            "internal error expanding standalone reflection runtime:\n{}",
            diags.render_all(&sources, Some(&origins), Some(syms))
        ));
    }
    // Every reflection runtime helper is direct-style (`! (Read Write Alloc Io Raise)`), keeping
    // the reflection ABI (`__ReflCallable`, `__ReflVau`, `__WASM_HOST_FNS`, `__flisp_eval_host_cb`)
    // 100% invariant across CPS/concurrency and non-CPS compilation units.
    let refl_direct_row = flisp_ir::EffectRowExpr {
        concrete: EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND),
        vars: Vec::new(),
    };
    for def in &mut expanded.module.defs {
        if let flisp_ir::CoreExprKind::Fn { effects, .. } = &mut def.init.kind {
            if effects.is_none() {
                *effects = Some(refl_direct_row.clone());
            }
        }
    }
    let mut rt_mono = TypeChecker::new().check_module(&expanded.module, syms, &mut diags).module;
    if !diags.has_errors() {
        monomorphize_module(&mut rt_mono, syms, &mut diags);
    }
    if diags.has_errors() {
        return Err(format!(
            "internal error typechecking standalone reflection runtime:\n{}",
            diags.render_all(&sources, Some(&origins), Some(syms))
        ));
    }

    let tid_off = module.type_defs.len() as u32;
    let mut used_bids = collect_used_bids(module);
    for decl in external_declarations {
        used_bids.insert(decl.id.0);
    }
    let mut next_compact = 1u32;
    let mut alloc_compact = |used: &mut HashSet<u32>| -> u32 {
        while !used.insert(next_compact) {
            next_compact += 1;
        }
        let id = next_compact;
        next_compact += 1;
        id
    };
    let mut bid_map: HashMap<u32, u32> = HashMap::new();
    for d in &rt_mono.defs {
        bid_map.entry(d.id.0).or_insert_with(|| alloc_compact(&mut used_bids));
        visit_expr_bids(&d.init, &mut |id| {
            bid_map.entry(id.0).or_insert_with(|| alloc_compact(&mut used_bids));
        });
    }

    let mut tids: HashMap<String, TypeId> = HashMap::new();
    for td in &mut rt_mono.type_defs {
        td.map_nominals(&mut |id| TypeId(id.0 + tid_off));
        tids.insert(syms.resolve(td.name).to_owned(), td.id);
    }
    let get_tid = |name: &str| tids.get(name).copied().ok_or_else(|| format!("missing {name} in reflection runtime"));
    let sym_tid = get_tid("__ReflSym")?;
    let (datum_tid, syntax_tid, slist_tid, vlist_tid, env_tid, vau_tid, callable_tid) = if full_needed {
        (
            get_tid("__ReflDatum")?,
            get_tid("__ReflSyntax")?,
            get_tid("__ReflSList")?,
            get_tid("__ReflValList")?,
            get_tid("__ReflEnv")?,
            get_tid("__ReflVau")?,
            get_tid("__ReflCallable")?,
        )
    } else {
        (sym_tid, sym_tid, sym_tid, sym_tid, sym_tid, sym_tid, sym_tid)
    };

    let mut helpers = HashMap::new();
    for d in &mut rt_mono.defs {
        if let Some(&m) = bid_map.get(&d.id.0) {
            d.id.0 = m;
        }
        remap_rt_type(&mut d.ty, tid_off);
        remap_rt_expr(&mut d.init, &bid_map, tid_off);
        let name = syms.resolve(d.name).to_owned();
        helpers.insert(name, HelperRef { id: d.id, sym: d.name, ty: d.ty.clone() });
    }
    let next_bid = used_bids.iter().copied().max().unwrap_or(0) + 1;

    let mut ctx = ReflCtx {
        syms,
        sym_tid,
        datum_tid,
        syntax_tid,
        slist_tid,
        vlist_tid,
        env_tid,
        vau_tid,
        callable_tid,
        helpers,
        next_bid,
    };

    for td in &mut module.type_defs {
        ctx.rewrite_typedef(td);
    }
    module.type_defs.extend(rt_mono.type_defs);

    let orig_defs = std::mem::take(&mut module.defs);
    let rt_def_count = rt_mono.defs.len();
    let mut new_defs: Vec<TypedDef> = Vec::with_capacity(rt_def_count + orig_defs.len());
    new_defs.extend(rt_mono.defs);

    for mut def in orig_defs {
        def.ty = ctx.rewrite_type(&def.ty);
        def.init = ctx.rewrite_expr(def.init);
        new_defs.push(def);
    }

    module.defs = new_defs;

    Ok(true)
}
