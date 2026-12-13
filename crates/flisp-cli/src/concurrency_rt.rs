//! Effect-directed M:1 cooperative fiber scheduler & structured concurrency runtime
//! for all standalone targets (WasmGC, Windows PE32+, Linux x86-64, Linux AArch64).
//!
//! When a monomorphized `TypedModule` uses `with-task-scope`, tasks, or channels, this pass
//! lazily splices a pure-Flisp cooperative scheduler built on `with-delimiter` + `call/cc`,
//! rewrites `Task`/`TaskScope`/`Channel` types and concurrency intrinsics into scheduler calls,
//! promotes `Effect::Suspend` to `Effect::Capture`, and hands the resulting module to
//! `flisp_opt::lower_continuations` for selective CPS compilation across all 4 targets.
//! Modules that do not use concurrency incur zero compile-time or runtime overhead.

use flisp_common::{
    DiagnosticBag, Effect, EffectRow, EffectSet, OriginTable, SourceMap, SymbolId, SymbolInterner,
    TargetTriple,
};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_ir::{
    BindingId, FloatWidth, FnArity, ImportDeclaration, IntWidth, Intrinsic, Type, TypeDef,
    TypeDefKind, TypeId, TypedDef, TypedExpr, TypedExprKind, TypedLiteral, TypedMatchArm,
    TypedModule, TypedParam, TypedPattern,
};
use flisp_opt::monomorphize_module;
use flisp_types::TypeChecker;
use std::collections::{HashMap, HashSet};

const CONC_RT_HEADER: &str = r#"
(module __flisp_conc_rt
  (export __ConcFiber __ConcScope __ConcChan
          __conc_run_main __conc_scope_run __conc_try_spawn __conc_fiber_join_raw
          __conc_fiber_state __conc_fiber_result
          __conc_spawn __conc_spawn_isolate __conc_scope_spawn
          __conc_await __conc_yield __conc_sleep_ms __conc_task_cancel __conc_check_cancelled
          __conc_scope_cancel __conc_scope_cancelled __conc_drain_exited_scopes
          __conc_enter_user_delim __conc_exit_user_delim __conc_check_user_callcc
          __conc_wrap_enter __conc_wrap_exit
          __conc_chan_new __conc_chan_send __conc_chan_recv __conc_chan_try_recv __conc_chan_close
"#;

const CONC_RT_WASM_EXPORTS: &str = r#"
          __WireBuf __WireReader
          __wb_new __wb_u8! __wb_u32! __wb_u64! __wb_str! __wb_any! __wb_iso_err! __wb_finish
          __wr_new __wr_u8! __wr_u32! __wr_u64! __wr_str! __wr_any! __wr_raise_iso_err __str_to_bigint
          __conc_wasm_spawn_isolate __conc_wasm_chan_new __conc_wasm_chan_from_id
          __conc_wasm_chan_cap __conc_wasm_chan_wid
          __conc_wasm_chan_send __conc_wasm_chan_recv __conc_wasm_chan_try_recv
"#;

const CONC_RT_BODY: &str = r#"  )

  (data __OptScope
    OSNone
    (OSSome __ConcScope))

  (data __OptCont
    OCNone
    (OCSome (Continuation Any) I64))

  (data __ScopeList
    ScLNil
    (ScLCons __ConcScope __ScopeList))

  (data __ContList
    CLNil
    (CLCons __ConcFiber (Continuation Any) I64 __ContList))

  (record __ContQueue
    (front __ContList)
    (back __ContList))

  (data __ContPop
    CPNone
    (CPSome __ConcFiber (Continuation Any) I64 __ContQueue))

  (data __SendList
    SLNil
    (SLCons __ConcFiber (Continuation Any) I64 Any __SendList))

  (record __SendQueue
    (front __SendList)
    (back __SendList))

  (data __SendPop
    SPNone
    (SPSome __ConcFiber (Continuation Any) I64 Any __SendQueue))

  (data __AnyList
    ALNil
    (ALCons Any __AnyList))

  (record __AnyQueue
    (front __AnyList)
    (back __AnyList))

  (data __AnyPop
    APNone
    (APSome Any __AnyQueue))

  (data __FiberList
    FLNil
    (FLCons __ConcFiber __FiberList))

  (data __ReadyItem
    (RIStart __ConcFiber (Fn () Any))
    (RIResume __ConcFiber (Continuation Any) Any))

  (data __ReadyList
    RLNil
    (RLCons __ReadyItem __ReadyList))

  (record __ReadyQueue
    (front __ReadyList)
    (back __ReadyList))

  (data __ReadyPop
    RPNone
    (RPSome __ReadyItem __ReadyQueue))

  (data __OptTramp
    OTNone
    (OTSome (Continuation Unit)))

  (data __IntList
    ILNil
    (ILCons I64 __IntList))

  (data __OptFiber
    OFNone
    (OFSome __ConcFiber))

  (record __ConcFiber
    (mut state I64)
    (mut result Any)
    (mut cancelled Bool)
    (mut try-isolated Bool)
    (mut scope __OptScope)
    (mut waiters __ContQueue)
    (mut blocked-k __OptCont)
    (mut os-handle I64)
    (mut wasm-handle I64)
    (mut wasm-decode (Fn ((Buffer U8)) Any ! (Alloc Read Write Raise)))
    (mut scope-depth I64)
    (mut delim-depths __IntList)
    (mut try-child __OptFiber)
    (mut try-parent __OptFiber)
    (mut owned-scope __OptScope)
    (mut joining Bool)
    (mut task-id I64)
    (mut wait-gen I64))

  (record __IsoRes
    (status I64)
    (val Any))

  (record __ConcScope
    (mut cancelled Bool)
    (mut closed Bool)
    (mut has-err Bool)
    (mut first-err Any)
    (mut children __FiberList)
    (mut sub-scopes __ScopeList)
    (mut parent __OptScope)
    (owner __ConcFiber))

  ;; Pointer-free immutable channel handle so closures capturing channels and channels sent
  ;; across channels deep-copy cleanly across isolates while sharing the off-heap native ring.
  (record __ConcChan
    (cap USize)
    (chan-ptr I64)
    (wasm-id I64))

  ;; Per-isolate local fiber state for a channel (never traversed by isolate export!).
  (record __LocalChan
    (key I64)
    (mut closed Bool)
    (mut len USize)
    (mut items __AnyQueue)
    (mut recv-waiters __ContQueue)
    (mut send-waiters __SendQueue)
    (mut wasm-recv-waiters USize))

  (data __LocalChanList
    LCLNil
    (LCLCons __LocalChan __LocalChanList))

  (defn __rq_empty () __ReadyQueue (make-__ReadyQueue RLNil RLNil))
  (defn __cq_empty () __ContQueue (make-__ContQueue CLNil CLNil))
  (defn __sq_empty () __SendQueue (make-__SendQueue SLNil SLNil))
  (defn __aq_empty () __AnyQueue (make-__AnyQueue ALNil ALNil))

  (record __LocalHandoff
    (payload (Buffer U8))
    (mut taken Bool))

  (def __FLISP_CONC_RT_INIT false)
  (def __NOOP_DECODE (fn ((_ (Buffer U8))) Any (box ())))
  (def __CANCEL_SENTINEL (box "Cancelled"))
  (def __RECHECK_SENTINEL (box "Recheck"))
  (def __SEND_ERR_SENTINEL (box "SendabilityError"))
  (def __SCHED_READY (cell (__rq_empty)))
  (def __SCHED_CURRENT (cell (make-__ConcFiber 0 (box ()) false false OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 1 0)))
  (def __SCHED_TRAMP (cell (the __OptTramp OTNone)))
  (def __SCHED_YIELDING (cell false))
  (def __SCHED_RESUMING (cell false))
  (def __SCHED_PROGRESS (cell 0))
  (def __OS_THREADS (cell 0))
  (def __PENDING_EXIT_SCOPES (cell (the __ScopeList ScLNil)))
  (def __USER_DELIM_DEPTH (cell 0))
  (def __LOCAL_CHANS (cell (the __LocalChanList LCLNil)))
  (def __NEXT_TASK_ID (cell 1))
  (def __WORKER_SCOPE (cell (the __OptScope OSNone)))

  (defn __alloc_task_id! () I64 ! (Read Write)
    (let ((id (+ (cell-get __NEXT_TASK_ID) 1)))
      (cell-set! __NEXT_TASK_ID id)
      id))

  (defn __park_gen! ((f __ConcFiber)) I64 ! (Read Write)
    (let ((g (+ (__ConcFiber-wait-gen f) 1)))
      (set-__ConcFiber-wait-gen! f g)
      g))

  (defn __claim_waiter! ((f __ConcFiber) (g I64)) Bool ! (Read Write Alloc)
    (if (and (= (__ConcFiber-state f) 0) (= (__ConcFiber-wait-gen f) g))
        (begin
          (set-__ConcFiber-wait-gen! f (+ g 1))
          (set-__ConcFiber-blocked-k! f OCNone)
          true)
        false))

  (defn __local_chan ((ch __ConcChan)) __LocalChan
    (let ((k (let ((p (__ConcChan-chan-ptr ch))) (if (!= p 0) p (__ConcChan-wasm-id ch)))))
      (loop ((xs (cell-get __LOCAL_CHANS)))
        (match xs
          (LCLNil
            (let ((lc (make-__LocalChan k false 0usize (__aq_empty) (__cq_empty) (__sq_empty) 0usize)))
              (cell-set! __LOCAL_CHANS (LCLCons lc (cell-get __LOCAL_CHANS)))
              lc))
          ((LCLCons h t)
            (if (= (__LocalChan-key h) k) h (recur t)))))))

  (defn __lcl_remove ((xs __LocalChanList) (k I64)) __LocalChanList ! (Alloc)
    (match xs
      (LCLNil LCLNil)
      ((LCLCons h t)
        (if (= (__LocalChan-key h) k)
            t
            (LCLCons h (__lcl_remove t k))))))

  (defn __prune_local_chan! ((k I64)) Unit ! (Read Write Alloc)
    (cell-set! __LOCAL_CHANS (__lcl_remove (cell-get __LOCAL_CHANS) k)))

  (defn __rl_rev ((xs __ReadyList)) __ReadyList
    (loop ((cur xs) (acc (the __ReadyList RLNil)))
      (match cur
        (RLNil acc)
        ((RLCons h t) (recur t (RLCons h acc))))))

  (defn __rq_push ((q __ReadyQueue) (item __ReadyItem)) __ReadyQueue ! (Alloc)
    (make-__ReadyQueue (__ReadyQueue-front q) (RLCons item (__ReadyQueue-back q))))

  (defn __rl_len ((xs __ReadyList)) I64
    (loop ((cur xs) (n 0))
      (match cur
        (RLNil n)
        ((RLCons _ t) (recur t (+ n 1))))))

  (defn __rq_len ((q __ReadyQueue)) I64
    (+ (__rl_len (__ReadyQueue-front q)) (__rl_len (__ReadyQueue-back q))))

  (defn __sched_mark_progress! () Unit
    (cell-set! __SCHED_PROGRESS (+ (cell-get __SCHED_PROGRESS) 1)))

  (defn __rq_is_empty ((q __ReadyQueue)) Bool
    (match (__ReadyQueue-front q)
      (RLNil (match (__ReadyQueue-back q) (RLNil true) (_ false)))
      (_ false)))

  (defn __rq_pop ((q __ReadyQueue)) __ReadyPop
    (match (__ReadyQueue-front q)
      ((RLCons h t) (RPSome h (make-__ReadyQueue t (__ReadyQueue-back q))))
      (RLNil
        (match (__rl_rev (__ReadyQueue-back q))
          (RLNil RPNone)
          ((RLCons h t) (RPSome h (make-__ReadyQueue t RLNil)))))))

  (defn __cl_rev ((xs __ContList)) __ContList
    (loop ((cur xs) (acc (the __ContList CLNil)))
      (match cur
        (CLNil acc)
        ((CLCons f k g t) (recur t (CLCons f k g acc))))))

  (defn __cq_push ((q __ContQueue) (f __ConcFiber) (k (Continuation Any)) (g I64)) __ContQueue
    (make-__ContQueue (__ContQueue-front q) (CLCons f k g (__ContQueue-back q))))

  (defn __cq_pop ((q __ContQueue)) __ContPop
    (match (__ContQueue-front q)
      ((CLCons f k g t) (CPSome f k g (make-__ContQueue t (__ContQueue-back q))))
      (CLNil
        (match (__cl_rev (__ContQueue-back q))
          (CLNil CPNone)
          ((CLCons f k g t) (CPSome f k g (make-__ContQueue t CLNil)))))))

  (defn __sl_rev ((xs __SendList)) __SendList
    (loop ((cur xs) (acc (the __SendList SLNil)))
      (match cur
        (SLNil acc)
        ((SLCons f k g v t) (recur t (SLCons f k g v acc))))))

  (defn __sq_push ((q __SendQueue) (f __ConcFiber) (k (Continuation Any)) (g I64) (v Any)) __SendQueue
    (make-__SendQueue (__SendQueue-front q) (SLCons f k g v (__SendQueue-back q))))

  (defn __sq_pop ((q __SendQueue)) __SendPop
    (match (__SendQueue-front q)
      ((SLCons f k g v t) (SPSome f k g v (make-__SendQueue t (__SendQueue-back q))))
      (SLNil
        (match (__sl_rev (__SendQueue-back q))
          (SLNil SPNone)
          ((SLCons f k g v t) (SPSome f k g v (make-__SendQueue t SLNil)))))))

  (defn __al_rev ((xs __AnyList)) __AnyList
    (loop ((cur xs) (acc (the __AnyList ALNil)))
      (match cur
        (ALNil acc)
        ((ALCons v t) (recur t (ALCons v acc))))))

  (defn __aq_push ((q __AnyQueue) (v Any)) __AnyQueue
    (make-__AnyQueue (__AnyQueue-front q) (ALCons v (__AnyQueue-back q))))

  (defn __aq_pop ((q __AnyQueue)) __AnyPop
    (match (__AnyQueue-front q)
      ((ALCons v t) (APSome v (make-__AnyQueue t (__AnyQueue-back q))))
      (ALNil
        (match (__al_rev (__AnyQueue-back q))
          (ALNil APNone)
          ((ALCons v t) (APSome v (make-__AnyQueue t ALNil)))))))

  (defn __enqueue_locked! ((item __ReadyItem)) Unit
    (cell-set! __SCHED_READY (__rq_push (cell-get __SCHED_READY) item)))

  (defn __enqueue! ((item __ReadyItem)) Unit ! (Read Write Alloc)
    (__rt-lock-acquire!)
    (cell-set! __SCHED_READY (__rq_push (cell-get __SCHED_READY) item))
    (__rt-lock-release!))

  (defn __conc_mark_susp_k! ((k (Continuation Any))) Unit ! (Read Write Raise)
    ())

  (defn __conc_set_task_id! ((_id I64)) Unit ! (Write)
    ())

  (defn __conc_is_ctrl_jump ((_e Any)) Bool ! (Alloc Read Write Raise)
    false)

  (defn __after_resume! () Unit ! (Read Write)
    (cell-set! __SCHED_RESUMING false)
    (__conc_set_task_id! (__ConcFiber-task-id (cell-get __SCHED_CURRENT))))

  (defn __jump_tramp! () Unit
    (match (cell-get __SCHED_TRAMP)
      ((OTSome tk)
        (cell-set! __SCHED_YIELDING true)
        (__conc_set_task_id! 0)
        (tk ()))
      (OTNone ())))

  (defn __scope_is_cancelled ((s __ConcScope)) Bool
    (loop ((cur s))
      (if (__ConcScope-cancelled cur)
          true
          (match (__ConcScope-parent cur)
            (OSNone false)
            ((OSSome p) (recur p))))))

  (defn __fiber_is_cancelled ((f __ConcFiber)) Bool
    (loop ((cur f))
      (if (__ConcFiber-cancelled cur)
          true
          (let ((sc-c (match (__ConcFiber-scope cur)
                        (OSNone false)
                        ((OSSome s) (__scope_is_cancelled s)))))
            (if sc-c
                true
                (match (__ConcFiber-try-parent cur)
                  (OFNone false)
                  ((OFSome p) (recur p))))))))

  (defn __wake_cancelled_fiber! ((f __ConcFiber)) Unit ! (Read Write Alloc)
    (let ((oh (__ConcFiber-os-handle f))
          (wh (__ConcFiber-wasm-handle f)))
      (if (!= oh 0) (__rt-thread-cancel oh) ())
      (if (!= wh 0) (__rt-thread-cancel wh) ()))
    (match (__ConcFiber-blocked-k f)
      (OCNone ())
      ((OCSome k g)
        (if (__claim_waiter! f g)
            (__enqueue! (RIResume f k __CANCEL_SENTINEL))
            ())))
    (match (__ConcFiber-try-child f)
      (OFNone ())
      ((OFSome tc)
        (if (= (__ConcFiber-state tc) 0)
            (begin
              (set-__ConcFiber-cancelled! tc true)
              (__wake_cancelled_fiber! tc))
            ())))
    (loop ((cur-sc (__ConcFiber-owned-scope f)))
      (match cur-sc
        (OSNone ())
        ((OSSome osc)
          (if (identical? (__ConcScope-owner osc) f)
              (begin
                (if (and (not (__ConcScope-closed osc)) (not (__ConcScope-cancelled osc)))
                    (__cancel_scope_tree! osc)
                    ())
                (recur (__ConcScope-parent osc)))
              ())))))

  (defn __cancel_scope_tree! ((s __ConcScope)) Unit ! (Read Write Alloc)
    (set-__ConcScope-cancelled! s true)
    (loop ((xs (__ConcScope-children s)))
      (match xs
        (FLNil ())
        ((FLCons f rest)
          (__wake_cancelled_fiber! f)
          (recur rest))))
    (loop ((ss (__ConcScope-sub-scopes s)))
      (match ss
        (ScLNil ())
        ((ScLCons sub rest)
          (__cancel_scope_tree! sub)
          (recur rest))))
    (if (not (__ConcScope-closed s))
        (__wake_cancelled_fiber! (__ConcScope-owner s))
        ()))

  (defn __wake_cl_list! ((xs __ContList)) Unit
    (loop ((cur xs))
      (match cur
        (CLNil ())
        ((CLCons f k g rest)
          (if (__claim_waiter! f g)
              (__enqueue! (RIResume f k (box ())))
              ())
          (recur rest)))))

  (defn __wake_waiters! ((q __ContQueue)) Unit
    (__wake_cl_list! (__ContQueue-front q))
    (__wake_cl_list! (__cl_rev (__ContQueue-back q))))

  (defn __detach_try_child! ((f __ConcFiber)) Unit
    (match (__ConcFiber-try-parent f)
      (OFNone ())
      ((OFSome p)
        (match (__ConcFiber-try-child p)
          (OFNone ())
          ((OFSome tc)
            (if (identical? tc f) (set-__ConcFiber-try-child! p OFNone) ()))))))

  (defn __fiber_done! ((f __ConcFiber) (res Any)) Unit
    (__sched_mark_progress!)
    (set-__ConcFiber-result! f res)
    (set-__ConcFiber-state! f 1)
    (set-__ConcFiber-blocked-k! f OCNone)
    (__detach_try_child! f)
    (let ((ws (__ConcFiber-waiters f)))
      (set-__ConcFiber-waiters! f (__cq_empty))
      (__wake_waiters! ws)))

  (defn __fiber_fail! ((f __ConcFiber) (err Any)) Unit
    (__sched_mark_progress!)
    (set-__ConcFiber-result! f err)
    (set-__ConcFiber-state! f 2)
    (set-__ConcFiber-blocked-k! f OCNone)
    (__detach_try_child! f)
    (if (and (not (__ConcFiber-try-isolated f)) (not (identical? err __CANCEL_SENTINEL)))
        (match (__ConcFiber-scope f)
          (OSNone ())
          ((OSSome s)
            (if (not (__ConcScope-has-err s))
                (begin
                  (set-__ConcScope-has-err! s true)
                  (set-__ConcScope-first-err! s err)
                  (__cancel_scope_tree! s))
                ())))
        ())
    (let ((ws (__ConcFiber-waiters f)))
      (set-__ConcFiber-waiters! f (__cq_empty))
      (__wake_waiters! ws)))

  (defn __cur_is_cancelled () Bool
    (if (__rt-is-worker-thread)
        (or (__rt-thread-is-cancelled)
            (or (match (cell-get __WORKER_SCOPE)
                  (OSNone false)
                  ((OSSome ws) (__scope_is_cancelled ws)))
                (and (__has_local_sched) (__fiber_is_cancelled (cell-get __SCHED_CURRENT)))))
        (and (__has_local_sched) (__fiber_is_cancelled (cell-get __SCHED_CURRENT)))))

  (defn __conc_check_cancelled () Unit
    (if (__cur_is_cancelled)
        (raise __CANCEL_SENTINEL)
        ()))

  (defn __conc_yield_raw () Unit
    (if (not (__has_local_sched))
        (sleep-ms 0u64)
        (begin
          (call/cc (fn ((k (Continuation Any)))
            (let ((cur (cell-get __SCHED_CURRENT)))
              (__conc_mark_susp_k! k)
              (__enqueue! (RIResume cur k (box ())))
              (__jump_tramp!)
              (box ()))))
          (__after_resume!))))

  (defn __conc_yield () Unit
    (__sched_mark_progress!)
    (if (not (__has_local_sched))
        (begin
          (__conc_check_cancelled)
          (sleep-ms 0u64)
          (__conc_check_cancelled))
        (begin
          (__conc_check_cancelled)
          (__conc_yield_raw)
          (__conc_check_cancelled))))

  (defn __conc_sleep_ms ((ms U64)) Unit
    (__conc_check_cancelled)
    (if (= ms 0u64)
        (if (and (__has_local_sched) (= (cell-get __USER_DELIM_DEPTH) 0))
            (__conc_yield)
            (begin (sleep-ms 0u64) (__conc_check_cancelled)))
        (let* ((start (clock-monotonic-ns))
               (dur-ns (if (> ms 18446744073709u64) 18446744073709551615u64 (* ms 1000000u64)))
               (deadline (if (> dur-ns (- 18446744073709551615u64 start))
                             18446744073709551615u64
                             (+ start dur-ns))))
          (loop ()
            (__conc_check_cancelled)
            (let ((now (clock-monotonic-ns)))
              (if (>= now deadline)
                  ()
                  (let* ((rem-ns (- deadline now))
                         (rem-ms (/ (+ rem-ns 999999u64) 1000000u64))
                         (chunk (if (> rem-ms 5u64) 5u64 rem-ms)))
                    (if (and (__has_local_sched)
                             (and (= (cell-get __USER_DELIM_DEPTH) 0)
                                  (not (__rq_is_empty (cell-get __SCHED_READY)))))
                        (__conc_yield)
                        (begin (sleep-ms chunk) (__conc_check_cancelled)))
                    (recur))))))))

  (defn __conc_spawn ((thunk (Fn () Any))) __ConcFiber
    (__sched_mark_progress!)
    (if (not (__has_local_sched))
        (__conc_spawn_isolate thunk)
        (let ((f (make-__ConcFiber 0 (box ()) false false OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false (__alloc_task_id!) 0)))
          (__enqueue! (RIStart f thunk))
          f)))

  (defn __scope_in_chain ((opt __OptScope) (target __ConcScope)) Bool
    (loop ((cur opt))
      (match cur
        (OSNone false)
        ((OSSome s)
          (if (identical? s target) true (recur (__ConcScope-parent s)))))))

  (defn __fiber_owns_or_in_scope ((f __ConcFiber) (s __ConcScope)) Bool
    (loop ((cur f))
      (if (identical? cur (__ConcScope-owner s))
          true
          (if (__scope_in_chain (__ConcFiber-scope cur) s)
              true
              (match (__ConcFiber-try-parent cur)
                (OFNone false)
                ((OFSome p) (recur p)))))))

  (defn __conc_spawn_isolate ((thunk (Fn () Any))) __ConcFiber
    (__sched_mark_progress!)
    (let* ((wrapped (fn () Any
                      (let ((r (try (box (make-__IsoRes 0 (thunk)))
                                 (catch (e Any)
                                   (if (identical? e __CANCEL_SENTINEL)
                                       (box (make-__IsoRes 2 (box ())))
                                       (box (make-__IsoRes 1 e)))))))
                        (__os_live_dec_and_notify!)
                        r)))
           (_ (__os_live_inc!))
           (has-sched (__has_local_sched))
           (saved-ws (cell-get __WORKER_SCOPE))
           (_ (cell-set! __WORKER_SCOPE OSNone))
           (saved-lc (if has-sched (cell-get __LOCAL_CHANS) LCLNil))
           (_ (if has-sched (cell-set! __LOCAL_CHANS LCLNil) ()))
           (saved-ps (if has-sched (cell-get __PENDING_EXIT_SCOPES) ScLNil))
           (_ (if has-sched (cell-set! __PENDING_EXIT_SCOPES ScLNil) ()))
           (h (__rt-thread-spawn wrapped))
           (_ (if has-sched (cell-set! __PENDING_EXIT_SCOPES saved-ps) ()))
           (_ (if has-sched (cell-set! __LOCAL_CHANS saved-lc) ()))
           (_ (cell-set! __WORKER_SCOPE saved-ws)))
      (if (= h -1)
          (begin
            (__os_live_dec_and_notify!)
            (raise "SendabilityError: cannot send non-sendable value across isolate boundary"))
          (if (!= h 0)
              (begin
                (__rt-lock-acquire!)
                (cell-set! __OS_THREADS (+ (cell-get __OS_THREADS) 1))
                (if has-sched (__wake_all_local_chans_locked!) ())
                (__rt-lock-release!)
                (make-__ConcFiber 0 (box wrapped) false false OSNone (__cq_empty) OCNone h 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false (__alloc_task_id!) 0))
              (begin
                (__os_live_dec_and_notify!)
                (if (__has_local_sched)
                    (__conc_spawn thunk)
                    (try
                      (make-__ConcFiber 1 (thunk) false false OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 0 0)
                      (catch (e Any)
                        (make-__ConcFiber 2 e false false OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 0 0)))))))))

  (defn __conc_try_spawn ((thunk (Fn () Any))) __ConcFiber
    (__sched_mark_progress!)
    (if (not (__has_local_sched))
        (try
          (make-__ConcFiber 1 (thunk) false true OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 0 0)
          (catch (e Any)
            (make-__ConcFiber 2 e false true OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 0 0)))
        (let* ((cur (cell-get __SCHED_CURRENT))
               (f (make-__ConcFiber 0 (box ()) (__fiber_is_cancelled cur) true
                    (__ConcFiber-scope cur) (__cq_empty) OCNone 0 0 __NOOP_DECODE
                    (__ConcFiber-scope-depth cur) (__ConcFiber-delim-depths cur)
                    OFNone (OFSome cur) OSNone false (__ConcFiber-task-id cur) 0)))
          (set-__ConcFiber-try-child! cur (OFSome f))
          (__enqueue! (RIStart f thunk))
          f)))

  (defn __conc_scope_spawn ((s __ConcScope) (thunk (Fn () Any))) __ConcFiber
    (__sched_mark_progress!)
    (if (__ConcScope-closed s)
        (raise "InactiveTaskScope: task scope has already closed")
        (if (not (__has_local_sched))
            (let ((f (__conc_spawn_isolate thunk)))
              (set-__ConcFiber-scope! f (OSSome s))
              (set-__ConcScope-children! s (FLCons f (__ConcScope-children s)))
              f)
            (if (not (__fiber_owns_or_in_scope (cell-get __SCHED_CURRENT) s))
                (raise "InactiveTaskScope: task scope accessed outside owning task")
                (let ((f (make-__ConcFiber 0 (box ()) false false (OSSome s) (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false (__alloc_task_id!) 0)))
                  (set-__ConcScope-children! s (FLCons f (__ConcScope-children s)))
                  (__enqueue! (RIStart f thunk))
                  f)))))

  (defn __conc_fiber_state ((f __ConcFiber)) I64
    (__ConcFiber-state f))

  (defn __conc_fiber_result ((f __ConcFiber)) Any
    (__ConcFiber-result f))

  (defn __conc_fiber_join_raw ((target __ConcFiber)) Unit
    (__fiber_join_raw! target))

  (data __JoinPoll JPPending (JPDone Any) (JPErr Any))

  (defn __native_join_cooperative! ((target __ConcFiber) (h I64) (rethrow Bool)) Any
    (loop ()
      (if (and rethrow (__cur_is_cancelled))
          (begin
            (set-__ConcFiber-joining! target false)
            (let ((ws (__ConcFiber-waiters target)))
              (set-__ConcFiber-waiters! target (__cq_empty))
              (__wake_waiters! ws))
            (raise __CANCEL_SENTINEL))
          ())
      (let* ((no-ready (or (not (__has_local_sched)) (__rq_is_empty (cell-get __SCHED_READY))))
             (arg (if no-ready (- 0 (+ h 1)) (- 0 h)))
             (step (try
                     (let ((raw (__rt-thread-join arg)))
                       (if (string=? (any-type-name raw) "Bool")
                           JPPending
                           (JPDone raw)))
                     (catch (e Any) (JPErr e)))))
        (match step
          (JPPending
            (if (and (__has_local_sched) (not (__rq_is_empty (cell-get __SCHED_READY))))
                (__conc_yield_raw)
                ())
            (recur))
          ((JPErr e)
            (set-__ConcFiber-os-handle! target 0)
            (set-__ConcFiber-joining! target false)
            (__rt-lock-acquire!)
            (cell-set! __OS_THREADS (- (cell-get __OS_THREADS) 1))
            (__rt-chan-notify!)
            (__rt-lock-release!)
            (__fiber_fail! target e)
            (if rethrow (raise e) (box ())))
          ((JPDone raw)
            (let ((r (expect __IsoRes raw)))
              (set-__ConcFiber-os-handle! target 0)
              (set-__ConcFiber-joining! target false)
              (__rt-lock-acquire!)
              (cell-set! __OS_THREADS (- (cell-get __OS_THREADS) 1))
              (__rt-chan-notify!)
              (__rt-lock-release!)
              (let ((st (__IsoRes-status r)))
                (if (= st 0)
                    (begin
                      (__fiber_done! target (__IsoRes-val r))
                      (__IsoRes-val r))
                    (let ((err (if (= st 2) __CANCEL_SENTINEL (__IsoRes-val r))))
                      (__fiber_fail! target err)
                      (if rethrow (raise err) (box ())))))))))))

  (defn __fiber_join_raw! ((target __ConcFiber)) Unit
    (loop ()
      (if (= (__ConcFiber-state target) 0)
          (let ((wh (__ConcFiber-wasm-handle target)))
            (if (and (!= wh 0) (not (__ConcFiber-joining target)))
                (begin
                  (set-__ConcFiber-joining! target true)
                  (try (let ((_ (__conc_wasm_await_handle target wh false))) ()) (catch (_ Any) ())))
                (let ((h (__ConcFiber-os-handle target)))
                  (if (and (!= h 0) (not (__ConcFiber-joining target)))
                      (begin
                        (set-__ConcFiber-joining! target true)
                        (try (let ((_ (__native_join_cooperative! target h false))) ()) (catch (_ Any) ())))
                      (begin
                        (call/cc (fn ((k (Continuation Any)))
                          (let* ((cur (cell-get __SCHED_CURRENT))
                                 (g (__park_gen! cur)))
                            (__conc_mark_susp_k! k)
                            (set-__ConcFiber-waiters! target (__cq_push (__ConcFiber-waiters target) cur k g))
                            (__jump_tramp!)
                            (box ()))))
                        (__after_resume!)
                        (recur))))))
          ())))

  (defn __conc_await ((target __ConcFiber)) Any
    (loop ()
      (__conc_check_cancelled)
      (let ((st (__ConcFiber-state target)))
        (if (= st 1)
            (__ConcFiber-result target)
            (if (= st 2)
                (raise (__ConcFiber-result target))
                (let ((wh (__ConcFiber-wasm-handle target)))
                  (if (and (!= wh 0) (not (__ConcFiber-joining target)))
                      (begin
                        (set-__ConcFiber-joining! target true)
                        (__conc_wasm_await_handle target wh true))
                      (let ((h (__ConcFiber-os-handle target)))
                        (if (and (!= h 0) (not (__ConcFiber-joining target)))
                            (begin
                              (set-__ConcFiber-joining! target true)
                              (__native_join_cooperative! target h true))
                            (begin
                              (call/cc (fn ((k (Continuation Any)))
                                (let* ((cur (cell-get __SCHED_CURRENT))
                                       (g (__park_gen! cur)))
                                  (__conc_mark_susp_k! k)
                                  (set-__ConcFiber-blocked-k! cur (OCSome k g))
                                  (set-__ConcFiber-waiters! target (__cq_push (__ConcFiber-waiters target) cur k g))
                                  (__jump_tramp!)
                                  (box ()))))
                              (__after_resume!)
                              (set-__ConcFiber-blocked-k! (cell-get __SCHED_CURRENT) OCNone)
                              (recur)))))))))))

  (defn __conc_task_cancel ((target __ConcFiber)) Unit
    (__sched_mark_progress!)
    (set-__ConcFiber-cancelled! target true)
    (__wake_cancelled_fiber! target))

  (defn __conc_scope_cancel ((s __ConcScope)) Unit
    (if (__ConcScope-closed s)
        (raise "InactiveTaskScope: task scope has already closed")
        (if (and (__has_local_sched) (not (__fiber_owns_or_in_scope (cell-get __SCHED_CURRENT) s)))
            (raise "InactiveTaskScope: task scope accessed outside owning task")
            (__cancel_scope_tree! s))))

  (defn __conc_scope_cancelled ((s __ConcScope)) Bool
    (__scope_is_cancelled s))

  (defn __join_all_children! ((s __ConcScope)) Unit
    (if (and (not (__ConcScope-cancelled s)) (__fiber_is_cancelled (__ConcScope-owner s)))
        (__cancel_scope_tree! s)
        ())
    (loop ()
      (let ((any-joined (loop ((xs (__ConcScope-children s)) (did false))
                          (match xs
                            (FLNil did)
                            ((FLCons f rest)
                              (if (= (__ConcFiber-state f) 0)
                                  (begin
                                    (__fiber_join_raw! f)
                                    (recur rest true))
                                  (recur rest did)))))))
        (if any-joined (recur) ()))))

  (defn __conc_enter_user_delim () Unit ! (Read Write Alloc)
    (if (__has_local_sched)
        (let ((cur (cell-get __SCHED_CURRENT)))
          (cell-set! __USER_DELIM_DEPTH (+ (cell-get __USER_DELIM_DEPTH) 1))
          (if (not (cell-get __SCHED_RESUMING))
              (set-__ConcFiber-delim-depths! cur (ILCons (__ConcFiber-scope-depth cur) (__ConcFiber-delim-depths cur)))
              ()))
        ()))

  (defn __conc_exit_user_delim () Unit ! (Read Write)
    (if (__has_local_sched)
        (let ((cur (cell-get __SCHED_CURRENT)))
          (cell-set! __USER_DELIM_DEPTH (- (cell-get __USER_DELIM_DEPTH) 1))
          (if (not (cell-get __SCHED_YIELDING))
              (match (__ConcFiber-delim-depths cur)
                (ILNil ())
                ((ILCons _ rest) (set-__ConcFiber-delim-depths! cur rest)))
              ()))
        ()))

  (defn __conc_check_user_callcc () Unit ! (Read Raise)
    (if (__has_local_sched)
        (let* ((cur (cell-get __SCHED_CURRENT))
               (sd (__ConcFiber-scope-depth cur))
               (dd (match (__ConcFiber-delim-depths cur)
                     (ILNil 0)
                     ((ILCons top _) top))))
          (if (> sd dd)
              (raise "ProtectedExtentCapture: cannot capture continuation across protected extent")
              ()))
        ()))

  (defn __conc_wrap_enter ((f (Fn () Unit ! (Read Write Alloc Io))) (prot Bool)) (Fn () Unit ! (Read Write Alloc Io)) ! (Alloc)
    (fn () Unit ! (Read Write Alloc Io)
      (if (not (cell-get __SCHED_RESUMING))
          (begin
            (if (and prot (__has_local_sched))
                (let ((cur (cell-get __SCHED_CURRENT)))
                  (set-__ConcFiber-scope-depth! cur (+ (__ConcFiber-scope-depth cur) 1)))
                ())
            (f))
          ())))

  (defn __conc_wrap_exit ((f (Fn () Unit ! (Read Write Alloc Io))) (prot Bool)) (Fn () Unit ! (Read Write Alloc Io)) ! (Alloc)
    (fn () Unit ! (Read Write Alloc Io)
      (if (not (cell-get __SCHED_YIELDING))
          (begin
            (if (and prot (__has_local_sched))
                (let ((cur (cell-get __SCHED_CURRENT)))
                  (set-__ConcFiber-scope-depth! cur (- (__ConcFiber-scope-depth cur) 1)))
                ())
            (f))
          ())))

  (defn __conc_drain_exited_scopes () Unit
    (if (and (__has_local_sched) (= (cell-get __USER_DELIM_DEPTH) 0))
        (loop ()
          (match (cell-get __PENDING_EXIT_SCOPES)
            (ScLNil ())
            ((ScLCons sc rest)
              (cell-set! __PENDING_EXIT_SCOPES rest)
              (__join_all_children! sc)
              (recur))))
        ()))

  (defn __scl_remove ((xs __ScopeList) (target __ConcScope)) __ScopeList ! (Alloc)
    (match xs
      (ScLNil ScLNil)
      ((ScLCons h t)
        (if (identical? h target)
            t
            (ScLCons h (__scl_remove t target))))))

  (defn __detach_scope_from_parent! ((sc __ConcScope)) Unit ! (Read Write Alloc)
    (match (__ConcScope-parent sc)
      (OSNone ())
      ((OSSome p)
        (set-__ConcScope-sub-scopes! p (__scl_remove (__ConcScope-sub-scopes p) sc)))))

  (defn __conc_scope_run ((body-fn (Fn (__ConcScope) Any))) Any
    (if (not (__has_local_sched))
        (let* ((prev-scope (cell-get __WORKER_SCOPE))
               (owner (make-__ConcFiber 0 (box ()) false false prev-scope (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 0 0))
               (sc (make-__ConcScope false false false (box ()) FLNil ScLNil prev-scope owner)))
          (match prev-scope
            (OSNone ())
            ((OSSome p) (set-__ConcScope-sub-scopes! p (ScLCons sc (__ConcScope-sub-scopes p)))))
          (cell-set! __WORKER_SCOPE (OSSome sc))
          (let ((r (try
                     (body-fn sc)
                     (catch (e Any)
                       (__cancel_scope_tree! sc)
                       (__join_all_children! sc)
                       (set-__ConcScope-closed! sc true)
                       (__detach_scope_from_parent! sc)
                       (cell-set! __WORKER_SCOPE prev-scope)
                       (if (and (identical? e __CANCEL_SENTINEL) (__ConcScope-has-err sc))
                           (raise (__ConcScope-first-err sc))
                           (raise e))))))
            (__join_all_children! sc)
            (set-__ConcScope-closed! sc true)
            (__detach_scope_from_parent! sc)
            (cell-set! __WORKER_SCOPE prev-scope)
            (if (__ConcScope-has-err sc)
                (raise (__ConcScope-first-err sc))
                r)))
        (let* ((cur (cell-get __SCHED_CURRENT))
               (prev-scope (__ConcFiber-scope cur))
               (prev-owned (__ConcFiber-owned-scope cur))
               (sc (make-__ConcScope false false false (box ()) FLNil ScLNil prev-scope cur))
               (completed (cell false)))
          (match prev-scope
            (OSNone ())
            ((OSSome p) (set-__ConcScope-sub-scopes! p (ScLCons sc (__ConcScope-sub-scopes p)))))
          (with-extent
            (fn () Unit
              (if (not (cell-get __SCHED_RESUMING))
                  (begin
                    (set-__ConcFiber-scope! cur (OSSome sc))
                    (set-__ConcFiber-owned-scope! cur (OSSome sc))
                    (set-__ConcFiber-scope-depth! cur (+ (__ConcFiber-scope-depth cur) 1)))
                  ()))
            (fn () Any
              (let ((r (try
                         (body-fn sc)
                         (catch (e Any)
                           (__cancel_scope_tree! sc)
                           (__join_all_children! sc)
                           (set-__ConcScope-closed! sc true)
                           (__detach_scope_from_parent! sc)
                           (set-__ConcFiber-scope! cur prev-scope)
                           (set-__ConcFiber-owned-scope! cur prev-owned)
                           (cell-set! completed true)
                           (if (and (identical? e __CANCEL_SENTINEL) (__ConcScope-has-err sc))
                               (raise (__ConcScope-first-err sc))
                               (raise e))))))
                (__join_all_children! sc)
                (set-__ConcScope-closed! sc true)
                (__detach_scope_from_parent! sc)
                (set-__ConcFiber-scope! cur prev-scope)
                (set-__ConcFiber-owned-scope! cur prev-owned)
                (cell-set! completed true)
                (if (__ConcScope-has-err sc)
                    (raise (__ConcScope-first-err sc))
                    r)))
            (fn () Unit
              (if (not (cell-get __SCHED_YIELDING))
                  (begin
                    (set-__ConcFiber-scope-depth! cur (- (__ConcFiber-scope-depth cur) 1))
                    (set-__ConcFiber-scope! cur prev-scope)
                    (set-__ConcFiber-owned-scope! cur prev-owned)
                    (if (not (cell-get completed))
                        (begin
                          (cell-set! completed true)
                          (__cancel_scope_tree! sc)
                          (set-__ConcScope-closed! sc true)
                          (__detach_scope_from_parent! sc)
                          (cell-set! __PENDING_EXIT_SCOPES (ScLCons sc (cell-get __PENDING_EXIT_SCOPES))))
                        ()))
                  ()))))))

  (defn __export_checked ((val Any)) I64
    (let ((h (__rt-isolate-export val)))
      (if (= h -1)
          (raise "SendabilityError: cannot send non-sendable value across isolate boundary")
          h)))

  (defn __export_checked_locked ((val Any)) I64
    (let ((h (__rt-isolate-export val)))
      (if (= h -1)
          (begin
            (__rt-lock-release!)
            (raise "SendabilityError: cannot send non-sendable value across isolate boundary"))
          h)))

  (defn __pop_live_recv_waiter! ((lc __LocalChan)) __ContPop
    (loop ()
      (match (__cq_pop (__LocalChan-recv-waiters lc))
        (CPNone CPNone)
        ((CPSome rf rk rg rest)
          (set-__LocalChan-recv-waiters! lc rest)
          (if (and (not (__fiber_is_cancelled rf)) (__claim_waiter! rf rg))
              (CPSome rf rk rg rest)
              (recur))))))

  (defn __pop_live_send_waiter! ((lc __LocalChan)) __SendPop
    (loop ()
      (match (__sq_pop (__LocalChan-send-waiters lc))
        (SPNone SPNone)
        ((SPSome sf sk sg sv rest)
          (set-__LocalChan-send-waiters! lc rest)
          (if (and (not (__fiber_is_cancelled sf)) (__claim_waiter! sf sg))
              (SPSome sf sk sg sv rest)
              (recur))))))

  (defn __promote_os_send_waiter! ((ch __ConcChan) (lc __LocalChan)) Unit
    (loop ()
      (match (__pop_live_send_waiter! lc)
        (SPNone ())
        ((SPSome sf sk _ sv _)
          (let ((sh (__rt-isolate-export sv)))
            (if (= sh -1)
                (begin
                  (__enqueue_locked! (RIResume sf sk __SEND_ERR_SENTINEL))
                  (recur))
                (begin
                  (let ((_ (__os_ring_push! ch sh))) ())
                  (__enqueue_locked! (RIResume sf sk (box ()))))))))))

  (defn __os_wait_rendezvous! ((ch __ConcChan) (my-seq I64) (can-yield Bool)) Unit
    (loop ((last-prog (cell-get __SCHED_PROGRESS)) (idle-yields 0))
      (__rt-lock-acquire!)
      (if (not (__os_ring_holds ch my-seq))
          (begin
            (__sched_mark_progress!)
            (__rt-lock-release!))
          (if (__os_is_closed ch)
              (let ((retracted (__os_ring_pop! ch)))
                (__rt-chan-notify!)
                (__rt-lock-release!)
                (let ((_ (__rt-isolate-import retracted)))
                  (raise "ChannelClosed")))
              (if (__cur_is_cancelled)
                  (let ((retracted (__os_ring_pop! ch)))
                    (__rt-chan-notify!)
                    (__rt-lock-release!)
                    (let ((_ (__rt-isolate-import retracted)))
                      (raise __CANCEL_SENTINEL)))
                  (let* ((cur-prog (cell-get __SCHED_PROGRESS))
                         (idle (if (!= cur-prog last-prog) 0 idle-yields))
                         (rq-n (if can-yield (__rq_len (cell-get __SCHED_READY)) 0)))
                    (if (and can-yield (> rq-n 0) (<= idle rq-n))
                        (begin
                          (__rt-lock-release!)
                          (__conc_yield_raw)
                          (recur cur-prog (+ idle 1)))
                        (if (and can-yield (not (__os_can_wake_main_locked)))
                            (let ((retracted (__os_ring_pop! ch)))
                              (__rt-chan-notify!)
                              (__rt-lock-release!)
                              (let ((_ (__rt-isolate-import retracted)))
                                (raise "Deadlock: no runnable fibers")))
                            (begin
                              (__rt-chan-unlock-wait!)
                              (recur (cell-get __SCHED_PROGRESS) 0))))))))))

  (defn __conc_chan_send ((ch __ConcChan) (val Any)) Unit
    (if (and (__rt-is-worker-thread) (__chan_has_os_ring ch))
        (let ((h (__export_checked val)))
          (loop ()
            (if (__cur_is_cancelled)
                (let ((_ (__rt-isolate-import h))) (raise __CANCEL_SENTINEL))
                ())
            (__rt-lock-acquire!)
            (if (__os_is_closed ch)
                (begin
                  (__rt-lock-release!)
                  (let ((_ (__rt-isolate-import h))) (raise "ChannelClosed")))
                (if (< (__os_len ch) (__os_rcap ch))
                    (let ((seq (__os_ring_push! ch h)))
                      (__rt-chan-notify!)
                      (__rt-lock-release!)
                      (if (= (__ConcChan-cap ch) 0usize)
                          (__os_wait_rendezvous! ch seq false)
                          ()))
                    (begin
                      (__rt-chan-unlock-wait!)
                      (recur))))))
        (let* ((_ (if (__chan_has_os_ring ch)
                      (let ((h (__export_checked val)))
                        (__rt-isolate-import h))
                      (box ())))
               (lc (__local_chan ch)))
          (loop ((last-prog (cell-get __SCHED_PROGRESS)) (idle-yields 0))
            (__conc_check_cancelled)
            (__rt-lock-acquire!)
            (if (or (__LocalChan-closed lc) (__os_is_closed ch))
                (begin (__rt-lock-release!) (raise "ChannelClosed"))
                (match (__pop_live_recv_waiter! lc)
                  ((CPSome rf rk _ _)
                    (__sched_mark_progress!)
                    (__enqueue_locked! (RIResume rf rk val))
                    (__rt-lock-release!)
                    (__conc_yield))
                  (CPNone
                    (let ((total (+ (__LocalChan-len lc) (__os_len ch)))
                          (cap (__ConcChan-cap ch)))
                      (if (< total cap)
                          (if (__chan_has_os_ring ch)
                              (let* ((h (__export_checked_locked val))
                                     (_ (__os_ring_push! ch h)))
                                (__sched_mark_progress!)
                                (__rt-chan-notify!)
                                (__rt-lock-release!))
                              (begin
                                (__sched_mark_progress!)
                                (set-__LocalChan-items! lc (__aq_push (__LocalChan-items lc) val))
                                (set-__LocalChan-len! lc (+ (__LocalChan-len lc) 1usize))
                                (__rt-lock-release!)))
                          (if (__os_can_wake_main_locked)
                              (if (and (= cap 0usize)
                                       (__chan_has_os_ring ch)
                                       (< (__os_len ch) (__os_rcap ch)))
                                  (let* ((h (__export_checked_locked val))
                                         (seq (__os_ring_push! ch h)))
                                    (__sched_mark_progress!)
                                    (__rt-chan-notify!)
                                    (__rt-lock-release!)
                                    (__os_wait_rendezvous! ch seq true))
                                  (let* ((cur-prog (cell-get __SCHED_PROGRESS))
                                         (idle (if (!= cur-prog last-prog) 0 idle-yields))
                                         (rq-n (__rq_len (cell-get __SCHED_READY))))
                                    (if (and (> rq-n 0) (<= idle rq-n))
                                        (begin
                                          (__rt-lock-release!)
                                          (__conc_yield_raw)
                                          (recur cur-prog (+ idle 1)))
                                        (begin
                                          (__rt-chan-unlock-wait!)
                                          (recur (cell-get __SCHED_PROGRESS) 0)))))
                              (let* ((locked (cell true))
                                     (res (try
                                            (call/cc (fn ((k (Continuation Any)))
                                              (let* ((cur (cell-get __SCHED_CURRENT))
                                                     (g (__park_gen! cur)))
                                                (__conc_mark_susp_k! k)
                                                (set-__ConcFiber-blocked-k! cur (OCSome k g))
                                                (set-__LocalChan-send-waiters! lc (__sq_push (__LocalChan-send-waiters lc) cur k g val))
                                                (cell-set! locked false)
                                                (__rt-lock-release!)
                                                (__jump_tramp!)
                                                (box ()))))
                                            (catch (e Any)
                                              (begin
                                                (if (cell-get locked)
                                                    (begin (cell-set! locked false) (__rt-lock-release!))
                                                    ())
                                                (raise e))))))
                                (__after_resume!)
                                (set-__ConcFiber-blocked-k! (cell-get __SCHED_CURRENT) OCNone)
                                (__conc_check_cancelled)
                                (if (identical? res __RECHECK_SENTINEL)
                                    (recur (cell-get __SCHED_PROGRESS) 0)
                                    (if (identical? res __SEND_ERR_SENTINEL)
                                        (raise "SendabilityError: cannot send non-sendable value across isolate boundary")
                                        (if (and (or (__LocalChan-closed lc) (__os_is_closed ch)) (identical? res __CANCEL_SENTINEL))
                                            (raise "ChannelClosed")
                                            ()))))))))))))))

  (defn __conc_chan_recv ((ch __ConcChan)) Any
    (if (and (__rt-is-worker-thread) (__chan_has_os_ring ch))
        (loop ()
          (__conc_check_cancelled)
          (__rt-lock-acquire!)
          (if (> (__os_len ch) 0usize)
              (let ((h (__os_ring_pop! ch)))
                (__rt-chan-notify!)
                (__rt-lock-release!)
                (__rt-isolate-import h))
              (if (__os_is_closed ch)
                  (begin (__rt-lock-release!) (raise "ChannelClosed"))
                  (begin
                    (__rt-chan-unlock-wait!)
                    (recur)))))
        (let ((lc (__local_chan ch)))
          (loop ((last-prog (cell-get __SCHED_PROGRESS)) (idle-yields 0))
            (__conc_check_cancelled)
            (__rt-lock-acquire!)
            (if (> (__os_len ch) 0usize)
                (let ((h (__os_ring_pop! ch)))
                  (__sched_mark_progress!)
                  (if (> (__ConcChan-cap ch) 0usize)
                      (__promote_os_send_waiter! ch lc)
                      ())
                  (__rt-chan-notify!)
                  (__rt-lock-release!)
                  (__rt-isolate-import h))
                (match (__aq_pop (__LocalChan-items lc))
                  ((APSome v rest)
                    (__sched_mark_progress!)
                    (set-__LocalChan-items! lc rest)
                    (set-__LocalChan-len! lc (- (__LocalChan-len lc) 1usize))
                    (match (__pop_live_send_waiter! lc)
                      (SPNone ())
                      ((SPSome sf sk _ sv _)
                        (set-__LocalChan-items! lc (__aq_push (__LocalChan-items lc) sv))
                        (set-__LocalChan-len! lc (+ (__LocalChan-len lc) 1usize))
                        (__enqueue_locked! (RIResume sf sk (box ())))))
                    (__rt-lock-release!)
                    v)
                  (APNone
                    (match (__pop_live_send_waiter! lc)
                      ((SPSome sf sk _ sv _)
                        (__sched_mark_progress!)
                        (__enqueue_locked! (RIResume sf sk (box ())))
                        (__rt-lock-release!)
                        sv)
                      (SPNone
                        (if (or (__LocalChan-closed lc) (__os_is_closed ch))
                            (begin (__rt-lock-release!) (raise "ChannelClosed"))
                            (if (__os_can_wake_main_locked)
                                (let* ((cur-prog (cell-get __SCHED_PROGRESS))
                                       (idle (if (!= cur-prog last-prog) 0 idle-yields))
                                       (rq-n (__rq_len (cell-get __SCHED_READY))))
                                  (if (and (> rq-n 0) (<= idle rq-n))
                                      (begin
                                        (__rt-lock-release!)
                                        (__conc_yield_raw)
                                        (recur cur-prog (+ idle 1)))
                                      (begin
                                        (__rt-chan-unlock-wait!)
                                        (recur (cell-get __SCHED_PROGRESS) 0))))
                                (let* ((locked (cell true))
                                       (got (try
                                              (call/cc (fn ((k (Continuation Any)))
                                                (let* ((cur (cell-get __SCHED_CURRENT))
                                                       (g (__park_gen! cur)))
                                                  (__conc_mark_susp_k! k)
                                                  (set-__ConcFiber-blocked-k! cur (OCSome k g))
                                                  (set-__LocalChan-recv-waiters! lc (__cq_push (__LocalChan-recv-waiters lc) cur k g))
                                                  (cell-set! locked false)
                                                  (__rt-lock-release!)
                                                  (__jump_tramp!)
                                                  (box ()))))
                                              (catch (e Any)
                                                (begin
                                                  (if (cell-get locked)
                                                      (begin (cell-set! locked false) (__rt-lock-release!))
                                                      ())
                                                  (raise e))))))
                                  (__after_resume!)
                                  (set-__ConcFiber-blocked-k! (cell-get __SCHED_CURRENT) OCNone)
                                  (__conc_check_cancelled)
                                  (if (identical? got __RECHECK_SENTINEL)
                                      (recur (cell-get __SCHED_PROGRESS) 0)
                                      (if (and (or (__LocalChan-closed lc) (__os_is_closed ch)) (identical? got __CANCEL_SENTINEL))
                                          (raise "ChannelClosed")
                                          got))))))))))))))

  (defn __conc_chan_try_recv ((ch __ConcChan)) Any
    (if (and (__rt-is-worker-thread) (__chan_has_os_ring ch))
        (begin
          (__rt-lock-acquire!)
          (if (> (__os_len ch) 0usize)
              (let ((h (__os_ring_pop! ch)))
                (__rt-chan-notify!)
                (__rt-lock-release!)
                (__rt-isolate-import h))
              (begin
                (__rt-lock-release!)
                (box ()))))
        (let ((lc (__local_chan ch)))
          (__rt-lock-acquire!)
          (if (> (__os_len ch) 0usize)
              (let ((h (__os_ring_pop! ch)))
                (__sched_mark_progress!)
                (if (> (__ConcChan-cap ch) 0usize)
                    (__promote_os_send_waiter! ch lc)
                    ())
                (__rt-chan-notify!)
                (__rt-lock-release!)
                (__rt-isolate-import h))
              (let ((res
                      (match (__aq_pop (__LocalChan-items lc))
                        ((APSome v rest)
                          (set-__LocalChan-items! lc rest)
                          (set-__LocalChan-len! lc (- (__LocalChan-len lc) 1usize))
                          (match (__pop_live_send_waiter! lc)
                            (SPNone ())
                            ((SPSome sf sk _ sv _)
                              (set-__LocalChan-items! lc (__aq_push (__LocalChan-items lc) sv))
                              (set-__LocalChan-len! lc (+ (__LocalChan-len lc) 1usize))
                              (__enqueue_locked! (RIResume sf sk (box ())))))
                          v)
                        (APNone
                          (match (__pop_live_send_waiter! lc)
                            ((SPSome sf sk _ sv _)
                              (__enqueue_locked! (RIResume sf sk (box ())))
                              sv)
                            (SPNone (box ())))))))
                (__rt-lock-release!)
                res)))))

  (defn __wake_closed_cl! ((xs __ContList)) Unit
    (loop ((cur xs))
      (match cur
        (CLNil ())
        ((CLCons f k g rest)
          (if (and (not (__fiber_is_cancelled f)) (__claim_waiter! f g))
              (__enqueue_locked! (RIResume f k __CANCEL_SENTINEL))
              ())
          (recur rest)))))

  (defn __wake_closed_recvs! ((q __ContQueue)) Unit
    (__wake_closed_cl! (__ContQueue-front q))
    (__wake_closed_cl! (__cl_rev (__ContQueue-back q))))

  (defn __wake_closed_sl! ((xs __SendList)) Unit
    (loop ((cur xs))
      (match cur
        (SLNil ())
        ((SLCons f k g _ rest)
          (if (and (not (__fiber_is_cancelled f)) (__claim_waiter! f g))
              (__enqueue_locked! (RIResume f k __CANCEL_SENTINEL))
              ())
          (recur rest)))))

  (defn __wake_closed_sends! ((q __SendQueue)) Unit
    (__wake_closed_sl! (__SendQueue-front q))
    (__wake_closed_sl! (__sl_rev (__SendQueue-back q))))

  (defn __wake_recheck_cl! ((xs __ContList)) Unit
    (loop ((cur xs))
      (match cur
        (CLNil ())
        ((CLCons f k g rest)
          (if (and (not (__fiber_is_cancelled f)) (__claim_waiter! f g))
              (__enqueue_locked! (RIResume f k __RECHECK_SENTINEL))
              ())
          (recur rest)))))

  (defn __wake_recheck_sl! ((xs __SendList)) Unit
    (loop ((cur xs))
      (match cur
        (SLNil ())
        ((SLCons f k g _ rest)
          (if (and (not (__fiber_is_cancelled f)) (__claim_waiter! f g))
              (__enqueue_locked! (RIResume f k __RECHECK_SENTINEL))
              ())
          (recur rest)))))

  ;; When an isolate starts while local fibers are already parked on __LocalChan queues,
  ;; wake them with __RECHECK_SENTINEL so they re-enter the cross-isolate wait/poll loop.
  (defn __wake_all_local_chans_locked! () Unit
    (loop ((xs (cell-get __LOCAL_CHANS)))
      (match xs
        (LCLNil ())
        ((LCLCons lc rest)
          (let ((rs (__LocalChan-recv-waiters lc))
                (ss (__LocalChan-send-waiters lc)))
            (set-__LocalChan-recv-waiters! lc (__cq_empty))
            (set-__LocalChan-send-waiters! lc (__sq_empty))
            (__wake_recheck_cl! (__ContQueue-front rs))
            (__wake_recheck_cl! (__cl_rev (__ContQueue-back rs)))
            (__wake_recheck_sl! (__SendQueue-front ss))
            (__wake_recheck_sl! (__sl_rev (__SendQueue-back ss))))
          (recur rest)))))

  (defn __conc_chan_close ((ch __ConcChan)) Unit
    (__sched_mark_progress!)
    (if (and (__rt-is-worker-thread) (__chan_has_os_ring ch))
        (begin
          (__rt-lock-acquire!)
          (__os_set_closed! ch)
          (__rt-chan-notify!)
          (__rt-lock-release!))
        (let ((lc (__local_chan ch))
              (wid (__ConcChan-wasm-id ch)))
          (__rt-lock-acquire!)
          (set-__LocalChan-closed! lc true)
          (if (__chan_has_os_ring ch) (__os_set_closed! ch) ())
          (let ((rs (__LocalChan-recv-waiters lc))
                (ss (__LocalChan-send-waiters lc)))
            (set-__LocalChan-recv-waiters! lc (__cq_empty))
            (set-__LocalChan-send-waiters! lc (__sq_empty))
            (__wake_closed_recvs! rs)
            (__wake_closed_sends! ss)
            (if (and (= (__LocalChan-len lc) 0usize)
                     (= (__LocalChan-wasm-recv-waiters lc) 0usize)
                     (or (__chan_has_os_ring ch) (!= wid 0)))
                (__prune_local_chan! (__LocalChan-key lc))
                ())
            (__rt-chan-notify!)
            (__rt-lock-release!)
            (if (!= wid 0) (__conc_wasm_chan_close_id wid) ())))))

  (defn __conc_run_main ((thunk (Fn () Any))) Any
    (with-delimiter
      (let ((main-fiber (make-__ConcFiber 0 (box ()) false false OSNone (__cq_empty) OCNone 0 0 __NOOP_DECODE 0 ILNil OFNone OFNone OSNone false 1 0))
            (deadlocked (cell false)))
        (__enqueue! (RIStart main-fiber thunk))
        (loop ()
          (let ((st (__ConcFiber-state main-fiber)))
            (if (= st 1)
                (__ConcFiber-result main-fiber)
                (if (= st 2)
                    (raise (__ConcFiber-result main-fiber))
                    (begin
                      (try
                        (begin
                          (call/cc (fn ((tk (Continuation Unit)))
                            (cell-set! __SCHED_TRAMP (OTSome tk))
                            (__rt-lock-acquire!)
                            (match (__rq_pop (cell-get __SCHED_READY))
                              (RPNone
                                (if (__os_can_wake_main_locked)
                                    (__rt-chan-unlock-wait!)
                                    (begin
                                      (cell-set! deadlocked true)
                                      (__rt-lock-release!))))
                              ((RPSome item rest)
                                (cell-set! __SCHED_READY rest)
                                (__rt-lock-release!)
                                (match item
                                  ((RIStart f fn0)
                                    (cell-set! __SCHED_CURRENT f)
                                    (__conc_set_task_id! (__ConcFiber-task-id f))
                                    (cell-set! __SCHED_RESUMING false)
                                    (let ((res (fn0)))
                                      (__conc_drain_exited_scopes)
                                      (__fiber_done! f res)
                                      (__jump_tramp!)))
                                  ((RIResume f k val)
                                    (cell-set! __SCHED_CURRENT f)
                                    (__conc_set_task_id! 0)
                                    (cell-set! __SCHED_RESUMING true)
                                    (k val)
                                    ()))))
                            ()))
                          (cell-set! __SCHED_YIELDING false)
                          (cell-set! __SCHED_RESUMING false))
                        (catch (e Any)
                          (cell-set! __SCHED_YIELDING false)
                          (cell-set! __SCHED_RESUMING false)
                          (let ((cur (cell-get __SCHED_CURRENT)))
                            (if (and (__conc_is_ctrl_jump e) (not (__ConcFiber-try-isolated cur)))
                                (__fiber_fail! cur (box "ContinuationError: target delimiter is not active on stack"))
                                (__fiber_fail! cur e)))))
                      (if (cell-get deadlocked)
                          (begin
                            (eprintln "Deadlock: no runnable fibers")
                            (raise "Deadlock: no runnable fibers"))
                          (recur))))))))))
"#;

const CONC_RT_NON_WASM_EXT: &str = r#"
  (defn __has_local_sched () Bool (not (__rt-is-worker-thread)))
  (defn __conc_wasm_await_handle ((_f __ConcFiber) (_h I64) (_rethrow Bool)) Any (box ()))
  (defn __conc_wasm_chan_close_id ((_id I64)) Unit ())

  (def __NEXT_LOCAL_CHAN_ID (cell 1))
  ;; Shared off-heap 24-byte control block inherited by address across isolates:
  ;; [0: os_live, 1: raw_slab_ptr, 2: raw_slab_rem]
  (def __OS_LIVE_PTR (cell 0))

  (defn __ensure_os_live_ptr () I64
    (let ((p (cell-get __OS_LIVE_PTR)))
      (if (> p 0)
          p
          (begin
            (__rt-lock-acquire!)
            (let ((p2 (cell-get __OS_LIVE_PTR)))
              (if (> p2 0)
                  (begin (__rt-lock-release!) p2)
                  (try
                    (let ((np (__rt-raw-alloc 24usize)))
                      (if (> np 0) (cell-set! __OS_LIVE_PTR np) ())
                      (__rt-lock-release!)
                      np)
                    (catch (e Any)
                      (begin
                        (__rt-lock-release!)
                        (raise e))))))))))

  (defn __os_live_inc! () Unit
    (let ((p (__ensure_os_live_ptr)))
      (if (> p 0)
          (begin
            (__rt-lock-acquire!)
            (__rt-raw-store! p 0usize (+ (__rt-raw-load p 0usize) 1))
            (__rt-lock-release!))
          ())))

  (defn __os_live_dec_and_notify! () Unit
    (let ((p (cell-get __OS_LIVE_PTR)))
      (if (> p 0)
          (begin
            (__rt-lock-acquire!)
            (let ((v (__rt-raw-load p 0usize)))
              (if (> v 0) (__rt-raw-store! p 0usize (- v 1)) ()))
            (__rt-chan-notify!)
            (__rt-lock-release!))
          ())))

  (defn __os_can_wake_main_locked () Bool
    (let ((p (cell-get __OS_LIVE_PTR)))
      (if (> p 0)
          (> (__rt-raw-load p 0usize) 0)
          (> (cell-get __OS_THREADS) 0))))

  (defn __alloc_chan_block ((need USize)) I64
    (if (<= need 4096usize)
        (let ((hdr (__ensure_os_live_ptr)))
          (if (> hdr 0)
              (begin
                (__rt-lock-acquire!)
                (let ((rem (__rt-raw-load hdr 2usize))
                      (need-i (as-i64 need)))
                  (if (>= rem need-i)
                      (let ((p (__rt-raw-load hdr 1usize)))
                        (__rt-raw-store! hdr 1usize (+ p need-i))
                        (__rt-raw-store! hdr 2usize (- rem need-i))
                        (__rt-lock-release!)
                        p)
                      (try
                        (let ((slab (__rt-raw-alloc 65536usize)))
                          (if (> slab 0)
                              (begin
                                (__rt-raw-store! hdr 1usize (+ slab need-i))
                                (__rt-raw-store! hdr 2usize (- 65536 need-i))
                                (__rt-lock-release!)
                                slab)
                              (begin
                                (__rt-lock-release!)
                                0)))
                        (catch (e Any)
                          (begin
                            (__rt-lock-release!)
                            (raise e)))))))
              (__rt-raw-alloc need)))
        (__rt-raw-alloc need)))

  ;; Off-GC-heap native shared channel storage (when __rt-raw-alloc returns > 0; on non-isolate Wasm32
  ;; __rt-raw-alloc returns 0 and each local channel receives a unique negative key for __LOCAL_CHANS):
  ;; [0:closed, 1:os_head, 2:os_tail, 3:os_len, 4:rend_seq, 5:head_seq, 6:rcap, 7..7+rcap:ring]
  (defn __conc_chan_new ((cap USize)) __ConcChan
    (if (> cap 16777216usize)
        (raise "AllocationError: channel capacity exceeds limit")
        (let* ((rcap (if (> cap 0usize) cap 1usize))
               (p (__alloc_chan_block (* (+ 7usize rcap) 8usize))))
          (if (> p 0)
              (begin
                (__rt-raw-store! p 6usize (as-i64 rcap))
                (make-__ConcChan cap p 0))
              (let ((id (- 0 (cell-get __NEXT_LOCAL_CHAN_ID))))
                (cell-set! __NEXT_LOCAL_CHAN_ID (+ (cell-get __NEXT_LOCAL_CHAN_ID) 1))
                (make-__ConcChan cap id 0))))))

  (defn __chan_has_os_ring ((ch __ConcChan)) Bool (> (__ConcChan-chan-ptr ch) 0))
  (defn __os_is_closed ((ch __ConcChan)) Bool
    (let ((p (__ConcChan-chan-ptr ch)))
      (if (> p 0) (!= (__rt-raw-load p 0usize) 0) false)))
  (defn __os_set_closed! ((ch __ConcChan)) Unit
    (let ((p (__ConcChan-chan-ptr ch)))
      (if (> p 0) (__rt-raw-store! p 0usize 1) ())))
  (defn __os_len ((ch __ConcChan)) USize
    (let ((p (__ConcChan-chan-ptr ch)))
      (if (> p 0) (as-usize (__rt-raw-load p 3usize)) 0usize)))
  (defn __os_rcap ((ch __ConcChan)) USize
    (let ((p (__ConcChan-chan-ptr ch)))
      (if (> p 0) (as-usize (__rt-raw-load p 6usize)) 0usize)))

  (defn __os_ring_push! ((ch __ConcChan) (h I64)) I64
    (let* ((p (__ConcChan-chan-ptr ch))
           (rcap (as-usize (__rt-raw-load p 6usize)))
           (tail (as-usize (__rt-raw-load p 2usize)))
           (len (as-usize (__rt-raw-load p 3usize)))
           (seq (+ (__rt-raw-load p 4usize) 1)))
      (__rt-raw-store! p (+ 7usize tail) h)
      (__rt-raw-store! p 2usize (as-i64 (% (+ tail 1usize) rcap)))
      (__rt-raw-store! p 3usize (as-i64 (+ len 1usize)))
      (__rt-raw-store! p 4usize seq)
      (if (= len 0usize) (__rt-raw-store! p 5usize seq) ())
      seq))

  (defn __os_ring_pop! ((ch __ConcChan)) I64
    (let* ((p (__ConcChan-chan-ptr ch))
           (rcap (as-usize (__rt-raw-load p 6usize)))
           (head (as-usize (__rt-raw-load p 1usize)))
           (len (as-usize (__rt-raw-load p 3usize)))
           (h (__rt-raw-load p (+ 7usize head))))
      (__rt-raw-store! p (+ 7usize head) 0)
      (__rt-raw-store! p 1usize (as-i64 (% (+ head 1usize) rcap)))
      (__rt-raw-store! p 3usize (as-i64 (- len 1usize)))
      (__rt-raw-store! p 5usize (+ (__rt-raw-load p 5usize) 1))
      h))

  (defn __os_ring_holds ((ch __ConcChan) (my-seq I64)) Bool
    (let ((p (__ConcChan-chan-ptr ch)))
      (and (> (__rt-raw-load p 3usize) 0) (= (__rt-raw-load p 5usize) my-seq))))
)
"#;

const CONC_RT_WASM_EXT: &str = r#"
  (record __WireBuf
    (mut data (Buffer U8))
    (mut len USize))

  (record __WireReader
    (data (Buffer U8))
    (mut pos USize))

  (defn __wb_new () __WireBuf
    (make-__WireBuf (make-zeroed-buffer 64usize) 0usize))

  (defn __wb_grow! ((wb __WireBuf) (need USize)) Unit
    (let* ((buf (__WireBuf-data wb))
           (cap (buffer-length buf)))
      (if (<= need cap)
          ()
          (let* ((ncap (loop ((c (if (= cap 0usize) 64usize cap)))
                         (if (>= c need)
                             c
                             (if (> c 1073741823usize) need (recur (* c 2usize))))))
                 (nbuf (make-zeroed-buffer ncap))
                 (cur (__WireBuf-len wb)))
            (loop ((i 0usize))
              (if (< i cur)
                  (begin (buffer-set! nbuf i (buffer-ref buf i)) (recur (+ i 1usize)))
                  ()))
            (set-__WireBuf-data! wb nbuf)))))

  (defn __wb_u8! ((wb __WireBuf) (b U8)) Unit
    (let ((pos (__WireBuf-len wb)))
      (__wb_grow! wb (+ pos 1usize))
      (buffer-set! (__WireBuf-data wb) pos b)
      (set-__WireBuf-len! wb (+ pos 1usize))))

  (defn __wb_u32! ((wb __WireBuf) (v U32)) Unit
    (__wb_u8! wb (as-u8 (bit-and v 255u32)))
    (__wb_u8! wb (as-u8 (bit-and (shr v 8u32) 255u32)))
    (__wb_u8! wb (as-u8 (bit-and (shr v 16u32) 255u32)))
    (__wb_u8! wb (as-u8 (bit-and (shr v 24u32) 255u32))))

  (defn __wb_u64! ((wb __WireBuf) (v U64)) Unit
    (__wb_u32! wb (as-u32 (bit-and v 4294967295u64)))
    (__wb_u32! wb (as-u32 (shr v 32u32))))

  (defn __wb_str! ((wb __WireBuf) (s String)) Unit
    (let ((n (string-byte-len s)))
      (__wb_u32! wb (as-u32 n))
      (let ((base (__WireBuf-len wb)))
        (__wb_grow! wb (+ base n))
        (let ((buf (__WireBuf-data wb)))
          (loop ((i 0usize))
            (if (< i n)
                (begin (buffer-set! buf (+ base i) (string-byte-at s i)) (recur (+ i 1usize)))
                ()))
          (set-__WireBuf-len! wb (+ base n))))))

  (defn __wb_finish ((wb __WireBuf)) (Buffer U8)
    (let* ((n (__WireBuf-len wb))
           (src (__WireBuf-data wb))
           (out (make-zeroed-buffer n)))
      (loop ((i 0usize))
        (if (< i n)
            (begin (buffer-set! out i (buffer-ref src i)) (recur (+ i 1usize)))
            ()))
      out))

  (defn __wr_new ((b (Buffer U8)) (start USize)) __WireReader
    (make-__WireReader b start))

  (defn __wr_u8! ((wr __WireReader)) U8
    (let ((p (__WireReader-pos wr)))
      (set-__WireReader-pos! wr (+ p 1usize))
      (buffer-ref (__WireReader-data wr) p)))

  (defn __wr_u32! ((wr __WireReader)) U32
    (let* ((b0 (as-u32 (__wr_u8! wr)))
           (b1 (as-u32 (__wr_u8! wr)))
           (b2 (as-u32 (__wr_u8! wr)))
           (b3 (as-u32 (__wr_u8! wr))))
      (bit-or b0 (bit-or (shl b1 8u32) (bit-or (shl b2 16u32) (shl b3 24u32))))))

  (defn __wr_u64! ((wr __WireReader)) U64
    (let* ((lo (as-u64 (__wr_u32! wr)))
           (hi (as-u64 (__wr_u32! wr))))
      (bit-or lo (shl hi 32u32))))

  (defn __wr_str! ((wr __WireReader)) String
    (let* ((n (as-usize (__wr_u32! wr)))
           (p (__WireReader-pos wr))
           (src (__WireReader-data wr))
           (tmp (make-zeroed-buffer n)))
      (loop ((i 0usize))
        (if (< i n)
            (begin (buffer-set! tmp i (buffer-ref src (+ p i))) (recur (+ i 1usize)))
            ()))
      (set-__WireReader-pos! wr (+ p n))
      (bytes->string tmp)))

  (defn __str_to_bigint ((s String)) BigInt
    (let* ((n (string-byte-len s))
           (neg (and (> n 0usize) (= (string-byte-at s 0usize) 45u8)))
           (start (if neg 1usize 0usize))
           (ten (i64->bigint 10i64))
           (mag (loop ((i start) (acc (i64->bigint 0i64)))
                  (if (< i n)
                      (let ((d (as-i64 (- (string-byte-at s i) 48u8))))
                        (recur (+ i 1usize) (+ (* acc ten) (i64->bigint d))))
                      acc))))
      (if neg (- (i64->bigint 0i64) mag) mag)))

  (defn __wb_any! ((wb __WireBuf) (v Any)) Unit
    (try (let ((x (expect String v))) (__wb_u8! wb 6u8) (__wb_str! wb x))
      (catch (_ Any)
        (try (let ((x (expect I64 v))) (__wb_u8! wb 1u8) (__wb_u64! wb (as-u64 x)))
          (catch (_ Any)
            (try (let ((x (expect Bool v))) (__wb_u8! wb 4u8) (__wb_u8! wb (if x 1u8 0u8)))
              (catch (_ Any)
                (try (let ((x (expect F64 v))) (__wb_u8! wb 3u8) (__wb_u64! wb (bitcast-f64-u64 x)))
                  (catch (_ Any)
                    (try (let ((x (expect U64 v))) (__wb_u8! wb 2u8) (__wb_u64! wb x))
                      (catch (_ Any)
                        (try (let ((x (expect Char v))) (__wb_u8! wb 5u8) (__wb_u32! wb (char->u32 x)))
                          (catch (_ Any)
                            (try (let ((x (expect I32 v))) (__wb_u8! wb 7u8) (__wb_u32! wb (as-u32 x)))
                              (catch (_ Any)
                                (try (let ((x (expect U32 v))) (__wb_u8! wb 8u8) (__wb_u32! wb x))
                                  (catch (_ Any)
                                    (try (let ((x (expect U8 v))) (__wb_u8! wb 9u8) (__wb_u8! wb x))
                                      (catch (_ Any)
                                        (try (let ((x (expect USize v))) (__wb_u8! wb 10u8) (__wb_u64! wb (as-u64 x)))
                                          (catch (_ Any)
                                            (try (let ((x (expect F32 v))) (__wb_u8! wb 11u8) (__wb_u32! wb (bitcast-f32-u32 x)))
                                              (catch (_ Any)
                                                (try (let ((x (expect __ConcChan v)))
                                                       (if (= (__ConcChan-wasm-id x) 0)
                                                           (raise "SendabilityError: local-only channel cannot cross Wasm isolate boundary")
                                                           (begin
                                                             (__wb_u8! wb 12u8)
                                                             (__wb_u64! wb (as-u64 (__ConcChan-cap x)))
                                                             (__wb_u64! wb (as-u64 (__ConcChan-wasm-id x))))))
                                                  (catch (_ Any)
                                                    (try (let ((x (expect BigInt v)))
                                                           (__wb_u8! wb 13u8)
                                                           (__wb_str! wb (bigint->string x)))
                                                      (catch (_ Any)
                                                        (try (let ((x (expect I8 v))) (__wb_u8! wb 14u8) (__wb_u8! wb (as-u8 x)))
                                                          (catch (_ Any)
                                                            (try (let ((x (expect I16 v))) (__wb_u8! wb 15u8) (__wb_u32! wb (as-u32 x)))
                                                              (catch (_ Any)
                                                                (try (let ((x (expect U16 v))) (__wb_u8! wb 16u8) (__wb_u32! wb (as-u32 x)))
                                                                  (catch (_ Any)
                                                                    (try (let ((x (expect ISize v))) (__wb_u8! wb 17u8) (__wb_u64! wb (as-u64 x)))
                                                                      (catch (_ Any)
                                                                        (try (let ((_ (expect Unit v))) (__wb_u8! wb 0u8))
                                                                          (catch (_ Any)
                                                                            (raise "SendabilityError: unsupported Any payload across Wasm isolate boundary"))))))))))))))))))))))))))))))))))))))

  (defn __wr_any! ((wr __WireReader)) Any
    (let ((tag (__wr_u8! wr)))
      (if (= tag 6u8) (box (__wr_str! wr))
          (if (= tag 1u8) (box (as-i64 (__wr_u64! wr)))
              (if (= tag 4u8) (box (!= (__wr_u8! wr) 0u8))
                  (if (= tag 3u8) (box (bitcast-u64-f64 (__wr_u64! wr)))
                      (if (= tag 2u8) (box (__wr_u64! wr))
                          (if (= tag 5u8) (box (u32->char (__wr_u32! wr)))
                              (if (= tag 7u8) (box (as-i32 (__wr_u32! wr)))
                                  (if (= tag 8u8) (box (__wr_u32! wr))
                                      (if (= tag 9u8) (box (__wr_u8! wr))
                                          (if (= tag 10u8) (box (as-usize (__wr_u64! wr)))
                                              (if (= tag 11u8) (box (bitcast-u32-f32 (__wr_u32! wr)))
                                                  (if (= tag 12u8)
                                                      (let* ((cap (as-usize (__wr_u64! wr)))
                                                             (wid (as-i64 (__wr_u64! wr))))
                                                        (box (__conc_wasm_chan_from_id cap wid)))
                                                      (if (= tag 13u8)
                                                          (box (__str_to_bigint (__wr_str! wr)))
                                                          (if (= tag 14u8) (box (as-i8 (__wr_u8! wr)))
                                                              (if (= tag 15u8) (box (as-i16 (__wr_u32! wr)))
                                                                  (if (= tag 16u8) (box (as-u16 (__wr_u32! wr)))
                                                                      (if (= tag 17u8) (box (as-isize (__wr_u64! wr)))
                                                                          (if (= tag 0u8)
                                                                              (box ())
                                                                              (raise "SendabilityError: corrupt Any wire tag")))))))))))))))))))))

  (def __NEXT_LOCAL_CHAN_ID (cell 1))

  (defn __conc_chan_new ((cap USize)) __ConcChan
    (let ((id (- 0 (cell-get __NEXT_LOCAL_CHAN_ID))))
      (cell-set! __NEXT_LOCAL_CHAN_ID (+ (cell-get __NEXT_LOCAL_CHAN_ID) 1))
      (make-__ConcChan cap id 0)))

  (defn __chan_has_os_ring ((_ch __ConcChan)) Bool false)
  (defn __os_is_closed ((_ch __ConcChan)) Bool false)
  (defn __os_set_closed! ((_ch __ConcChan)) Unit ())
  (defn __os_len ((_ch __ConcChan)) USize 0usize)
  (defn __os_rcap ((_ch __ConcChan)) USize 0usize)
  (defn __os_ring_push! ((_ch __ConcChan) (_h I64)) I64 0)
  (defn __os_ring_pop! ((_ch __ConcChan)) I64 0)
  (defn __os_ring_holds ((_ch __ConcChan) (_my-seq I64)) Bool false)

  (defn __conc_wasm_chan_cap ((ch __ConcChan)) USize
    (__ConcChan-cap ch))

  (defn __conc_wasm_chan_wid ((ch __ConcChan)) I64
    (__ConcChan-wasm-id ch))

  (defn __conc_wasm_chan_new ((cap USize)) __ConcChan
    (let ((wid (__rt-wasm-chan-new cap)))
      (make-__ConcChan cap 0 wid)))

  (defn __conc_wasm_chan_from_id ((cap USize) (wid I64)) __ConcChan
    (make-__ConcChan cap 0 wid))

  (defn __conc_wasm_chan_close_id ((wid I64)) Unit
    (__rt-wasm-chan-close wid))

  (defn __has_local_sched () Bool true)
  (defn __os_live_inc! () Unit ())
  (defn __os_live_dec_and_notify! () Unit ())
  (defn __os_can_wake_main_locked () Bool false)

  (defn __wasm_wrap_item ((payload (Buffer U8))) (Buffer U8)
    (let* ((n (buffer-length payload))
           (out (make-zeroed-buffer (+ n 1usize))))
      (buffer-set! out 0usize 1u8)
      (loop ((i 0usize))
        (if (< i n)
            (begin (buffer-set! out (+ i 1usize) (buffer-ref payload i)) (recur (+ i 1usize)))
            out))))

  (defn __conc_wasm_chan_send ((ch __ConcChan) (payload (Buffer U8))) Unit
    (let ((wid (__ConcChan-wasm-id ch))
          (lc (__local_chan ch)))
      (loop ()
        (__conc_check_cancelled)
        (if (__LocalChan-closed lc)
            (raise "ChannelClosed")
            (match (__pop_live_recv_waiter! lc)
              ((CPSome rf rk _ _)
                (__enqueue! (RIResume rf rk (box (__wasm_wrap_item payload))))
                (__conc_yield))
              (CPNone
                (let ((no-ready (__rq_is_empty (cell-get __SCHED_READY)))
                      (local-only (and (= (cell-get __OS_THREADS) 0) (not (__rt-is-worker-thread)))))
                  (if (and (__rt-is-worker-thread) no-ready)
                      (let ((st (__rt-wasm-chan-send (bit-or (shl wid 1u32) 1) payload)))
                        (if (= st 4)
                            (raise __CANCEL_SENTINEL)
                            (if (= st 2)
                                (begin (set-__LocalChan-closed! lc true) (raise "ChannelClosed"))
                                ())))
                      (let ((st (__rt-wasm-chan-send (shl wid 1u32) payload)))
                        (if (= st 0) ()
                            (if (= st 4)
                                (raise __CANCEL_SENTINEL)
                                (if (= st 2)
                                    (begin (set-__LocalChan-closed! lc true) (raise "ChannelClosed"))
                                (if (and (= (__ConcChan-cap ch) 0usize)
                                         (not no-ready)
                                         (> (__LocalChan-wasm-recv-waiters lc) 0usize)
                                         (= (__LocalChan-len lc) 0usize))
                                    (let ((h (make-__LocalHandoff payload false)))
                                      (set-__LocalChan-items! lc (__aq_push (__LocalChan-items lc) (box h)))
                                      (set-__LocalChan-len! lc 1usize)
                                      (let ((handed
                                              (loop ()
                                                (if (__LocalHandoff-taken h)
                                                    true
                                                    (let ((is-closed (__LocalChan-closed lc))
                                                          (is-cancelled (__fiber_is_cancelled (cell-get __SCHED_CURRENT)))
                                                          (no-local-rx (= (__LocalChan-wasm-recv-waiters lc) 0usize)))
                                                      (if (or is-closed is-cancelled no-local-rx)
                                                          (begin
                                                            (match (__aq_pop (__LocalChan-items lc))
                                                              (APNone ())
                                                              ((APSome top rest)
                                                                (if (identical? (expect __LocalHandoff top) h)
                                                                    (begin
                                                                      (set-__LocalChan-items! lc rest)
                                                                      (set-__LocalChan-len! lc (- (__LocalChan-len lc) 1usize)))
                                                                    ())))
                                                            (if (__LocalHandoff-taken h)
                                                                true
                                                                (if is-closed
                                                                    (raise "ChannelClosed")
                                                                    (if is-cancelled
                                                                        (raise __CANCEL_SENTINEL)
                                                                        false))))
                                                          (begin (__conc_yield_raw) (recur))))))))
                                        (if handed () (recur))))
                                    (if (or local-only (= st 3))
                                        (let ((res (call/cc (fn ((k (Continuation Any)))
                                                     (let* ((cur (cell-get __SCHED_CURRENT))
                                                            (g (__park_gen! cur)))
                                                       (__conc_mark_susp_k! k)
                                                       (set-__ConcFiber-blocked-k! cur (OCSome k g))
                                                       (set-__LocalChan-send-waiters! lc
                                                         (__sq_push (__LocalChan-send-waiters lc) cur k g (box payload)))
                                                       (__jump_tramp!)
                                                       (box ()))))))
                                          (__after_resume!)
                                          (set-__ConcFiber-blocked-k! (cell-get __SCHED_CURRENT) OCNone)
                                          (__conc_check_cancelled)
                                          (if (identical? res __RECHECK_SENTINEL)
                                              (recur)
                                              (if (and (__LocalChan-closed lc) (identical? res __CANCEL_SENTINEL))
                                                  (raise "ChannelClosed")
                                                  ())))
                                        (begin
                                          (if no-ready
                                              (sleep-ms 1u64)
                                              (__conc_yield))
                                          (recur))))))))))))))))

  (defn __wasm_promote_send_waiter! ((ch __ConcChan) (lc __LocalChan)) Unit
    (if (> (__ConcChan-cap ch) 0usize)
        (match (__pop_live_send_waiter! lc)
          (SPNone ())
          ((SPSome sf sk _ sv _)
            (let ((st (__rt-wasm-chan-send (shl (__ConcChan-wasm-id ch) 1u32) (expect (Buffer U8) sv))))
              (if (= st 0)
                  (__enqueue! (RIResume sf sk (box ())))
                  (if (= st 2)
                      (begin
                        (set-__LocalChan-closed! lc true)
                        (__enqueue! (RIResume sf sk __CANCEL_SENTINEL)))
                      (__enqueue! (RIResume sf sk __RECHECK_SENTINEL)))))))
        ()))

  (defn __conc_wasm_chan_recv ((ch __ConcChan)) (Buffer U8)
    (let ((wid (__ConcChan-wasm-id ch))
          (lc (__local_chan ch)))
      (loop ()
        (__conc_check_cancelled)
        (match (__aq_pop (__LocalChan-items lc))
          ((APSome v rest)
            (set-__LocalChan-items! lc rest)
            (set-__LocalChan-len! lc (- (__LocalChan-len lc) 1usize))
            (let ((h (expect __LocalHandoff v)))
              (set-__LocalHandoff-taken! h true)
              (__wasm_wrap_item (__LocalHandoff-payload h))))
          (APNone
            (let ((no-ready (__rq_is_empty (cell-get __SCHED_READY)))
                  (local-only (and (= (cell-get __OS_THREADS) 0) (not (__rt-is-worker-thread)))))
              (if (and (__rt-is-worker-thread) no-ready)
                  (let* ((raw (__rt-wasm-chan-recv (bit-or (shl wid 2u32) 1)))
                         (tag (buffer-ref raw 0usize)))
                    (if (= tag 4u8)
                        (raise __CANCEL_SENTINEL)
                        (if (= tag 2u8)
                            (raise "ChannelClosed")
                            raw)))
                  (let* ((raw0 (__rt-wasm-chan-recv (shl wid 2u32)))
                         (tag0 (buffer-ref raw0 0usize)))
                    (if (= tag0 1u8)
                        (begin
                          (__wasm_promote_send_waiter! ch lc)
                          raw0)
                        (if (= tag0 4u8)
                            (raise __CANCEL_SENTINEL)
                            (if (= tag0 2u8)
                                (raise "ChannelClosed")
                            (match (__pop_live_send_waiter! lc)
                              ((SPSome sf sk _ sv _)
                                (__enqueue! (RIResume sf sk (box ())))
                                (__wasm_wrap_item (expect (Buffer U8) sv)))
                              (SPNone
                                (if (or local-only (= tag0 3u8))
                                    (if (__LocalChan-closed lc)
                                        (raise "ChannelClosed")
                                        (let ((got (call/cc (fn ((k (Continuation Any)))
                                                     (let* ((cur (cell-get __SCHED_CURRENT))
                                                            (g (__park_gen! cur)))
                                                       (__conc_mark_susp_k! k)
                                                       (set-__ConcFiber-blocked-k! cur (OCSome k g))
                                                       (set-__LocalChan-recv-waiters! lc (__cq_push (__LocalChan-recv-waiters lc) cur k g))
                                                       (__jump_tramp!)
                                                       (box ()))))))
                                          (__after_resume!)
                                          (set-__ConcFiber-blocked-k! (cell-get __SCHED_CURRENT) OCNone)
                                          (__conc_check_cancelled)
                                          (if (identical? got __RECHECK_SENTINEL)
                                              (recur)
                                              (if (and (__LocalChan-closed lc) (identical? got __CANCEL_SENTINEL))
                                                  (raise "ChannelClosed")
                                                  (expect (Buffer U8) got)))))
                                    (if (or no-ready (= (__ConcChan-cap ch) 0usize))
                                        (let* ((raw2 (__rt-wasm-chan-recv (bit-or (shl wid 2u32) 2)))
                                               (tag2 (buffer-ref raw2 0usize)))
                                          (if (= tag2 1u8)
                                              (begin
                                                (__wasm_promote_send_waiter! ch lc)
                                                raw2)
                                              (if (= tag2 4u8)
                                                  (raise __CANCEL_SENTINEL)
                                                  (if (= tag2 2u8)
                                                      (raise "ChannelClosed")
                                                      (if no-ready
                                                          (recur)
                                                          (begin
                                                            (set-__LocalChan-wasm-recv-waiters! lc (+ (__LocalChan-wasm-recv-waiters lc) 1usize))
                                                            (try
                                                              (begin
                                                                (__conc_yield_raw)
                                                                (set-__LocalChan-wasm-recv-waiters! lc (- (__LocalChan-wasm-recv-waiters lc) 1usize)))
                                                              (catch (e Any)
                                                                (set-__LocalChan-wasm-recv-waiters! lc (- (__LocalChan-wasm-recv-waiters lc) 1usize))
                                                                (raise e)))
                                                            (__conc_check_cancelled)
                                                            (recur)))))))
                                        (begin
                                          (set-__LocalChan-wasm-recv-waiters! lc (+ (__LocalChan-wasm-recv-waiters lc) 1usize))
                                          (try
                                            (begin
                                              (__conc_yield_raw)
                                              (set-__LocalChan-wasm-recv-waiters! lc (- (__LocalChan-wasm-recv-waiters lc) 1usize)))
                                            (catch (e Any)
                                              (set-__LocalChan-wasm-recv-waiters! lc (- (__LocalChan-wasm-recv-waiters lc) 1usize))
                                              (raise e)))
                                          (__conc_check_cancelled)
                                          (recur)))))))))))))))))

  (defn __conc_wasm_chan_try_recv ((ch __ConcChan)) (Buffer U8)
    (let ((lc (__local_chan ch)))
      (match (__aq_pop (__LocalChan-items lc))
        ((APSome v rest)
          (set-__LocalChan-items! lc rest)
          (set-__LocalChan-len! lc (- (__LocalChan-len lc) 1usize))
          (let ((h (expect __LocalHandoff v)))
            (set-__LocalHandoff-taken! h true)
            (__wasm_wrap_item (__LocalHandoff-payload h))))
        (APNone
          (let* ((raw0 (__rt-wasm-chan-recv (shl (__ConcChan-wasm-id ch) 2u32)))
                 (tag0 (buffer-ref raw0 0usize)))
            (if (= tag0 1u8)
                (begin
                  (__wasm_promote_send_waiter! ch lc)
                  raw0)
                (match (__pop_live_send_waiter! lc)
                  ((SPSome sf sk _ sv _)
                    (__enqueue! (RIResume sf sk (box ())))
                    (__wasm_wrap_item (expect (Buffer U8) sv)))
                  (SPNone raw0))))))))

  (defn __wb_iso_err! ((wb __WireBuf) (e Any)) Unit ! (Alloc Read Write Raise)
    (set-__WireBuf-len! wb 0usize)
    (if (identical? e __CANCEL_SENTINEL)
        (__wb_u8! wb 2u8)
        (try
          (begin
            (__wb_u8! wb 0u8)
            (__wb_any! wb e))
          (catch (se Any)
            (set-__WireBuf-len! wb 0usize)
            (__wb_u8! wb 0u8)
            (__wb_any! wb se)))))

  (defn __wr_raise_iso_err ((tag U8) (wr __WireReader)) Any ! (Alloc Read Write Raise)
    (if (= tag 2u8)
        (raise __CANCEL_SENTINEL)
        (raise (__wr_any! wr))))

  (defn __conc_wasm_spawn_isolate ((site-id I64) (payload (Buffer U8)) (decode (Fn ((Buffer U8)) Any ! (Alloc Read Write Raise)))) __ConcFiber
    (__sched_mark_progress!)
    (let ((h (__rt-wasm-iso-spawn site-id payload)))
      (cell-set! __OS_THREADS (+ (cell-get __OS_THREADS) 1))
      (__wake_all_local_chans_locked!)
      (make-__ConcFiber 0 (box ()) false false OSNone (__cq_empty) OCNone 0 h decode 0 ILNil OFNone OFNone OSNone false (__alloc_task_id!) 0)))

  (defn __conc_wasm_await_handle ((target __ConcFiber) (wh I64) (rethrow Bool)) Any
    (loop ()
      (if (and rethrow (__has_local_sched) (__fiber_is_cancelled (cell-get __SCHED_CURRENT)))
          (begin
            (set-__ConcFiber-joining! target false)
            (let ((ws (__ConcFiber-waiters target)))
              (set-__ConcFiber-waiters! target (__cq_empty))
              (__wake_waiters! ws))
            (raise __CANCEL_SENTINEL))
          ())
      (let* ((no-ready (or (not (__has_local_sched)) (__rq_is_empty (cell-get __SCHED_READY))))
             (packed (if no-ready (+ (* wh 2) 1) (* wh 2)))
             (step (try
                     (let ((poll (__rt-wasm-iso-join (- 0 packed))))
                       (if (= (buffer-ref poll 0usize) 0u8)
                           JPPending
                           (JPDone (box poll))))
                     (catch (e Any) (JPErr e)))))
        (match step
          (JPPending
            (if (and (__has_local_sched) (not (__rq_is_empty (cell-get __SCHED_READY))))
                (__conc_yield_raw)
                ())
            (recur))
          ((JPErr e)
            (set-__ConcFiber-wasm-handle! target 0)
            (set-__ConcFiber-joining! target false)
            (cell-set! __OS_THREADS (- (cell-get __OS_THREADS) 1))
            (__fiber_fail! target e)
            (if rethrow (raise e) (box ())))
          ((JPDone poll-box)
            (let* ((poll (expect (Buffer U8) poll-box))
                   (n (- (buffer-length poll) 1usize))
                   (raw (the (Buffer U8) (make-zeroed-buffer n))))
              (loop ((i 0usize))
                (if (= i n)
                    ()
                    (begin
                      (buffer-set! raw i (buffer-ref poll (+ i 1usize)))
                      (recur (+ i 1usize)))))
              (set-__ConcFiber-wasm-handle! target 0)
              (set-__ConcFiber-joining! target false)
              (cell-set! __OS_THREADS (- (cell-get __OS_THREADS) 1))
              (try
                (let ((val ((__ConcFiber-wasm-decode target) raw)))
                  (__fiber_done! target val)
                  val)
                (catch (e Any)
                  (__fiber_fail! target e)
                  (if rethrow (raise e) (box ()))))))))))
)
"#;

fn is_conc_intrinsic(op: Intrinsic) -> bool {
    use Intrinsic::*;
    matches!(
        op,
        SpawnIsolate
            | SpawnTask
            | TaskAwait
            | TaskYield
            | SleepMs
            | TaskCancel
            | CheckCancelled
            | ScopeEnter
            | ScopeExitNormal
            | ScopeExitCancel
            | ScopeSpawn
            | ScopeCancel
            | ScopeCancelled
            | ChanNew
            | ChanSend
            | ChanRecv
            | ChanTryRecv
            | ChanClose
    )
}

fn scan_type_conc(ty: &Type, out: &mut bool) {
    if *out {
        return;
    }
    match ty {
        Type::Task(_) | Type::TaskScope | Type::Channel(_) => *out = true,
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::FrozenBuffer(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Continuation(t) => scan_type_conc(t, out),
        Type::Fn { params, rest, ret, effects, .. } => {
            if effects.concrete.contains(flisp_common::Effect::Suspend)
                && effects.concrete != EffectSet::TOP
            {
                *out = true;
                return;
            }
            for p in params {
                scan_type_conc(p, out);
            }
            if let Some(r) = rest {
                scan_type_conc(r, out);
            }
            scan_type_conc(ret, out);
        }
        Type::Named { args, .. } => {
            for a in args {
                scan_type_conc(a, out);
            }
        }
        _ => {}
    }
}

fn scan_expr_conc(expr: &TypedExpr, out: &mut bool) {
    if *out {
        return;
    }
    scan_type_conc(&expr.ty, out);
    if *out {
        return;
    }
    match &expr.kind {
        TypedExprKind::WithTaskScope { .. } => *out = true,
        TypedExprKind::Intrinsic { op, args, .. } => {
            if is_conc_intrinsic(*op) {
                *out = true;
                return;
            }
            for a in args {
                scan_expr_conc(a, out);
            }
        }
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => scan_expr_conc(body, out),
        TypedExprKind::App { callee, args } => {
            scan_expr_conc(callee, out);
            for a in args {
                scan_expr_conc(a, out);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            scan_expr_conc(cond, out);
            scan_expr_conc(then_branch, out);
            scan_expr_conc(else_branch, out);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            scan_expr_conc(init, out);
            scan_expr_conc(body, out);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, init) in bindings {
                scan_expr_conc(init, out);
            }
            scan_expr_conc(body, out);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                scan_expr_conc(e, out);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            scan_expr_conc(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    scan_expr_conc(g, out);
                }
                scan_expr_conc(&arm.body, out);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            scan_expr_conc(enter, out);
            scan_expr_conc(body, out);
            scan_expr_conc(exit, out);
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn collect_used_bids(module: &TypedModule) -> std::collections::HashSet<u32> {
    let mut used = std::collections::HashSet::new();
    for d in &module.defs {
        used.insert(d.id.0);
        visit_expr_bids(&d.init, &mut |id| { used.insert(id.0); });
    }
    used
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
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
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

fn remap_rt_type(ty: &mut Type, tid_off: u32) {
    ty.map_nominals(&mut |id| TypeId(id.0 + tid_off));
}

fn remap_rt_pat(pat: &mut TypedPattern, bid_map: &HashMap<u32, u32>) {
    match pat {
        TypedPattern::Bind(id) => {
            if let Some(&mapped) = bid_map.get(&id.0) {
                id.0 = mapped;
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
        if let Some(&mapped) = bid_map.get(&id.0) {
            id.0 = mapped;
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

fn collect_pat_bound(pat: &TypedPattern, bound: &mut HashSet<BindingId>) {
    match pat {
        TypedPattern::Bind(id) => {
            bound.insert(*id);
        }
        TypedPattern::Variant { fields, .. } => {
            for p in fields {
                collect_pat_bound(p, bound);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, p) in fields {
                collect_pat_bound(p, bound);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn collect_orig_var_types(expr: &TypedExpr, out: &mut HashMap<BindingId, Type>) {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => {
            out.entry(*id).or_insert_with(|| expr.ty.clone());
        }
        TypedExprKind::Fn { params, body, .. } => {
            for p in params {
                out.insert(p.id, p.ty.clone());
            }
            collect_orig_var_types(body, out);
        }
        TypedExprKind::App { callee, args } => {
            collect_orig_var_types(callee, out);
            for a in args {
                collect_orig_var_types(a, out);
            }
        }
        TypedExprKind::Let { id, init, body, .. } => {
            out.insert(*id, init.ty.clone());
            collect_orig_var_types(init, out);
            collect_orig_var_types(body, out);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (bid, _, ty, init) in bindings {
                out.insert(*bid, ty.clone());
                collect_orig_var_types(init, out);
            }
            collect_orig_var_types(body, out);
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            collect_orig_var_types(cond, out);
            collect_orig_var_types(then_branch, out);
            collect_orig_var_types(else_branch, out);
        }
        TypedExprKind::Begin(es) => {
            for e in es {
                collect_orig_var_types(e, out);
            }
        }
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => {
            for a in args {
                collect_orig_var_types(a, out);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            collect_orig_var_types(target, out);
        }
        TypedExprKind::FieldSet { target, value, .. } => {
            collect_orig_var_types(target, out);
            collect_orig_var_types(value, out);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            collect_orig_var_types(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_orig_var_types(g, out);
                }
                collect_orig_var_types(&a.body, out);
            }
        }
        TypedExprKind::Try { body, err_id, err_ty, handler, .. } => {
            collect_orig_var_types(body, out);
            out.insert(*err_id, err_ty.clone());
            collect_orig_var_types(handler, out);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            collect_orig_var_types(enter, out);
            collect_orig_var_types(body, out);
            collect_orig_var_types(exit, out);
        }
        TypedExprKind::WithScratch { region, buf_id, elem_ty, len, body, .. } => {
            collect_orig_var_types(len, out);
            out.insert(*buf_id, Type::ScratchSlice { region: *region, elem: Box::new(elem_ty.clone()) });
            collect_orig_var_types(body, out);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            out.insert(*scope_id, Type::TaskScope);
            collect_orig_var_types(body, out);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            for (sid, _) in syntax_params {
                out.insert(*sid, Type::Syntax);
            }
            out.insert(env_param.0, Type::Environment);
            collect_orig_var_types(body, out);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            collect_orig_var_types(operative, out);
            collect_orig_var_types(env, out);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn collect_free_vars(
    expr: &TypedExpr,
    bound: &mut HashSet<BindingId>,
    globals: &HashSet<BindingId>,
    out: &mut Vec<(BindingId, SymbolId, Type)>,
    seen: &mut HashSet<BindingId>,
) {
    match &expr.kind {
        TypedExprKind::Var { id, name, .. } => {
            if !bound.contains(id) && !globals.contains(id) && seen.insert(*id) {
                out.push((*id, *name, expr.ty.clone()));
            }
        }
        TypedExprKind::Fn { params, body, .. } => {
            let mut inner = bound.clone();
            for p in params {
                inner.insert(p.id);
            }
            collect_free_vars(body, &mut inner, globals, out, seen);
        }
        TypedExprKind::App { callee, args } => {
            collect_free_vars(callee, bound, globals, out, seen);
            for a in args {
                collect_free_vars(a, bound, globals, out, seen);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            collect_free_vars(cond, bound, globals, out, seen);
            collect_free_vars(then_branch, bound, globals, out, seen);
            collect_free_vars(else_branch, bound, globals, out, seen);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            collect_free_vars(init, bound, globals, out, seen);
            let mut inner = bound.clone();
            inner.insert(*id);
            collect_free_vars(body, &mut inner, globals, out, seen);
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = bound.clone();
            for (id, _, _, _) in bindings {
                inner.insert(*id);
            }
            for (_, _, _, init) in bindings {
                collect_free_vars(init, &mut inner, globals, out, seen);
            }
            collect_free_vars(body, &mut inner, globals, out, seen);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                collect_free_vars(e, bound, globals, out, seen);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            collect_free_vars(target, bound, globals, out, seen);
        }
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            collect_free_vars(target, bound, globals, out, seen);
            collect_free_vars(value, bound, globals, out, seen);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            collect_free_vars(scrutinee, bound, globals, out, seen);
            for arm in arms {
                let mut inner = bound.clone();
                collect_pat_bound(&arm.pattern, &mut inner);
                if let Some(g) = &arm.guard {
                    collect_free_vars(g, &mut inner, globals, out, seen);
                }
                collect_free_vars(&arm.body, &mut inner, globals, out, seen);
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            collect_free_vars(body, bound, globals, out, seen);
            let mut inner = bound.clone();
            inner.insert(*err_id);
            collect_free_vars(handler, &mut inner, globals, out, seen);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            collect_free_vars(enter, bound, globals, out, seen);
            collect_free_vars(body, bound, globals, out, seen);
            collect_free_vars(exit, bound, globals, out, seen);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            collect_free_vars(len, bound, globals, out, seen);
            let mut inner = bound.clone();
            inner.insert(*buf_id);
            collect_free_vars(body, &mut inner, globals, out, seen);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let mut inner = bound.clone();
            inner.insert(*scope_id);
            collect_free_vars(body, &mut inner, globals, out, seen);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            let mut inner = bound.clone();
            for (id, _) in syntax_params {
                inner.insert(*id);
            }
            inner.insert(env_param.0);
            collect_free_vars(body, &mut inner, globals, out, seen);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn alpha_rename_pat<F: FnMut() -> BindingId>(
    pat: &mut flisp_ir::TypedPattern,
    map: &mut HashMap<BindingId, BindingId>,
    saved: &mut Vec<(BindingId, Option<BindingId>)>,
    fresh: &mut F,
) {
    match pat {
        flisp_ir::TypedPattern::Bind(id) => {
            let old = *id;
            let new_id = fresh();
            saved.push((old, map.insert(old, new_id)));
            *id = new_id;
        }
        flisp_ir::TypedPattern::Variant { fields, .. } => {
            for p in fields {
                alpha_rename_pat(p, map, saved, fresh);
            }
        }
        flisp_ir::TypedPattern::Record(fields) => {
            for (_, p) in fields {
                alpha_rename_pat(p, map, saved, fresh);
            }
        }
        flisp_ir::TypedPattern::Wildcard | flisp_ir::TypedPattern::Literal(_) => {}
    }
}

fn restore_bid_scope(
    map: &mut HashMap<BindingId, BindingId>,
    saved: Vec<(BindingId, Option<BindingId>)>,
) {
    for (k, prev) in saved.into_iter().rev() {
        if let Some(v) = prev {
            map.insert(k, v);
        } else {
            map.remove(&k);
        }
    }
}

fn alpha_rename_expr<F: FnMut() -> BindingId>(
    expr: &mut TypedExpr,
    map: &mut HashMap<BindingId, BindingId>,
    fresh: &mut F,
) {
    match &mut expr.kind {
        TypedExprKind::Var { id, .. } => {
            if let Some(&n) = map.get(id) {
                *id = n;
            }
        }
        TypedExprKind::Fn { params, body, .. } => {
            let mut saved = Vec::with_capacity(params.len());
            for p in params {
                let old = p.id;
                let new_id = fresh();
                saved.push((old, map.insert(old, new_id)));
                p.id = new_id;
            }
            alpha_rename_expr(body, map, fresh);
            restore_bid_scope(map, saved);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            alpha_rename_expr(init, map, fresh);
            let old = *id;
            let new_id = fresh();
            let prev = map.insert(old, new_id);
            *id = new_id;
            alpha_rename_expr(body, map, fresh);
            restore_bid_scope(map, vec![(old, prev)]);
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut saved = Vec::with_capacity(bindings.len());
            for (id, _, _, _) in bindings.iter_mut() {
                let old = *id;
                let new_id = fresh();
                saved.push((old, map.insert(old, new_id)));
                *id = new_id;
            }
            for (_, _, _, init) in bindings.iter_mut() {
                alpha_rename_expr(init, map, fresh);
            }
            alpha_rename_expr(body, map, fresh);
            restore_bid_scope(map, saved);
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            alpha_rename_expr(body, map, fresh);
            let old = *err_id;
            let new_id = fresh();
            let prev = map.insert(old, new_id);
            *err_id = new_id;
            alpha_rename_expr(handler, map, fresh);
            restore_bid_scope(map, vec![(old, prev)]);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            alpha_rename_expr(len, map, fresh);
            let old = *buf_id;
            let new_id = fresh();
            let prev = map.insert(old, new_id);
            *buf_id = new_id;
            alpha_rename_expr(body, map, fresh);
            restore_bid_scope(map, vec![(old, prev)]);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let old = *scope_id;
            let new_id = fresh();
            let prev = map.insert(old, new_id);
            *scope_id = new_id;
            alpha_rename_expr(body, map, fresh);
            restore_bid_scope(map, vec![(old, prev)]);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            let mut saved = Vec::with_capacity(syntax_params.len() + 1);
            for (pid, _) in syntax_params.iter_mut() {
                let old = *pid;
                let new_id = fresh();
                saved.push((old, map.insert(old, new_id)));
                *pid = new_id;
            }
            let old_env = env_param.0;
            let new_env = fresh();
            saved.push((old_env, map.insert(old_env, new_env)));
            env_param.0 = new_env;
            alpha_rename_expr(body, map, fresh);
            restore_bid_scope(map, saved);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                if let Some(&n) = map.get(&b.source_id) {
                    b.source_id = n;
                }
            }
        }
        TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => alpha_rename_expr(body, map, fresh),
        TypedExprKind::App { callee, args } => {
            alpha_rename_expr(callee, map, fresh);
            for a in args {
                alpha_rename_expr(a, map, fresh);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            alpha_rename_expr(cond, map, fresh);
            alpha_rename_expr(then_branch, map, fresh);
            alpha_rename_expr(else_branch, map, fresh);
        }
        TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            alpha_rename_expr(init, map, fresh);
            alpha_rename_expr(body, map, fresh);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                alpha_rename_expr(e, map, fresh);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            alpha_rename_expr(scrutinee, map, fresh);
            for arm in arms {
                let mut saved = Vec::new();
                alpha_rename_pat(&mut arm.pattern, map, &mut saved, fresh);
                if let Some(g) = &mut arm.guard {
                    alpha_rename_expr(g, map, fresh);
                }
                alpha_rename_expr(&mut arm.body, map, fresh);
                restore_bid_scope(map, saved);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            alpha_rename_expr(enter, map, fresh);
            alpha_rename_expr(body, map, fresh);
            alpha_rename_expr(exit, map, fresh);
        }
        TypedExprKind::Lit(_) => {}
    }
}

struct WasmIsoSite {
    site_id: i64,
    free_vars: Vec<(BindingId, SymbolId, Type)>,
    ret_ty: Type,
    body: TypedExpr,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
}

#[derive(Clone, Copy)]
struct WasmSyms {
    wb: SymbolId,
    wr: SymbolId,
    raw: SymbolId,
    res: SymbolId,
    err: SymbolId,
    site_id: SymbolId,
    idx: SymbolId,
    len: SymbolId,
    buf: SymbolId,
    val: SymbolId,
    tag: SymbolId,
    worker_entry: SymbolId,
    loop_fn: SymbolId,
}

struct ConcCtx {
    fiber_tid: TypeId,
    scope_tid: TypeId,
    chan_tid: TypeId,
    wb_tid: Option<TypeId>,
    wr_tid: Option<TypeId>,
    wasm_iso_mode: bool,
    pkg_site_tag: u32,
    top_level_defs: HashSet<BindingId>,
    let_known_thunks: HashMap<BindingId, TypedExpr>,
    orig_type_defs: Vec<TypeDef>,
    orig_binding_types: HashMap<BindingId, Type>,
    type_defs: Vec<TypeDef>,
    wasm_iso_sites: Vec<WasmIsoSite>,
    ser_fns: HashMap<TypeId, (BindingId, SymbolId)>,
    deser_fns: HashMap<TypeId, (BindingId, SymbolId)>,
    generated_defs: Vec<TypedDef>,
    wsyms: WasmSyms,
    helpers: HashMap<String, HelperRef>,
    next_bid: u32,
}

impl ConcCtx {
    fn fiber_ty(&self) -> Type {
        Type::Named { def: self.fiber_tid, args: Vec::new() }
    }
    fn scope_ty(&self) -> Type {
        Type::Named { def: self.scope_tid, args: Vec::new() }
    }
    fn chan_ty(&self) -> Type {
        Type::Named { def: self.chan_tid, args: Vec::new() }
    }
    fn wb_ty(&self) -> Type {
        Type::Named { def: self.wb_tid.expect("wb_tid in wasm iso mode"), args: Vec::new() }
    }
    fn wr_ty(&self) -> Type {
        Type::Named { def: self.wr_tid.expect("wr_tid in wasm iso mode"), args: Vec::new() }
    }
    fn buf_u8_ty() -> Type {
        Type::Buffer(Box::new(Type::Int(IntWidth::U8)))
    }
    fn fresh_bid(&mut self) -> BindingId {
        let id = BindingId(self.next_bid);
        self.next_bid += 1;
        id
    }

    fn is_wasm_serializable(&self, ty: &Type, visited: &mut HashSet<TypeId>) -> bool {
        match ty {
            Type::Unit
            | Type::Bool
            | Type::Char
            | Type::Int(_)
            | Type::Float(_)
            | Type::String
            | Type::BigInt
            | Type::Any => true,
            Type::FrozenBuffer(e) | Type::Channel(e) => self.is_wasm_serializable(e, visited),
            Type::Array { elem, len } => *len > 0 && self.is_wasm_serializable(elem, visited),
            Type::Named { def, args } => {
                if !args.is_empty() {
                    return false;
                }
                if !visited.insert(*def) {
                    return true;
                }
                let Some(td) = self.orig_type_defs.iter().find(|t| t.id == *def) else {
                    return false;
                };
                match td.kind.effective() {
                    TypeDefKind::Record(r) => {
                        r.fields.iter().all(|f| !f.mutable && self.is_wasm_serializable(&f.ty, visited))
                    }
                    TypeDefKind::Sum(s) => {
                        s.variants.iter().all(|v| v.fields.iter().all(|f| self.is_wasm_serializable(f, visited)))
                    }
                    TypeDefKind::Opaque { .. } => false,
                }
            }
            _ => false,
        }
    }

    fn make_var(id: BindingId, name: SymbolId, ty: Type, span: flisp_common::Span, origin: flisp_common::OriginId) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Var { id, name, type_args: Vec::new() },
            ty,
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        }
    }

    fn make_int_cast(expr: TypedExpr, target_w: IntWidth, span: flisp_common::Span, origin: flisp_common::OriginId) -> TypedExpr {
        if expr.ty == Type::Int(target_w) {
            return expr;
        }
        let eff = expr.effects;
        TypedExpr {
            kind: TypedExprKind::Intrinsic { op: Intrinsic::IntCast, args: vec![expr], type_args: Vec::new() },
            ty: Type::Int(target_w),
            effects: eff,
            is_tail: false,
            span,
            origin,
        }
    }

    fn ensure_nominal_ser_fn(&mut self, tid: TypeId, span: flisp_common::Span, origin: flisp_common::OriginId) -> (BindingId, SymbolId) {
        if let Some(&existing) = self.ser_fns.get(&tid) {
            return existing;
        }
        let fn_id = self.fresh_bid();
        let fn_sym = self.wsyms.val;
        self.ser_fns.insert(tid, (fn_id, fn_sym));

        let wb_id = self.fresh_bid();
        let val_id = self.fresh_bid();
        let wb_ty = self.wb_ty();
        let val_ty = Type::Named { def: tid, args: Vec::new() };
        let wb_sym = self.wsyms.wb;
        let val_sym = self.wsyms.val;
        let wb_var = || Self::make_var(wb_id, wb_sym, wb_ty.clone(), span, origin);
        let val_var = || Self::make_var(val_id, val_sym, val_ty.clone(), span, origin);
        let eff = EffectSet::ALLOC.union(EffectSet::READ).union(EffectSet::WRITE).union(EffectSet::RAISE);

        let td_kind = self
            .type_defs
            .iter()
            .find(|t| t.id == tid)
            .expect("nominal type def")
            .kind
            .effective()
            .clone();

        let body = match td_kind {
            TypeDefKind::Record(r) => {
                let mut stmts = Vec::with_capacity(r.fields.len() + 1);
                for (i, f) in r.fields.iter().enumerate() {
                    let fget = TypedExpr {
                        kind: TypedExprKind::FieldGet {
                            target: Box::new(val_var()),
                            type_id: tid,
                            field_idx: i,
                        },
                        ty: f.ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    stmts.push(self.emit_ser(wb_var(), fget, &f.ty, span, origin));
                }
                stmts.push(TypedExpr {
                    kind: TypedExprKind::Lit(TypedLiteral::Unit),
                    ty: Type::Unit,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                });
                TypedExpr {
                    kind: TypedExprKind::Begin(stmts),
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            TypeDefKind::Sum(s) => {
                let mut arms = Vec::with_capacity(s.variants.len());
                for (tag_idx, v) in s.variants.iter().enumerate() {
                    let mut pat_fields = Vec::with_capacity(v.fields.len());
                    let mut stmts = Vec::with_capacity(v.fields.len() + 2);
                    let tag_lit = TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::UInt(tag_idx as u64, IntWidth::U32)),
                        ty: Type::Int(IntWidth::U32),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    stmts.push(self.call_helper("__wb_u32!", vec![wb_var(), tag_lit], Type::Unit, eff, span, origin));
                    for fty in &v.fields {
                        let fbid = self.fresh_bid();
                        pat_fields.push(TypedPattern::Bind(fbid));
                        let fvar = Self::make_var(fbid, self.wsyms.val, fty.clone(), span, origin);
                        stmts.push(self.emit_ser(wb_var(), fvar, fty, span, origin));
                    }
                    stmts.push(TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::Unit),
                        ty: Type::Unit,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    });
                    arms.push(TypedMatchArm {
                        pattern: TypedPattern::Variant {
                            tag: tag_idx as u32,
                            fields: pat_fields,
                        },
                        guard: None,
                        body: TypedExpr {
                            kind: TypedExprKind::Begin(stmts),
                            ty: Type::Unit,
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        },
                    });
                }
                TypedExpr {
                    kind: TypedExprKind::Match { scrutinee: Box::new(val_var()), arms },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            TypeDefKind::Opaque { .. } => unreachable!(),
        };

        let row = EffectRow::concrete(eff);
        let fn_ty = Type::Fn {
            params: vec![wb_ty.clone(), val_ty.clone()],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Unit),
            effects: row.clone(),
        };
        let fn_expr = TypedExpr {
            kind: TypedExprKind::Fn {
                params: vec![
                    TypedParam { id: wb_id, name: self.wsyms.wb, ty: wb_ty, span },
                    TypedParam { id: val_id, name: self.wsyms.val, ty: val_ty, span },
                ],
                ret_ty: Type::Unit,
                effect_row: row,
                body: Box::new(body),
            },
            ty: fn_ty.clone(),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        self.generated_defs.push(TypedDef {
            id: fn_id,
            name: fn_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: fn_ty,
            effects: EffectSet::PURE,
            init: fn_expr,
            span,
        });
        (fn_id, fn_sym)
    }

    fn ensure_nominal_deser_fn(&mut self, tid: TypeId, span: flisp_common::Span, origin: flisp_common::OriginId) -> (BindingId, SymbolId) {
        if let Some(&existing) = self.deser_fns.get(&tid) {
            return existing;
        }
        let fn_id = self.fresh_bid();
        let fn_sym = self.wsyms.val;
        self.deser_fns.insert(tid, (fn_id, fn_sym));

        let wr_id = self.fresh_bid();
        let wr_ty = self.wr_ty();
        let ret_ty = Type::Named { def: tid, args: Vec::new() };
        let wr_sym = self.wsyms.wr;
        let wr_var = || Self::make_var(wr_id, wr_sym, wr_ty.clone(), span, origin);
        let eff = EffectSet::ALLOC.union(EffectSet::READ).union(EffectSet::WRITE).union(EffectSet::RAISE);

        let td_kind = self
            .type_defs
            .iter()
            .find(|t| t.id == tid)
            .expect("nominal type def")
            .kind
            .effective()
            .clone();

        let body = match td_kind {
            TypeDefKind::Record(r) => {
                let mut fids = Vec::with_capacity(r.fields.len());
                let mut finits = Vec::with_capacity(r.fields.len());
                for f in &r.fields {
                    let fid = self.fresh_bid();
                    let init = self.emit_deser(wr_var(), &f.ty, span, origin);
                    fids.push((fid, f.ty.clone()));
                    finits.push(init);
                }
                let mk = TypedExpr {
                    kind: TypedExprKind::MakeRecord {
                        type_id: tid,
                        type_args: Vec::new(),
                        fields: fids
                            .iter()
                            .map(|(fid, fty)| Self::make_var(*fid, self.wsyms.val, fty.clone(), span, origin))
                            .collect(),
                    },
                    ty: ret_ty.clone(),
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let mut acc = mk;
                for ((fid, _), init) in fids.into_iter().zip(finits.into_iter()).rev() {
                    acc = TypedExpr {
                        kind: TypedExprKind::Let {
                            id: fid,
                            name: self.wsyms.val,
                            generic_params: 0..0,
                            init: Box::new(init),
                            body: Box::new(acc),
                        },
                        ty: ret_ty.clone(),
                        effects: eff,
                        is_tail: false,
                        span,
                        origin,
                    };
                }
                acc
            }
            TypeDefKind::Sum(s) => {
                let tag_id = self.fresh_bid();
                let tag_read = self.call_helper("__wr_u32!", vec![wr_var()], Type::Int(IntWidth::U32), eff, span, origin);
                let mut acc = TypedExpr {
                    kind: TypedExprKind::Raise(Box::new(TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::String("invalid wire variant tag".into())),
                        ty: Type::String,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    })),
                    ty: ret_ty.clone(),
                    effects: EffectSet::RAISE,
                    is_tail: false,
                    span,
                    origin,
                };
                for (tag_idx, v) in s.variants.iter().enumerate().rev() {
                    let mut fids = Vec::with_capacity(v.fields.len());
                    let mut finits = Vec::with_capacity(v.fields.len());
                    for fty in &v.fields {
                        let fid = self.fresh_bid();
                        let init = self.emit_deser(wr_var(), fty, span, origin);
                        fids.push((fid, fty.clone()));
                        finits.push(init);
                    }
                    let mut branch = TypedExpr {
                        kind: TypedExprKind::MakeVariant {
                            type_id: tid,
                            tag: tag_idx as u32,
                            type_args: Vec::new(),
                            fields: fids
                                .iter()
                                .map(|(fid, fty)| Self::make_var(*fid, self.wsyms.val, fty.clone(), span, origin))
                                .collect(),
                        },
                        ty: ret_ty.clone(),
                        effects: EffectSet::ALLOC,
                        is_tail: false,
                        span,
                        origin,
                    };
                    for ((fid, _), init) in fids.into_iter().zip(finits.into_iter()).rev() {
                        branch = TypedExpr {
                            kind: TypedExprKind::Let {
                                id: fid,
                                name: self.wsyms.val,
                                generic_params: 0..0,
                                init: Box::new(init),
                                body: Box::new(branch),
                            },
                            ty: ret_ty.clone(),
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        };
                    }
                    let cond = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::Eq,
                            args: vec![
                                Self::make_var(tag_id, self.wsyms.tag, Type::Int(IntWidth::U32), span, origin),
                                TypedExpr {
                                    kind: TypedExprKind::Lit(TypedLiteral::UInt(tag_idx as u64, IntWidth::U32)),
                                    ty: Type::Int(IntWidth::U32),
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span,
                                    origin,
                                },
                            ],
                            type_args: Vec::new(),
                        },
                        ty: Type::Bool,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    acc = TypedExpr {
                        kind: TypedExprKind::If {
                            cond: Box::new(cond),
                            then_branch: Box::new(branch),
                            else_branch: Box::new(acc),
                        },
                        ty: ret_ty.clone(),
                        effects: eff,
                        is_tail: false,
                        span,
                        origin,
                    };
                }
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: tag_id,
                        name: self.wsyms.tag,
                        generic_params: 0..0,
                        init: Box::new(tag_read),
                        body: Box::new(acc),
                    },
                    ty: ret_ty.clone(),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            TypeDefKind::Opaque { .. } => unreachable!(),
        };

        let row = EffectRow::concrete(eff);
        let fn_ty = Type::Fn {
            params: vec![wr_ty.clone()],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(ret_ty.clone()),
            effects: row.clone(),
        };
        let fn_expr = TypedExpr {
            kind: TypedExprKind::Fn {
                params: vec![TypedParam { id: wr_id, name: self.wsyms.wr, ty: wr_ty, span }],
                ret_ty,
                effect_row: row,
                body: Box::new(body),
            },
            ty: fn_ty.clone(),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        self.generated_defs.push(TypedDef {
            id: fn_id,
            name: fn_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: fn_ty,
            effects: EffectSet::PURE,
            init: fn_expr,
            span,
        });
        (fn_id, fn_sym)
    }

    fn emit_ser(
        &mut self,
        wb: TypedExpr,
        val: TypedExpr,
        ty: &Type,
        span: flisp_common::Span,
        origin: flisp_common::OriginId,
    ) -> TypedExpr {
        let eff = EffectSet::ALLOC.union(EffectSet::READ).union(EffectSet::WRITE).union(EffectSet::RAISE);
        match ty {
            Type::Unit => TypedExpr {
                kind: TypedExprKind::Begin(vec![
                    val,
                    TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::Unit),
                        ty: Type::Unit,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    },
                ]),
                ty: Type::Unit,
                effects: eff,
                is_tail: false,
                span,
                origin,
            },
            Type::Bool => {
                let b = TypedExpr {
                    kind: TypedExprKind::If {
                        cond: Box::new(val),
                        then_branch: Box::new(TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::U8)),
                            ty: Type::Int(IntWidth::U8),
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        }),
                        else_branch: Box::new(TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::U8)),
                            ty: Type::Int(IntWidth::U8),
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: Type::Int(IntWidth::U8),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                self.call_helper("__wb_u8!", vec![wb, b], Type::Unit, eff, span, origin)
            }
            Type::Char => {
                let u = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::CharToU32, args: vec![val], type_args: Vec::new() },
                    ty: Type::Int(IntWidth::U32),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                self.call_helper("__wb_u32!", vec![wb, u], Type::Unit, eff, span, origin)
            }
            Type::Int(w) => match w {
                IntWidth::I8 | IntWidth::U8 => {
                    let u = Self::make_int_cast(val, IntWidth::U8, span, origin);
                    self.call_helper("__wb_u8!", vec![wb, u], Type::Unit, eff, span, origin)
                }
                IntWidth::I16 | IntWidth::U16 | IntWidth::I32 | IntWidth::U32 => {
                    let u = Self::make_int_cast(val, IntWidth::U32, span, origin);
                    self.call_helper("__wb_u32!", vec![wb, u], Type::Unit, eff, span, origin)
                }
                IntWidth::I64 | IntWidth::U64 | IntWidth::ISize | IntWidth::USize => {
                    let u = Self::make_int_cast(val, IntWidth::U64, span, origin);
                    self.call_helper("__wb_u64!", vec![wb, u], Type::Unit, eff, span, origin)
                }
            },
            Type::Float(FloatWidth::F32) => {
                let u = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BitcastF32ToU32, args: vec![val], type_args: Vec::new() },
                    ty: Type::Int(IntWidth::U32),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                self.call_helper("__wb_u32!", vec![wb, u], Type::Unit, eff, span, origin)
            }
            Type::Float(FloatWidth::F64) => {
                let u = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BitcastF64ToU64, args: vec![val], type_args: Vec::new() },
                    ty: Type::Int(IntWidth::U64),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                self.call_helper("__wb_u64!", vec![wb, u], Type::Unit, eff, span, origin)
            }
            Type::String => self.call_helper("__wb_str!", vec![wb, val], Type::Unit, eff, span, origin),
            Type::BigInt => {
                let s = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BigToString, args: vec![val], type_args: Vec::new() },
                    ty: Type::String,
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                self.call_helper("__wb_str!", vec![wb, s], Type::Unit, eff, span, origin)
            }
            Type::Any => self.call_helper("__wb_any!", vec![wb, val], Type::Unit, eff, span, origin),
            Type::Named { def, .. } if *def == self.chan_tid => {
                let wb_id = self.fresh_bid();
                let ch_id = self.fresh_bid();
                let wid_id = self.fresh_bid();
                let wb_v = || Self::make_var(wb_id, self.wsyms.wb, self.wb_ty(), span, origin);
                let ch_v = || Self::make_var(ch_id, self.wsyms.val, self.chan_ty(), span, origin);
                let wid_v = || Self::make_var(wid_id, self.wsyms.tag, Type::Int(IntWidth::I64), span, origin);
                let cap = self.call_helper("__conc_wasm_chan_cap", vec![ch_v()], Type::Int(IntWidth::USize), EffectSet::READ, span, origin);
                let wid_init = self.call_helper("__conc_wasm_chan_wid", vec![ch_v()], Type::Int(IntWidth::I64), EffectSet::READ, span, origin);
                let wid_zero = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::Eq,
                        args: vec![
                            wid_v(),
                            TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::Int(0, IntWidth::I64)),
                                ty: Type::Int(IntWidth::I64),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            },
                        ],
                        type_args: Vec::new(),
                    },
                    ty: Type::Bool,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let raise_nonsend = TypedExpr {
                    kind: TypedExprKind::Raise(Box::new(Self::box_any(TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::String(
                            "SendabilityError: cannot send non-wire-serializable channel across isolate boundary".into(),
                        )),
                        ty: Type::String,
                        effects: EffectSet::ALLOC,
                        is_tail: false,
                        span,
                        origin,
                    }))),
                    ty: Type::Unit,
                    effects: EffectSet::ALLOC.union(EffectSet::RAISE),
                    is_tail: false,
                    span,
                    origin,
                };
                let s1 = self.call_helper("__wb_u64!", vec![wb_v(), Self::make_int_cast(cap, IntWidth::U64, span, origin)], Type::Unit, eff, span, origin);
                let s2 = self.call_helper("__wb_u64!", vec![wb_v(), Self::make_int_cast(wid_v(), IntWidth::U64, span, origin)], Type::Unit, eff, span, origin);
                let write_chan = TypedExpr {
                    kind: TypedExprKind::If {
                        cond: Box::new(wid_zero),
                        then_branch: Box::new(raise_nonsend),
                        else_branch: Box::new(TypedExpr {
                            kind: TypedExprKind::Begin(vec![s1, s2]),
                            ty: Type::Unit,
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: Type::Unit,
                    effects: eff.union(EffectSet::RAISE),
                    is_tail: false,
                    span,
                    origin,
                };
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wb_id,
                        name: self.wsyms.wb,
                        generic_params: 0..0,
                        init: Box::new(wb),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: ch_id,
                                name: self.wsyms.val,
                                generic_params: 0..0,
                                init: Box::new(val),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Let {
                                        id: wid_id,
                                        name: self.wsyms.tag,
                                        generic_params: 0..0,
                                        init: Box::new(wid_init),
                                        body: Box::new(write_chan),
                                    },
                                    ty: Type::Unit,
                                    effects: eff.union(EffectSet::RAISE),
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                            },
                            ty: Type::Unit,
                            effects: eff.union(EffectSet::RAISE),
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: Type::Unit,
                    effects: eff.union(EffectSet::RAISE),
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::FrozenBuffer(elem) => {
                let wb_id = self.fresh_bid();
                let buf_id = self.fresh_bid();
                let len_id = self.fresh_bid();
                let loop_id = self.fresh_bid();
                let i_id = self.fresh_bid();
                let wb_sym = self.wsyms.wb;
                let buf_sym = self.wsyms.buf;
                let len_sym = self.wsyms.len;
                let idx_sym = self.wsyms.idx;
                let wb_ty = self.wb_ty();
                let wb_v = || Self::make_var(wb_id, wb_sym, wb_ty.clone(), span, origin);
                let buf_v = || Self::make_var(buf_id, buf_sym, ty.clone(), span, origin);
                let len_v = || Self::make_var(len_id, len_sym, Type::Int(IntWidth::USize), span, origin);
                let i_v = || Self::make_var(i_id, idx_sym, Type::Int(IntWidth::USize), span, origin);
                let row = EffectRow::concrete(eff);
                let loop_ty = Type::Fn {
                    params: vec![Type::Int(IntWidth::USize)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: row.clone(),
                };
                let elem_ref = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::FrozenRef, args: vec![buf_v(), i_v()], type_args: Vec::new() },
                    ty: (**elem).clone(),
                    effects: EffectSet::RAISE,
                    is_tail: false,
                    span,
                    origin,
                };
                let ser_elem = self.emit_ser(wb_v(), elem_ref, elem, span, origin);
                let next_i = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::IntAdd,
                        args: vec![
                            i_v(),
                            TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::USize)),
                                ty: Type::Int(IntWidth::USize),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            },
                        ],
                        type_args: Vec::new(),
                    },
                    ty: Type::Int(IntWidth::USize),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let rec_call = TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(Self::make_var(loop_id, self.wsyms.loop_fn, loop_ty.clone(), span, origin)),
                        args: vec![next_i],
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: true,
                    span,
                    origin,
                };
                let cond = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::Lt, args: vec![i_v(), len_v()], type_args: Vec::new() },
                    ty: Type::Bool,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let loop_fn = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: vec![TypedParam { id: i_id, name: self.wsyms.idx, ty: Type::Int(IntWidth::USize), span }],
                        ret_ty: Type::Unit,
                        effect_row: row,
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::If {
                                cond: Box::new(cond),
                                then_branch: Box::new(TypedExpr {
                                    kind: TypedExprKind::Begin(vec![ser_elem, rec_call]),
                                    ty: Type::Unit,
                                    effects: eff,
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
                            effects: eff,
                            is_tail: true,
                            span,
                            origin,
                        }),
                    },
                    ty: loop_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let call0 = TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(Self::make_var(loop_id, self.wsyms.loop_fn, loop_ty.clone(), span, origin)),
                        args: vec![TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                            ty: Type::Int(IntWidth::USize),
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        }],
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let write_len = self.call_helper("__wb_u32!", vec![wb_v(), Self::make_int_cast(len_v(), IntWidth::U32, span, origin)], Type::Unit, eff, span, origin);
                let len_expr = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::FrozenLen, args: vec![buf_v()], type_args: Vec::new() },
                    ty: Type::Int(IntWidth::USize),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let inner = TypedExpr {
                    kind: TypedExprKind::Begin(vec![
                        write_len,
                        TypedExpr {
                            kind: TypedExprKind::LetRec {
                                bindings: vec![(loop_id, self.wsyms.loop_fn, loop_ty, loop_fn)],
                                body: Box::new(call0),
                            },
                            ty: Type::Unit,
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        },
                    ]),
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                };
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wb_id,
                        name: self.wsyms.wb,
                        generic_params: 0..0,
                        init: Box::new(wb),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: buf_id,
                                name: self.wsyms.buf,
                                generic_params: 0..0,
                                init: Box::new(val),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Let {
                                        id: len_id,
                                        name: self.wsyms.len,
                                        generic_params: 0..0,
                                        init: Box::new(len_expr),
                                        body: Box::new(inner),
                                    },
                                    ty: Type::Unit,
                                    effects: eff,
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                            },
                            ty: Type::Unit,
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Array { elem, len } => {
                let wb_id = self.fresh_bid();
                let arr_id = self.fresh_bid();
                let wb_sym = self.wsyms.wb;
                let buf_sym = self.wsyms.buf;
                let wb_ty = self.wb_ty();
                let wb_v = || Self::make_var(wb_id, wb_sym, wb_ty.clone(), span, origin);
                let arr_v = || Self::make_var(arr_id, buf_sym, ty.clone(), span, origin);
                let mut stmts = Vec::with_capacity(*len as usize + 1);
                for idx in 0..*len {
                    let elem_ref = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::ArrayRef,
                            args: vec![
                                arr_v(),
                                TypedExpr {
                                    kind: TypedExprKind::Lit(TypedLiteral::UInt(idx as u64, IntWidth::USize)),
                                    ty: Type::Int(IntWidth::USize),
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span,
                                    origin,
                                },
                            ],
                            type_args: Vec::new(),
                        },
                        ty: (**elem).clone(),
                        effects: EffectSet::RAISE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    stmts.push(self.emit_ser(wb_v(), elem_ref, elem, span, origin));
                }
                stmts.push(TypedExpr {
                    kind: TypedExprKind::Lit(TypedLiteral::Unit),
                    ty: Type::Unit,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                });
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wb_id,
                        name: self.wsyms.wb,
                        generic_params: 0..0,
                        init: Box::new(wb),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: arr_id,
                                name: self.wsyms.buf,
                                generic_params: 0..0,
                                init: Box::new(val),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Begin(stmts),
                                    ty: Type::Unit,
                                    effects: eff,
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                            },
                            ty: Type::Unit,
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Named { def, .. } => {
                let (fn_id, fn_sym) = self.ensure_nominal_ser_fn(*def, span, origin);
                let fn_ty = Type::Fn {
                    params: vec![self.wb_ty(), ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: EffectRow::concrete(eff),
                };
                TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(Self::make_var(fn_id, fn_sym, fn_ty, span, origin)),
                        args: vec![wb, val],
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            _ => unreachable!("non-serializable type passed to emit_ser: {ty:?}"),
        }
    }

    fn emit_deser(
        &mut self,
        wr: TypedExpr,
        ty: &Type,
        span: flisp_common::Span,
        origin: flisp_common::OriginId,
    ) -> TypedExpr {
        let eff = EffectSet::ALLOC.union(EffectSet::READ).union(EffectSet::WRITE).union(EffectSet::RAISE);
        match ty {
            Type::Unit => TypedExpr {
                kind: TypedExprKind::Lit(TypedLiteral::Unit),
                ty: Type::Unit,
                effects: EffectSet::PURE,
                is_tail: false,
                span,
                origin,
            },
            Type::Bool => {
                let b = self.call_helper("__wr_u8!", vec![wr], Type::Int(IntWidth::U8), eff, span, origin);
                TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::Ne,
                        args: vec![
                            b,
                            TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::U8)),
                                ty: Type::Int(IntWidth::U8),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            },
                        ],
                        type_args: Vec::new(),
                    },
                    ty: Type::Bool,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Char => {
                let u = self.call_helper("__wr_u32!", vec![wr], Type::Int(IntWidth::U32), eff, span, origin);
                TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::U32ToChar, args: vec![u], type_args: Vec::new() },
                    ty: Type::Char,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Int(w) => match w {
                IntWidth::I8 | IntWidth::U8 => {
                    let u = self.call_helper("__wr_u8!", vec![wr], Type::Int(IntWidth::U8), eff, span, origin);
                    Self::make_int_cast(u, *w, span, origin)
                }
                IntWidth::I16 | IntWidth::U16 | IntWidth::I32 | IntWidth::U32 => {
                    let u = self.call_helper("__wr_u32!", vec![wr], Type::Int(IntWidth::U32), eff, span, origin);
                    Self::make_int_cast(u, *w, span, origin)
                }
                IntWidth::I64 | IntWidth::U64 | IntWidth::ISize | IntWidth::USize => {
                    let u = self.call_helper("__wr_u64!", vec![wr], Type::Int(IntWidth::U64), eff, span, origin);
                    Self::make_int_cast(u, *w, span, origin)
                }
            },
            Type::Float(FloatWidth::F32) => {
                let u = self.call_helper("__wr_u32!", vec![wr], Type::Int(IntWidth::U32), eff, span, origin);
                TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BitcastU32ToF32, args: vec![u], type_args: Vec::new() },
                    ty: Type::Float(FloatWidth::F32),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Float(FloatWidth::F64) => {
                let u = self.call_helper("__wr_u64!", vec![wr], Type::Int(IntWidth::U64), eff, span, origin);
                TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BitcastU64ToF64, args: vec![u], type_args: Vec::new() },
                    ty: Type::Float(FloatWidth::F64),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::String => self.call_helper("__wr_str!", vec![wr], Type::String, eff, span, origin),
            Type::BigInt => {
                let s = self.call_helper("__wr_str!", vec![wr], Type::String, eff, span, origin);
                self.call_helper("__str_to_bigint", vec![s], Type::BigInt, eff, span, origin)
            }
            Type::Any => self.call_helper("__wr_any!", vec![wr], Type::Any, eff, span, origin),
            Type::Named { def, .. } if *def == self.chan_tid => {
                let wr_id = self.fresh_bid();
                let cap_id = self.fresh_bid();
                let wid_id = self.fresh_bid();
                let wr_v = || Self::make_var(wr_id, self.wsyms.wr, self.wr_ty(), span, origin);
                let cap_r = Self::make_int_cast(self.call_helper("__wr_u64!", vec![wr_v()], Type::Int(IntWidth::U64), eff, span, origin), IntWidth::USize, span, origin);
                let wid_r = Self::make_int_cast(self.call_helper("__wr_u64!", vec![wr_v()], Type::Int(IntWidth::U64), eff, span, origin), IntWidth::I64, span, origin);
                let mk = self.call_helper(
                    "__conc_wasm_chan_from_id",
                    vec![
                        Self::make_var(cap_id, self.wsyms.len, Type::Int(IntWidth::USize), span, origin),
                        Self::make_var(wid_id, self.wsyms.val, Type::Int(IntWidth::I64), span, origin),
                    ],
                    self.chan_ty(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wr_id,
                        name: self.wsyms.wr,
                        generic_params: 0..0,
                        init: Box::new(wr),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: cap_id,
                                name: self.wsyms.len,
                                generic_params: 0..0,
                                init: Box::new(cap_r),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Let {
                                        id: wid_id,
                                        name: self.wsyms.val,
                                        generic_params: 0..0,
                                        init: Box::new(wid_r),
                                        body: Box::new(mk),
                                    },
                                    ty: self.chan_ty(),
                                    effects: eff,
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                            },
                            ty: self.chan_ty(),
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: self.chan_ty(),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::FrozenBuffer(elem) => {
                let wr_id = self.fresh_bid();
                let len_id = self.fresh_bid();
                let buf_id = self.fresh_bid();
                let loop_id = self.fresh_bid();
                let i_id = self.fresh_bid();
                let buf_ty = Type::Buffer(elem.clone());
                let wr_sym = self.wsyms.wr;
                let len_sym = self.wsyms.len;
                let buf_sym = self.wsyms.buf;
                let idx_sym = self.wsyms.idx;
                let wr_ty = self.wr_ty();
                let wr_v = || Self::make_var(wr_id, wr_sym, wr_ty.clone(), span, origin);
                let len_v = || Self::make_var(len_id, len_sym, Type::Int(IntWidth::USize), span, origin);
                let buf_v = || Self::make_var(buf_id, buf_sym, buf_ty.clone(), span, origin);
                let i_v = || Self::make_var(i_id, idx_sym, Type::Int(IntWidth::USize), span, origin);
                let row = EffectRow::concrete(eff);
                let loop_ty = Type::Fn {
                    params: vec![Type::Int(IntWidth::USize)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: row.clone(),
                };
                let elem_d = self.emit_deser(wr_v(), elem, span, origin);
                let set_e = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BufSet, args: vec![buf_v(), i_v(), elem_d], type_args: Vec::new() },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let next_i = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::IntAdd,
                        args: vec![
                            i_v(),
                            TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::USize)),
                                ty: Type::Int(IntWidth::USize),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            },
                        ],
                        type_args: Vec::new(),
                    },
                    ty: Type::Int(IntWidth::USize),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let rec_call = TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(Self::make_var(loop_id, self.wsyms.loop_fn, loop_ty.clone(), span, origin)),
                        args: vec![next_i],
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: true,
                    span,
                    origin,
                };
                let cond = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::Lt, args: vec![i_v(), len_v()], type_args: Vec::new() },
                    ty: Type::Bool,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let loop_fn = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: vec![TypedParam { id: i_id, name: self.wsyms.idx, ty: Type::Int(IntWidth::USize), span }],
                        ret_ty: Type::Unit,
                        effect_row: row,
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::If {
                                cond: Box::new(cond),
                                then_branch: Box::new(TypedExpr {
                                    kind: TypedExprKind::Begin(vec![set_e, rec_call]),
                                    ty: Type::Unit,
                                    effects: eff,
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
                            effects: eff,
                            is_tail: true,
                            span,
                            origin,
                        }),
                    },
                    ty: loop_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let call0 = TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(Self::make_var(loop_id, self.wsyms.loop_fn, loop_ty.clone(), span, origin)),
                        args: vec![TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                            ty: Type::Int(IntWidth::USize),
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        }],
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let frozen = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BufFreeze, args: vec![buf_v()], type_args: Vec::new() },
                    ty: ty.clone(),
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let mk_buf = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::BufNewZeroed, args: vec![len_v()], type_args: Vec::new() },
                    ty: buf_ty,
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let len_read = Self::make_int_cast(self.call_helper("__wr_u32!", vec![wr_v()], Type::Int(IntWidth::U32), eff, span, origin), IntWidth::USize, span, origin);
                let fill_and_freeze = TypedExpr {
                    kind: TypedExprKind::Begin(vec![
                        TypedExpr {
                            kind: TypedExprKind::LetRec {
                                bindings: vec![(loop_id, self.wsyms.loop_fn, loop_ty, loop_fn)],
                                body: Box::new(call0),
                            },
                            ty: Type::Unit,
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        },
                        frozen,
                    ]),
                    ty: ty.clone(),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                };
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wr_id,
                        name: self.wsyms.wr,
                        generic_params: 0..0,
                        init: Box::new(wr),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: len_id,
                                name: self.wsyms.len,
                                generic_params: 0..0,
                                init: Box::new(len_read),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Let {
                                        id: buf_id,
                                        name: self.wsyms.buf,
                                        generic_params: 0..0,
                                        init: Box::new(mk_buf),
                                        body: Box::new(fill_and_freeze),
                                    },
                                    ty: ty.clone(),
                                    effects: eff,
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                            },
                            ty: ty.clone(),
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: ty.clone(),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Array { elem, len } => {
                let wr_id = self.fresh_bid();
                let arr_id = self.fresh_bid();
                let wr_sym = self.wsyms.wr;
                let buf_sym = self.wsyms.buf;
                let wr_ty = self.wr_ty();
                let wr_v = || Self::make_var(wr_id, wr_sym, wr_ty.clone(), span, origin);
                let arr_v = || Self::make_var(arr_id, buf_sym, ty.clone(), span, origin);
                let first = self.emit_deser(wr_v(), elem, span, origin);
                let mk_arr = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::MakeArray, args: vec![first], type_args: Vec::new() },
                    ty: ty.clone(),
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let mut stmts = Vec::with_capacity(*len as usize);
                for idx in 1..*len {
                    let e = self.emit_deser(wr_v(), elem, span, origin);
                    stmts.push(TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::ArraySet,
                            args: vec![
                                arr_v(),
                                TypedExpr {
                                    kind: TypedExprKind::Lit(TypedLiteral::UInt(idx as u64, IntWidth::USize)),
                                    ty: Type::Int(IntWidth::USize),
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span,
                                    origin,
                                },
                                e,
                            ],
                            type_args: Vec::new(),
                        },
                        ty: Type::Unit,
                        effects: eff,
                        is_tail: false,
                        span,
                        origin,
                    });
                }
                stmts.push(arr_v());
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wr_id,
                        name: self.wsyms.wr,
                        generic_params: 0..0,
                        init: Box::new(wr),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: arr_id,
                                name: self.wsyms.buf,
                                generic_params: 0..0,
                                init: Box::new(mk_arr),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Begin(stmts),
                                    ty: ty.clone(),
                                    effects: eff,
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                            },
                            ty: ty.clone(),
                            effects: eff,
                            is_tail: false,
                            span,
                            origin,
                        }),
                    },
                    ty: ty.clone(),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            Type::Named { def, .. } => {
                let (fn_id, fn_sym) = self.ensure_nominal_deser_fn(*def, span, origin);
                let fn_ty = Type::Fn {
                    params: vec![self.wr_ty()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(ty.clone()),
                    effects: EffectRow::concrete(eff),
                };
                TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(Self::make_var(fn_id, fn_sym, fn_ty, span, origin)),
                        args: vec![wr],
                    },
                    ty: ty.clone(),
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            _ => unreachable!("non-serializable type passed to emit_deser: {ty:?}"),
        }
    }

    fn build_wasm_worker_entry(&mut self, span: flisp_common::Span, origin: flisp_common::OriginId) -> TypedDef {
        let fn_id = self.fresh_bid();
        let site_param_id = self.fresh_bid();
        let raw_id = self.fresh_bid();
        let wr_id = self.fresh_bid();
        let wb_id = self.fresh_bid();
        let eff = EffectSet::TOP.without(EffectSet::SUSPEND);
        let sites = std::mem::take(&mut self.wasm_iso_sites);

        let wr_sym = self.wsyms.wr;
        let wb_sym = self.wsyms.wb;
        let wr_ty = self.wr_ty();
        let wb_ty = self.wb_ty();
        let wr_v = || Self::make_var(wr_id, wr_sym, wr_ty.clone(), span, origin);
        let wb_v = || Self::make_var(wb_id, wb_sym, wb_ty.clone(), span, origin);

        let mut dispatch = TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Unit),
            ty: Type::Unit,
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        for site in sites.into_iter().rev() {
            let s_span = site.span;
            let s_origin = site.origin;
            let res_id = self.fresh_bid();
            let err_id = self.fresh_bid();
            let mut rename_map = HashMap::new();
            let mut fv_desers = Vec::with_capacity(site.free_vars.len());
            for (old_id, nm, fty) in site.free_vars {
                let new_id = self.fresh_bid();
                rename_map.insert(old_id, new_id);
                let deser_e = self.emit_deser(wr_v(), &fty, s_span, s_origin);
                fv_desers.push((new_id, nm, deser_e));
            }
            let mut body_e = site.body;
            alpha_rename_expr(&mut body_e, &mut rename_map, &mut || self.fresh_bid());
            let ser_res = self.emit_ser(
                wb_v(),
                Self::make_var(res_id, self.wsyms.res, site.ret_ty.clone(), s_span, s_origin),
                &site.ret_ty,
                s_span,
                s_origin,
            );
            let write_ok_tag = self.call_helper(
                "__wb_u8!",
                vec![
                    wb_v(),
                    TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::U8)),
                        ty: Type::Int(IntWidth::U8),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span: s_span,
                        origin: s_origin,
                    },
                ],
                Type::Unit,
                eff,
                s_span,
                s_origin,
            );
            let mut ok_block = TypedExpr {
                kind: TypedExprKind::Let {
                    id: res_id,
                    name: self.wsyms.res,
                    generic_params: 0..0,
                    init: Box::new(body_e),
                    body: Box::new(TypedExpr {
                        kind: TypedExprKind::Begin(vec![write_ok_tag, ser_res]),
                        ty: Type::Unit,
                        effects: eff,
                        is_tail: false,
                        span: s_span,
                        origin: s_origin,
                    }),
                },
                ty: Type::Unit,
                effects: eff,
                is_tail: false,
                span: s_span,
                origin: s_origin,
            };
            for (fid, nm, deser_e) in fv_desers.into_iter().rev() {
                ok_block = TypedExpr {
                    kind: TypedExprKind::Let {
                        id: fid,
                        name: nm,
                        generic_params: 0..0,
                        init: Box::new(deser_e),
                        body: Box::new(ok_block),
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail: false,
                    span: s_span,
                    origin: s_origin,
                };
            }
            let write_iso_err = self.call_helper(
                "__wb_iso_err!",
                vec![wb_v(), Self::make_var(err_id, self.wsyms.err, Type::Any, s_span, s_origin)],
                Type::Unit,
                eff,
                s_span,
                s_origin,
            );
            let try_site = TypedExpr {
                kind: TypedExprKind::Try {
                    body: Box::new(ok_block),
                    err_id,
                    err_name: self.wsyms.err,
                    err_ty: Type::Any,
                    handler: Box::new(write_iso_err),
                },
                ty: Type::Unit,
                effects: eff,
                is_tail: false,
                span: s_span,
                origin: s_origin,
            };
            let cond = TypedExpr {
                kind: TypedExprKind::Intrinsic {
                    op: Intrinsic::Eq,
                    args: vec![
                        Self::make_var(site_param_id, self.wsyms.site_id, Type::Int(IntWidth::I64), s_span, s_origin),
                        TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::Int(i128::from(site.site_id), IntWidth::I64)),
                            ty: Type::Int(IntWidth::I64),
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span: s_span,
                            origin: s_origin,
                        },
                    ],
                    type_args: Vec::new(),
                },
                ty: Type::Bool,
                effects: EffectSet::PURE,
                is_tail: false,
                span: s_span,
                origin: s_origin,
            };
            dispatch = TypedExpr {
                kind: TypedExprKind::If {
                    cond: Box::new(cond),
                    then_branch: Box::new(try_site),
                    else_branch: Box::new(dispatch),
                },
                ty: Type::Unit,
                effects: eff,
                is_tail: false,
                span: s_span,
                origin: s_origin,
            };
        }

        let payload_call = TypedExpr {
            kind: TypedExprKind::Intrinsic { op: Intrinsic::WasmIsoPayload, args: Vec::new(), type_args: Vec::new() },
            ty: Self::buf_u8_ty(),
            effects: eff,
            is_tail: false,
            span,
            origin,
        };
        let wr_init = self.call_helper(
            "__wr_new",
            vec![
                Self::make_var(raw_id, self.wsyms.raw, Self::buf_u8_ty(), span, origin),
                TypedExpr {
                    kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                    ty: Type::Int(IntWidth::USize),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                },
            ],
            self.wr_ty(),
            EffectSet::ALLOC,
            span,
            origin,
        );
        let wb_init = self.call_helper("__wb_new", Vec::new(), self.wb_ty(), EffectSet::ALLOC, span, origin);
        let finish_call = self.call_helper("__wb_finish", vec![wb_v()], Self::buf_u8_ty(), eff, span, origin);
        let send_res = TypedExpr {
            kind: TypedExprKind::Intrinsic { op: Intrinsic::WasmIsoResult, args: vec![finish_call], type_args: Vec::new() },
            ty: Type::Unit,
            effects: eff,
            is_tail: false,
            span,
            origin,
        };
        let ret_zero = TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Int(0, IntWidth::I64)),
            ty: Type::Int(IntWidth::I64),
            effects: EffectSet::PURE,
            is_tail: true,
            span,
            origin,
        };
        let body = TypedExpr {
            kind: TypedExprKind::Let {
                id: raw_id,
                name: self.wsyms.raw,
                generic_params: 0..0,
                init: Box::new(payload_call),
                body: Box::new(TypedExpr {
                    kind: TypedExprKind::Let {
                        id: wr_id,
                        name: self.wsyms.wr,
                        generic_params: 0..0,
                        init: Box::new(wr_init),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::Let {
                                id: wb_id,
                                name: self.wsyms.wb,
                                generic_params: 0..0,
                                init: Box::new(wb_init),
                                body: Box::new(TypedExpr {
                                    kind: TypedExprKind::Begin(vec![dispatch, send_res, ret_zero]),
                                    ty: Type::Int(IntWidth::I64),
                                    effects: eff,
                                    is_tail: true,
                                    span,
                                    origin,
                                }),
                            },
                            ty: Type::Int(IntWidth::I64),
                            effects: eff,
                            is_tail: true,
                            span,
                            origin,
                        }),
                    },
                    ty: Type::Int(IntWidth::I64),
                    effects: eff,
                    is_tail: true,
                    span,
                    origin,
                }),
            },
            ty: Type::Int(IntWidth::I64),
            effects: eff,
            is_tail: true,
            span,
            origin,
        };

        let non_cap_eff = eff.without(EffectSet::CAPTURE);
        let cap_eff = EffectSet::TOP.without(EffectSet::SUSPEND);
        let inner_row = EffectRow::concrete(cap_eff);
        let boxed_body = Self::box_any(body);
        let worker_thunk = TypedExpr {
            kind: TypedExprKind::Fn {
                params: Vec::new(),
                ret_ty: Type::Any,
                effect_row: inner_row.clone(),
                body: Box::new(boxed_body),
            },
            ty: Type::Fn {
                params: Vec::new(),
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Any),
                effects: inner_row,
            },
            effects: EffectSet::ALLOC,
            is_tail: false,
            span,
            origin,
        };
        let run_call = self.call_helper(
            "__conc_run_main",
            vec![worker_thunk],
            Type::Any,
            non_cap_eff,
            span,
            origin,
        );
        let delimited_body = Self::unbox_any(run_call, Type::Int(IntWidth::I64));

        let row = EffectRow::concrete(non_cap_eff);
        let fn_ty = Type::Fn {
            params: vec![Type::Int(IntWidth::I64)],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Int(IntWidth::I64)),
            effects: row.clone(),
        };
        TypedDef {
            id: fn_id,
            name: self.wsyms.worker_entry,
            exported: true,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: fn_ty.clone(),
            effects: EffectSet::PURE,
            init: TypedExpr {
                kind: TypedExprKind::Fn {
                    params: vec![TypedParam {
                        id: site_param_id,
                        name: self.wsyms.site_id,
                        ty: Type::Int(IntWidth::I64),
                        span,
                    }],
                    ret_ty: Type::Int(IntWidth::I64),
                    effect_row: row,
                    body: Box::new(delimited_body),
                },
                ty: fn_ty,
                effects: EffectSet::PURE,
                is_tail: false,
                span,
                origin,
            },
            span,
        }
    }

    fn promote_effects(eff: EffectSet) -> EffectSet {
        if eff.contains(Effect::Suspend) {
            eff.without(EffectSet::SUSPEND).union(EffectSet::CAPTURE)
        } else {
            eff
        }
    }

    fn promote_row(row: &EffectRow) -> EffectRow {
        if row.concrete.contains(Effect::Suspend) {
            EffectRow {
                concrete: Self::promote_effects(row.concrete),
                vars: row.vars.clone(),
            }
        } else {
            row.clone()
        }
    }

    fn rewrite_type(&self, ty: &Type) -> Type {
        match ty {
            Type::Task(_) => self.fiber_ty(),
            Type::TaskScope => self.scope_ty(),
            Type::Channel(_) => self.chan_ty(),
            Type::Cell(t) => Type::Cell(Box::new(self.rewrite_type(t))),
            Type::Buffer(t) => Type::Buffer(Box::new(self.rewrite_type(t))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(self.rewrite_type(elem)), len: *len },
            Type::Slice(t) => Type::Slice(Box::new(self.rewrite_type(t))),
            Type::ReadSlice(t) => Type::ReadSlice(Box::new(self.rewrite_type(t))),
            Type::FrozenBuffer(t) => Type::FrozenBuffer(Box::new(self.rewrite_type(t))),
            Type::ScratchSlice { elem, region } => {
                Type::ScratchSlice { elem: Box::new(self.rewrite_type(elem)), region: *region }
            }
            Type::Continuation(t) => Type::Continuation(Box::new(self.rewrite_type(t))),
            Type::Named { def, args } => {
                Type::Named { def: *def, args: args.iter().map(|a| self.rewrite_type(a)).collect() }
            }
            Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
                params: params.iter().map(|p| self.rewrite_type(p)).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(self.rewrite_type(r))),
                ret: Box::new(self.rewrite_type(ret)),
                effects: Self::promote_row(effects),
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

    fn call_helper(&self, name: &str, args: Vec<TypedExpr>, ret_ty: Type, effects: EffectSet, span: flisp_common::Span, origin: flisp_common::OriginId) -> TypedExpr {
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
        if target_ty == Type::Unit {
            return TypedExpr {
                kind: TypedExprKind::Begin(vec![
                    e,
                    TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::Unit),
                        ty: Type::Unit,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    },
                ]),
                ty: Type::Unit,
                effects: eff,
                is_tail: false,
                span,
                origin,
            };
        }
        TypedExpr {
            kind: TypedExprKind::Expect { target_ty: target_ty.clone(), value: Box::new(e) },
            ty: target_ty,
            effects: eff,
            is_tail: false,
            span,
            origin,
        }
    }

    fn wrap_thunk_to_any(&self, thunk: TypedExpr) -> TypedExpr {
        let span = thunk.span;
        let origin = thunk.origin;
        let ret_ty = match &thunk.ty {
            Type::Fn { ret, .. } => (**ret).clone(),
            _ => Type::Any,
        };
        let eff_call = match &thunk.ty {
            Type::Fn { effects, .. } => Self::promote_effects(effects.upper_bound()),
            _ => EffectSet::TOP.without(EffectSet::SUSPEND),
        };
        let call = TypedExpr {
            kind: TypedExprKind::App { callee: Box::new(thunk), args: Vec::new() },
            ty: ret_ty,
            effects: eff_call,
            is_tail: false,
            span,
            origin,
        };
        let boxed = Self::box_any(call);
        let row = EffectRow::concrete(EffectSet::TOP.without(EffectSet::SUSPEND));
        TypedExpr {
            kind: TypedExprKind::Fn {
                params: Vec::new(),
                ret_ty: Type::Any,
                effect_row: row.clone(),
                body: Box::new(boxed),
            },
            ty: Type::Fn {
                params: Vec::new(),
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Any),
                effects: row,
            },
            effects: EffectSet::ALLOC,
            is_tail: false,
            span,
            origin,
        }
    }

    fn rewrite_expr(&mut self, expr: TypedExpr) -> TypedExpr {
        let span = expr.span;
        let origin = expr.origin;
        let is_tail = expr.is_tail;
        let orig_ty = expr.ty;
        let new_ty = self.rewrite_type(&orig_ty);
        let new_eff = Self::promote_effects(expr.effects);
        let cap_eff = EffectSet::TOP.without(EffectSet::SUSPEND);

        match expr.kind {
            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => {
                let r_body = self.rewrite_expr(*body);
                let boxed_body = Self::box_any(r_body);
                let row = EffectRow::concrete(cap_eff);
                let scope_ty = self.scope_ty();
                let lam = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: vec![TypedParam { id: scope_id, name: scope_name, ty: scope_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: row.clone(),
                        body: Box::new(boxed_body),
                    },
                    ty: Type::Fn {
                        params: vec![scope_ty],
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
                let called = self.call_helper("__conc_scope_run", vec![lam], Type::Any, cap_eff, span, origin);
                Self::unbox_any(called, new_ty)
            }
            TypedExprKind::Intrinsic { op, args, type_args } => {
                let orig_arg_tys: Vec<Type> = args.iter().map(|a| a.ty.clone()).collect();
                let mut r_args: Vec<TypedExpr> = args.into_iter().map(|a| self.rewrite_expr(a)).collect();
                match op {
                    Intrinsic::SpawnIsolate => {
                        let thunk = r_args.remove(0);
                        if self.wasm_iso_mode {
                            let orig_unrewritten_ret_ty = match &orig_ty {
                                Type::Task(r) => (**r).clone(),
                                _ => Type::Any,
                            };
                            let orig_ret_ty = self.rewrite_type(&orig_unrewritten_ret_ty);
                            let resolved_thunk = match &thunk.kind {
                                TypedExprKind::Var { id, .. } => {
                                    self.let_known_thunks.get(id).cloned().unwrap_or(thunk)
                                }
                                _ => thunk,
                            };
                            let extracted = match resolved_thunk.kind {
                                TypedExprKind::Fn { ref params, .. } if params.is_empty() => {
                                    if let TypedExprKind::Fn { effect_row, body, .. } = resolved_thunk.kind {
                                        let mut bound = HashSet::new();
                                        let mut fvs = Vec::new();
                                        let mut seen = HashSet::new();
                                        collect_free_vars(&body, &mut bound, &self.top_level_defs, &mut fvs, &mut seen);
                                        let mut vis = HashSet::new();
                                        let ok = self.is_wasm_serializable(&orig_unrewritten_ret_ty, &mut vis)
                                            && fvs.iter().all(|(bid, _, t)| {
                                                let pre_ty = self.orig_binding_types.get(bid).unwrap_or(t);
                                                let mut v = HashSet::new();
                                                self.is_wasm_serializable(pre_ty, &mut v)
                                            });
                                        if ok {
                                            Ok((fvs, *body))
                                        } else {
                                            Err(TypedExpr {
                                                kind: TypedExprKind::Fn {
                                                    params: Vec::new(),
                                                    ret_ty: orig_ret_ty.clone(),
                                                    effect_row,
                                                    body,
                                                },
                                                ty: resolved_thunk.ty,
                                                effects: resolved_thunk.effects,
                                                is_tail: false,
                                                span,
                                                origin,
                                            })
                                        }
                                    } else {
                                        unreachable!()
                                    }
                                }
                                TypedExprKind::Var { id, .. } if self.top_level_defs.contains(&id) => {
                                    let mut vis = HashSet::new();
                                    if self.is_wasm_serializable(&orig_unrewritten_ret_ty, &mut vis) {
                                        let call = TypedExpr {
                                            kind: TypedExprKind::App { callee: Box::new(resolved_thunk), args: Vec::new() },
                                            ty: orig_ret_ty.clone(),
                                            effects: cap_eff,
                                            is_tail: false,
                                            span,
                                            origin,
                                        };
                                        Ok((Vec::new(), call))
                                    } else {
                                        Err(resolved_thunk)
                                    }
                                }
                                _ => Err(resolved_thunk),
                            };
                            match extracted {
                                Ok((fvs, body)) => {
                                    let site_id = ((u64::from(self.pkg_site_tag) << 32) | (self.wasm_iso_sites.len() as u64)) as i64;
                                    let wb_id = self.fresh_bid();
                                    let wb_sym = self.wsyms.wb;
                                    let wb_ty = self.wb_ty();
                                    let wb_v = || Self::make_var(wb_id, wb_sym, wb_ty.clone(), span, origin);
                                    let mut ser_stmts = Vec::with_capacity(fvs.len() + 1);
                                    for (bid, nm, fty) in &fvs {
                                        let fv_e = Self::make_var(*bid, *nm, fty.clone(), span, origin);
                                        ser_stmts.push(self.emit_ser(wb_v(), fv_e, fty, span, origin));
                                    }
                                    let payload_e = self.call_helper("__wb_finish", vec![wb_v()], Self::buf_u8_ty(), cap_eff, span, origin);
                                    ser_stmts.push(payload_e);
                                    let build_payload = TypedExpr {
                                        kind: TypedExprKind::Let {
                                            id: wb_id,
                                            name: self.wsyms.wb,
                                            generic_params: 0..0,
                                            init: Box::new(self.call_helper("__wb_new", Vec::new(), self.wb_ty(), EffectSet::ALLOC, span, origin)),
                                            body: Box::new(TypedExpr {
                                                kind: TypedExprKind::Begin(ser_stmts),
                                                ty: Self::buf_u8_ty(),
                                                effects: cap_eff,
                                                is_tail: false,
                                                span,
                                                origin,
                                            }),
                                        },
                                        ty: Self::buf_u8_ty(),
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    // Decoder closure: (fn ((raw (Buffer U8))) Any ...)
                                    let raw_p = self.fresh_bid();
                                    let wr_id = self.fresh_bid();
                                    let wr_sym = self.wsyms.wr;
                                    let wr_ty = self.wr_ty();
                                    let wr_v = || Self::make_var(wr_id, wr_sym, wr_ty.clone(), span, origin);
                                    let tag_id = self.fresh_bid();
                                    let tag_sym = self.wsyms.tag;
                                    let tag_v = || Self::make_var(tag_id, tag_sym, Type::Int(IntWidth::U8), span, origin);
                                    let ok_flag = self.call_helper("__wr_u8!", vec![wr_v()], Type::Int(IntWidth::U8), cap_eff, span, origin);
                                    let deser_ok = Self::box_any(self.emit_deser(wr_v(), &orig_ret_ty, span, origin));
                                    let deser_err = self.call_helper("__wr_raise_iso_err", vec![tag_v(), wr_v()], Type::Any, cap_eff, span, origin);
                                    let dec_if = TypedExpr {
                                        kind: TypedExprKind::If {
                                            cond: Box::new(TypedExpr {
                                                kind: TypedExprKind::Intrinsic {
                                                    op: Intrinsic::Eq,
                                                    args: vec![
                                                        tag_v(),
                                                        TypedExpr {
                                                            kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::U8)),
                                                            ty: Type::Int(IntWidth::U8),
                                                            effects: EffectSet::PURE,
                                                            is_tail: false,
                                                            span,
                                                            origin,
                                                        },
                                                    ],
                                                    type_args: Vec::new(),
                                                },
                                                ty: Type::Bool,
                                                effects: EffectSet::PURE,
                                                is_tail: false,
                                                span,
                                                origin,
                                            }),
                                            then_branch: Box::new(deser_ok),
                                            else_branch: Box::new(deser_err),
                                        },
                                        ty: Type::Any,
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    let dec_body = TypedExpr {
                                        kind: TypedExprKind::Let {
                                            id: wr_id,
                                            name: self.wsyms.wr,
                                            generic_params: 0..0,
                                            init: Box::new(self.call_helper(
                                                "__wr_new",
                                                vec![
                                                    Self::make_var(raw_p, self.wsyms.raw, Self::buf_u8_ty(), span, origin),
                                                    TypedExpr {
                                                        kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                                                        ty: Type::Int(IntWidth::USize),
                                                        effects: EffectSet::PURE,
                                                        is_tail: false,
                                                        span,
                                                        origin,
                                                    },
                                                ],
                                                self.wr_ty(),
                                                EffectSet::ALLOC,
                                                span,
                                                origin,
                                            )),
                                            body: Box::new(TypedExpr {
                                                kind: TypedExprKind::Let {
                                                    id: tag_id,
                                                    name: self.wsyms.tag,
                                                    generic_params: 0..0,
                                                    init: Box::new(ok_flag),
                                                    body: Box::new(dec_if),
                                                },
                                                ty: Type::Any,
                                                effects: cap_eff,
                                                is_tail: false,
                                                span,
                                                origin,
                                            }),
                                        },
                                        ty: Type::Any,
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    let dec_eff = EffectSet::ALLOC
                                        .union(EffectSet::READ)
                                        .union(EffectSet::WRITE)
                                        .union(EffectSet::RAISE);
                                    let dec_row = EffectRow::concrete(dec_eff);
                                    let dec_fn = TypedExpr {
                                        kind: TypedExprKind::Fn {
                                            params: vec![TypedParam { id: raw_p, name: self.wsyms.raw, ty: Self::buf_u8_ty(), span }],
                                            ret_ty: Type::Any,
                                            effect_row: dec_row.clone(),
                                            body: Box::new(dec_body),
                                        },
                                        ty: Type::Fn {
                                            params: vec![Self::buf_u8_ty()],
                                            arity: FnArity::default(),
                                            rest: None,
                                            ret: Box::new(Type::Any),
                                            effects: dec_row,
                                        },
                                        effects: EffectSet::ALLOC,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    self.wasm_iso_sites.push(WasmIsoSite {
                                        site_id,
                                        free_vars: fvs,
                                        ret_ty: orig_ret_ty,
                                        body,
                                        span,
                                        origin,
                                    });
                                    let site_lit = TypedExpr {
                                        kind: TypedExprKind::Lit(TypedLiteral::Int(i128::from(site_id), IntWidth::I64)),
                                        ty: Type::Int(IntWidth::I64),
                                        effects: EffectSet::PURE,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    return self.call_helper(
                                        "__conc_wasm_spawn_isolate",
                                        vec![site_lit, build_payload, dec_fn],
                                        self.fiber_ty(),
                                        cap_eff,
                                        span,
                                        origin,
                                    );
                                }
                                Err(fallback_thunk) => {
                                    let wrapped = self.wrap_thunk_to_any(fallback_thunk);
                                    return self.call_helper("__conc_spawn", vec![wrapped], self.fiber_ty(), cap_eff, span, origin);
                                }
                            }
                        }
                        let wrapped = self.wrap_thunk_to_any(thunk);
                        self.call_helper("__conc_spawn_isolate", vec![wrapped], self.fiber_ty(), cap_eff, span, origin)
                    }
                    Intrinsic::SpawnTask => {
                        let thunk = r_args.remove(0);
                        let wrapped = self.wrap_thunk_to_any(thunk);
                        self.call_helper("__conc_spawn", vec![wrapped], self.fiber_ty(), cap_eff, span, origin)
                    }
                    Intrinsic::ScopeSpawn => {
                        let scope = r_args.remove(0);
                        let thunk = r_args.remove(0);
                        let wrapped = self.wrap_thunk_to_any(thunk);
                        self.call_helper("__conc_scope_spawn", vec![scope, wrapped], self.fiber_ty(), cap_eff, span, origin)
                    }
                    Intrinsic::TaskAwait => {
                        let called = self.call_helper("__conc_await", r_args, Type::Any, cap_eff, span, origin);
                        Self::unbox_any(called, new_ty)
                    }
                    Intrinsic::TaskYield => {
                        self.call_helper("__conc_yield", Vec::new(), Type::Unit, cap_eff, span, origin)
                    }
                    Intrinsic::SleepMs => {
                        self.call_helper("__conc_sleep_ms", r_args, Type::Unit, cap_eff, span, origin)
                    }
                    Intrinsic::TaskCancel => {
                        self.call_helper(
                            "__conc_task_cancel",
                            r_args,
                            Type::Unit,
                            EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC).union(EffectSet::RAISE),
                            span,
                            origin,
                        )
                    }
                    Intrinsic::CheckCancelled => {
                        self.call_helper("__conc_check_cancelled", Vec::new(), Type::Unit, EffectSet::READ.union(EffectSet::RAISE), span, origin)
                    }
                    Intrinsic::ScopeCancel => {
                        self.call_helper(
                            "__conc_scope_cancel",
                            r_args,
                            Type::Unit,
                            EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC).union(EffectSet::RAISE),
                            span,
                            origin,
                        )
                    }
                    Intrinsic::ScopeCancelled => {
                        self.call_helper("__conc_scope_cancelled", r_args, Type::Bool, EffectSet::READ, span, origin)
                    }
                    Intrinsic::ChanNew => {
                        let cap_arg = if r_args.is_empty() {
                            TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                                ty: Type::Int(IntWidth::USize),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            }
                        } else {
                            let a0 = r_args.remove(0);
                            if a0.ty == Type::Int(IntWidth::USize) {
                                a0
                            } else {
                                TypedExpr {
                                    kind: TypedExprKind::Intrinsic { op: Intrinsic::IntCast, args: vec![a0], type_args: Vec::new() },
                                    ty: Type::Int(IntWidth::USize),
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span,
                                    origin,
                                }
                            }
                        };
                        if self.wasm_iso_mode {
                            if let Type::Channel(elem) = &orig_ty {
                                let mut vis = HashSet::new();
                                if self.is_wasm_serializable(elem, &mut vis) {
                                    return self.call_helper("__conc_wasm_chan_new", vec![cap_arg], self.chan_ty(), cap_eff, span, origin);
                                }
                            }
                        }
                        self.call_helper("__conc_chan_new", vec![cap_arg], self.chan_ty(), EffectSet::ALLOC, span, origin)
                    }
                    Intrinsic::ChanSend => {
                        let ch = r_args.remove(0);
                        let raw_val = r_args.remove(0);
                        if self.wasm_iso_mode {
                            if let Some(Type::Channel(elem)) = orig_arg_tys.first() {
                                let mut vis = HashSet::new();
                                if self.is_wasm_serializable(elem, &mut vis) {
                                    let rew_elem = self.rewrite_type(elem);
                                    let wb_id = self.fresh_bid();
                                    let wb_sym = self.wsyms.wb;
                                    let wb_ty = self.wb_ty();
                                    let wb_v = || Self::make_var(wb_id, wb_sym, wb_ty.clone(), span, origin);
                                    let ser_e = self.emit_ser(wb_v(), raw_val, &rew_elem, span, origin);
                                    let fin = self.call_helper("__wb_finish", vec![wb_v()], Self::buf_u8_ty(), cap_eff, span, origin);
                                    let payload = TypedExpr {
                                        kind: TypedExprKind::Let {
                                            id: wb_id,
                                            name: self.wsyms.wb,
                                            generic_params: 0..0,
                                            init: Box::new(self.call_helper("__wb_new", Vec::new(), self.wb_ty(), EffectSet::ALLOC, span, origin)),
                                            body: Box::new(TypedExpr {
                                                kind: TypedExprKind::Begin(vec![ser_e, fin]),
                                                ty: Self::buf_u8_ty(),
                                                effects: cap_eff,
                                                is_tail: false,
                                                span,
                                                origin,
                                            }),
                                        },
                                        ty: Self::buf_u8_ty(),
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    return self.call_helper("__conc_wasm_chan_send", vec![ch, payload], Type::Unit, cap_eff, span, origin);
                                }
                            }
                        }
                        let val = Self::box_any(raw_val);
                        self.call_helper("__conc_chan_send", vec![ch, val], Type::Unit, cap_eff, span, origin)
                    }
                    Intrinsic::ChanRecv => {
                        if self.wasm_iso_mode {
                            if let Some(Type::Channel(elem)) = orig_arg_tys.first() {
                                let mut vis = HashSet::new();
                                if self.is_wasm_serializable(elem, &mut vis) {
                                    let rew_elem = self.rewrite_type(elem);
                                    let raw_id = self.fresh_bid();
                                    let wr_id = self.fresh_bid();
                                    let got = self.call_helper("__conc_wasm_chan_recv", r_args, Self::buf_u8_ty(), cap_eff, span, origin);
                                    let wr_init = self.call_helper(
                                        "__wr_new",
                                        vec![
                                            Self::make_var(raw_id, self.wsyms.raw, Self::buf_u8_ty(), span, origin),
                                            TypedExpr {
                                                kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::USize)),
                                                ty: Type::Int(IntWidth::USize),
                                                effects: EffectSet::PURE,
                                                is_tail: false,
                                                span,
                                                origin,
                                            },
                                        ],
                                        self.wr_ty(),
                                        EffectSet::ALLOC,
                                        span,
                                        origin,
                                    );
                                    let deser = self.emit_deser(Self::make_var(wr_id, self.wsyms.wr, self.wr_ty(), span, origin), &rew_elem, span, origin);
                                    return TypedExpr {
                                        kind: TypedExprKind::Let {
                                            id: raw_id,
                                            name: self.wsyms.raw,
                                            generic_params: 0..0,
                                            init: Box::new(got),
                                            body: Box::new(TypedExpr {
                                                kind: TypedExprKind::Let {
                                                    id: wr_id,
                                                    name: self.wsyms.wr,
                                                    generic_params: 0..0,
                                                    init: Box::new(wr_init),
                                                    body: Box::new(deser),
                                                },
                                                ty: new_ty,
                                                effects: cap_eff,
                                                is_tail: false,
                                                span,
                                                origin,
                                            }),
                                        },
                                        ty: rew_elem,
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                }
                            }
                        }
                        let called = self.call_helper("__conc_chan_recv", r_args, Type::Any, cap_eff, span, origin);
                        Self::unbox_any(called, new_ty)
                    }
                    Intrinsic::ChanTryRecv => {
                        if self.wasm_iso_mode {
                            if let Some(Type::Channel(elem)) = orig_arg_tys.first() {
                                let mut vis = HashSet::new();
                                if self.is_wasm_serializable(elem, &mut vis) {
                                    let rew_elem = self.rewrite_type(elem);
                                    let raw_id = self.fresh_bid();
                                    let wr_id = self.fresh_bid();
                                    let got = self.call_helper("__conc_wasm_chan_try_recv", r_args, Self::buf_u8_ty(), cap_eff, span, origin);
                                    let tag_byte = TypedExpr {
                                        kind: TypedExprKind::Intrinsic {
                                            op: Intrinsic::BufRef,
                                            args: vec![
                                                Self::make_var(raw_id, self.wsyms.raw, Self::buf_u8_ty(), span, origin),
                                                TypedExpr {
                                                    kind: TypedExprKind::Lit(TypedLiteral::UInt(0, IntWidth::USize)),
                                                    ty: Type::Int(IntWidth::USize),
                                                    effects: EffectSet::PURE,
                                                    is_tail: false,
                                                    span,
                                                    origin,
                                                },
                                            ],
                                            type_args: Vec::new(),
                                        },
                                        ty: Type::Int(IntWidth::U8),
                                        effects: EffectSet::READ.union(EffectSet::RAISE),
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    let has_item = TypedExpr {
                                        kind: TypedExprKind::Intrinsic {
                                            op: Intrinsic::Eq,
                                            args: vec![
                                                tag_byte,
                                                TypedExpr {
                                                    kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::U8)),
                                                    ty: Type::Int(IntWidth::U8),
                                                    effects: EffectSet::PURE,
                                                    is_tail: false,
                                                    span,
                                                    origin,
                                                },
                                            ],
                                            type_args: Vec::new(),
                                        },
                                        ty: Type::Bool,
                                        effects: EffectSet::READ.union(EffectSet::RAISE),
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    let wr_init = self.call_helper(
                                        "__wr_new",
                                        vec![
                                            Self::make_var(raw_id, self.wsyms.raw, Self::buf_u8_ty(), span, origin),
                                            TypedExpr {
                                                kind: TypedExprKind::Lit(TypedLiteral::UInt(1, IntWidth::USize)),
                                                ty: Type::Int(IntWidth::USize),
                                                effects: EffectSet::PURE,
                                                is_tail: false,
                                                span,
                                                origin,
                                            },
                                        ],
                                        self.wr_ty(),
                                        EffectSet::ALLOC,
                                        span,
                                        origin,
                                    );
                                    let deser = Self::box_any(self.emit_deser(
                                        Self::make_var(wr_id, self.wsyms.wr, self.wr_ty(), span, origin),
                                        &rew_elem,
                                        span,
                                        origin,
                                    ));
                                    let some_branch = TypedExpr {
                                        kind: TypedExprKind::Let {
                                            id: wr_id,
                                            name: self.wsyms.wr,
                                            generic_params: 0..0,
                                            init: Box::new(wr_init),
                                            body: Box::new(deser),
                                        },
                                        ty: Type::Any,
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                    let none_branch = Self::box_any(TypedExpr {
                                        kind: TypedExprKind::Lit(TypedLiteral::Unit),
                                        ty: Type::Unit,
                                        effects: EffectSet::PURE,
                                        is_tail: false,
                                        span,
                                        origin,
                                    });
                                    return TypedExpr {
                                        kind: TypedExprKind::Let {
                                            id: raw_id,
                                            name: self.wsyms.raw,
                                            generic_params: 0..0,
                                            init: Box::new(got),
                                            body: Box::new(TypedExpr {
                                                kind: TypedExprKind::If {
                                                    cond: Box::new(has_item),
                                                    then_branch: Box::new(some_branch),
                                                    else_branch: Box::new(none_branch),
                                                },
                                                ty: Type::Any,
                                                effects: cap_eff,
                                                is_tail: false,
                                                span,
                                                origin,
                                            }),
                                        },
                                        ty: Type::Any,
                                        effects: cap_eff,
                                        is_tail: false,
                                        span,
                                        origin,
                                    };
                                }
                            }
                        }
                        self.call_helper("__conc_chan_try_recv", r_args, Type::Any, EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC), span, origin)
                    }
                    Intrinsic::ChanClose => {
                        self.call_helper(
                            "__conc_chan_close",
                            r_args,
                            Type::Unit,
                            EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC).union(EffectSet::RAISE),
                            span,
                            origin,
                        )
                    }
                    _ => TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op,
                            args: r_args,
                            type_args: type_args.iter().map(|t| self.rewrite_type(t)).collect(),
                        },
                        ty: new_ty,
                        effects: new_eff,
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
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => TypedExpr {
                kind: TypedExprKind::Fn {
                    params: params
                        .into_iter()
                        .map(|mut p| {
                            p.ty = self.rewrite_type(&p.ty);
                            p
                        })
                        .collect(),
                    ret_ty: self.rewrite_type(&ret_ty),
                    effect_row: Self::promote_row(&effect_row),
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: new_eff,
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
                effects: new_eff,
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
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Let { id, name, generic_params, init, body } => {
                let r_init = self.rewrite_expr(*init);
                let prev = if self.wasm_iso_mode
                    && matches!(&r_init.kind, TypedExprKind::Fn { params, .. } if params.is_empty())
                {
                    self.let_known_thunks.insert(id, r_init.clone())
                } else if self.wasm_iso_mode
                    && matches!(&r_init.kind, TypedExprKind::Var { id: tid, .. } if self.top_level_defs.contains(tid))
                {
                    self.let_known_thunks.insert(id, r_init.clone())
                } else {
                    None
                };
                let r_body = self.rewrite_expr(*body);
                if self.wasm_iso_mode {
                    if let Some(p) = prev {
                        self.let_known_thunks.insert(id, p);
                    } else {
                        self.let_known_thunks.remove(&id);
                    }
                }
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id,
                        name,
                        generic_params,
                        init: Box::new(r_init),
                        body: Box::new(r_body),
                    },
                    ty: new_ty,
                    effects: new_eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            TypedExprKind::LetRec { bindings, body } => TypedExpr {
                kind: TypedExprKind::LetRec {
                    bindings: bindings
                        .into_iter()
                        .map(|(id, nm, ty, init)| (id, nm, self.rewrite_type(&ty), self.rewrite_expr(init)))
                        .collect(),
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Begin(es) => TypedExpr {
                kind: TypedExprKind::Begin(es.into_iter().map(|e| self.rewrite_expr(e)).collect()),
                ty: new_ty,
                effects: new_eff,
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
                effects: new_eff,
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
                effects: new_eff,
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
                effects: new_eff,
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
                effects: new_eff,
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
                    effects: new_eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            TypedExprKind::Try { body, err_id, err_name, err_ty, handler } => {
                let body_captures = body.effects.contains(Effect::Capture);
                let body_suspends = body.effects.contains(Effect::Suspend)
                    || {
                        let mut has_c = false;
                        scan_expr_conc(&body, &mut has_c);
                        has_c
                    };
                let r_body = self.rewrite_expr(*body);
                let r_err_ty = self.rewrite_type(&err_ty);
                let r_handler = self.rewrite_expr(*handler);
                if !body_suspends || body_captures {
                    return TypedExpr {
                        kind: TypedExprKind::Try {
                            body: Box::new(r_body),
                            err_id,
                            err_name,
                            err_ty: r_err_ty,
                            handler: Box::new(r_handler),
                        },
                        ty: new_ty,
                        effects: new_eff,
                        is_tail,
                        span,
                        origin,
                    };
                }
                // Suspending `try`: execute `body` in a try-isolated child fiber so
                // exceptions survive arbitrary yields/awaits across the O(1) trampoline!
                let row = EffectRow::concrete(cap_eff);
                let boxed_body = Self::box_any(r_body);
                let body_thunk = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: row.clone(),
                        body: Box::new(boxed_body),
                    },
                    ty: Type::Fn {
                        params: Vec::new(),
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
                let tf_id = self.fresh_bid();
                let tf_ty = self.fiber_ty();
                let spawn_tf = self.call_helper("__conc_try_spawn", vec![body_thunk], tf_ty.clone(), cap_eff, span, origin);
                let tf_var = || TypedExpr {
                    kind: TypedExprKind::Var { id: tf_id, name: err_name, type_args: Vec::new() },
                    ty: tf_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let join_tf = self.call_helper("__conc_fiber_join_raw", vec![tf_var()], Type::Unit, cap_eff, span, origin);
                let st_call = self.call_helper("__conc_fiber_state", vec![tf_var()], Type::Int(IntWidth::I64), EffectSet::READ, span, origin);
                let res_call = self.call_helper("__conc_fiber_result", vec![tf_var()], Type::Any, EffectSet::READ, span, origin);
                let err_call = self.call_helper("__conc_fiber_result", vec![tf_var()], Type::Any, EffectSet::READ, span, origin);
                let is_ok = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::Eq,
                        args: vec![
                            st_call,
                            TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::Int(1, IntWidth::I64)),
                                ty: Type::Int(IntWidth::I64),
                                effects: EffectSet::PURE,
                                is_tail: false,
                                span,
                                origin,
                            },
                        ],
                        type_args: Vec::new(),
                    },
                    ty: Type::Bool,
                    effects: EffectSet::READ,
                    is_tail: false,
                    span,
                    origin,
                };
                let ok_branch = Self::unbox_any(res_call, new_ty.clone());
                let reraise = TypedExpr {
                    kind: TypedExprKind::Raise(Box::new(err_call)),
                    ty: new_ty.clone(),
                    effects: EffectSet::RAISE,
                    is_tail: false,
                    span,
                    origin,
                };
                let catch_branch = TypedExpr {
                    kind: TypedExprKind::Try {
                        body: Box::new(reraise),
                        err_id,
                        err_name,
                        err_ty: r_err_ty,
                        handler: Box::new(r_handler),
                    },
                    ty: new_ty.clone(),
                    effects: cap_eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let if_expr = TypedExpr {
                    kind: TypedExprKind::If {
                        cond: Box::new(is_ok),
                        then_branch: Box::new(ok_branch),
                        else_branch: Box::new(catch_branch),
                    },
                    ty: new_ty.clone(),
                    effects: cap_eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let seq = TypedExpr {
                    kind: TypedExprKind::Begin(vec![join_tf, if_expr]),
                    ty: new_ty.clone(),
                    effects: cap_eff,
                    is_tail: false,
                    span,
                    origin,
                };
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: tf_id,
                        name: err_name,
                        generic_params: 0..0,
                        init: Box::new(spawn_tf),
                        body: Box::new(seq),
                    },
                    ty: new_ty,
                    effects: cap_eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            TypedExprKind::Raise(v) => TypedExpr {
                kind: TypedExprKind::Raise(Box::new(self.rewrite_expr(*v))),
                ty: new_ty,
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::WithDelimiter { body } => {
                let delim_expr = TypedExpr {
                    kind: TypedExprKind::WithDelimiter { body: Box::new(self.rewrite_expr(*body)) },
                    ty: new_ty.clone(),
                    effects: new_eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let enter_h = self.helpers["__conc_enter_user_delim"].clone();
                let exit_h = self.helpers["__conc_exit_user_delim"].clone();
                let enter_fn = TypedExpr {
                    kind: TypedExprKind::Var { id: enter_h.id, name: enter_h.sym, type_args: Vec::new() },
                    ty: enter_h.ty,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let exit_fn = TypedExpr {
                    kind: TypedExprKind::Var { id: exit_h.id, name: exit_h.sym, type_args: Vec::new() },
                    ty: exit_h.ty,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let body_row = EffectRow::concrete(new_eff);
                let body_thunk = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: new_ty.clone(),
                        effect_row: body_row.clone(),
                        body: Box::new(delim_expr),
                    },
                    ty: Type::Fn {
                        params: Vec::new(),
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(new_ty.clone()),
                        effects: body_row,
                    },
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let ext_eff = new_eff.union(EffectSet::READ).union(EffectSet::WRITE).union(EffectSet::ALLOC);
                let wrapped = TypedExpr {
                    kind: TypedExprKind::WithExtent {
                        enter: Box::new(enter_fn),
                        body: Box::new(body_thunk),
                        exit: Box::new(exit_fn),
                        protected: false,
                    },
                    ty: new_ty.clone(),
                    effects: ext_eff,
                    is_tail: if new_eff.contains(flisp_common::Effect::Capture) { false } else { is_tail },
                    span,
                    origin,
                };
                if new_eff.contains(flisp_common::Effect::Capture) {
                    let res_id = self.fresh_bid();
                    let res_name = self.wsyms.res;
                    let drain = self.call_helper(
                        "__conc_drain_exited_scopes",
                        Vec::new(),
                        Type::Unit,
                        cap_eff,
                        span,
                        origin,
                    );
                    let res_var = TypedExpr {
                        kind: TypedExprKind::Var { id: res_id, name: res_name, type_args: Vec::new() },
                        ty: new_ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail,
                        span,
                        origin,
                    };
                    let seq = TypedExpr {
                        kind: TypedExprKind::Begin(vec![drain, res_var]),
                        ty: new_ty.clone(),
                        effects: cap_eff,
                        is_tail,
                        span,
                        origin,
                    };
                    TypedExpr {
                        kind: TypedExprKind::Let {
                            id: res_id,
                            name: res_name,
                            generic_params: 0..0,
                            init: Box::new(wrapped),
                            body: Box::new(seq),
                        },
                        ty: new_ty,
                        effects: ext_eff.union(cap_eff),
                        is_tail,
                        span,
                        origin,
                    }
                } else {
                    wrapped
                }
            }
            TypedExprKind::CallCC { func } => {
                let check_cc = self.call_helper(
                    "__conc_check_user_callcc",
                    Vec::new(),
                    Type::Unit,
                    EffectSet::READ.union(EffectSet::RAISE),
                    span,
                    origin,
                );
                let cc_expr = TypedExpr {
                    kind: TypedExprKind::CallCC { func: Box::new(self.rewrite_expr(*func)) },
                    ty: new_ty.clone(),
                    effects: new_eff,
                    is_tail: false,
                    span,
                    origin,
                };
                let checked_cc = TypedExpr {
                    kind: TypedExprKind::Begin(vec![check_cc, cc_expr]),
                    ty: new_ty.clone(),
                    effects: new_eff.union(EffectSet::READ).union(EffectSet::RAISE),
                    is_tail: false,
                    span,
                    origin,
                };
                let res_id = self.fresh_bid();
                let res_name = self.wsyms.res;
                let drain = self.call_helper(
                    "__conc_drain_exited_scopes",
                    Vec::new(),
                    Type::Unit,
                    cap_eff,
                    span,
                    origin,
                );
                let res_var = TypedExpr {
                    kind: TypedExprKind::Var { id: res_id, name: res_name, type_args: Vec::new() },
                    ty: new_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail,
                    span,
                    origin,
                };
                let body = TypedExpr {
                    kind: TypedExprKind::Begin(vec![drain, res_var]),
                    ty: new_ty.clone(),
                    effects: cap_eff,
                    is_tail,
                    span,
                    origin,
                };
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: res_id,
                        name: res_name,
                        generic_params: 0..0,
                        init: Box::new(checked_cc),
                        body: Box::new(body),
                    },
                    ty: new_ty,
                    effects: new_eff.union(cap_eff),
                    is_tail,
                    span,
                    origin,
                }
            }
            TypedExprKind::WithExtent { enter, body, exit, protected } => {
                // Guard user `with-extent` / `with-resource` hooks against cooperative scheduler
                // yields (`__SCHED_YIELDING`) and resumes (`__SCHED_RESUMING`), and track protected
                // extents via `__ConcFiber-scope-depth` (checked only by user `call/cc`) so
                // `with-resource` / `bracket-resource` can freely suspend while still rejecting
                // user continuation captures across protected boundaries!
                let hook_eff = EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC).union(EffectSet::IO);
                let hook_ty = Type::Fn {
                    params: Vec::new(),
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: EffectRow::concrete(hook_eff),
                };
                let prot_lit = TypedExpr {
                    kind: TypedExprKind::Lit(TypedLiteral::Bool(protected)),
                    ty: Type::Bool,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let r_enter = self.rewrite_expr(*enter);
                let r_exit = self.rewrite_expr(*exit);
                let wrapped_enter = self.call_helper(
                    "__conc_wrap_enter",
                    vec![r_enter, prot_lit.clone()],
                    hook_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let wrapped_exit = self.call_helper(
                    "__conc_wrap_exit",
                    vec![r_exit, prot_lit],
                    hook_ty,
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                TypedExpr {
                    kind: TypedExprKind::WithExtent {
                        enter: Box::new(wrapped_enter),
                        body: Box::new(self.rewrite_expr(*body)),
                        exit: Box::new(wrapped_exit),
                        protected: false,
                    },
                    ty: new_ty,
                    effects: new_eff.union(EffectSet::ALLOC),
                    is_tail,
                    span,
                    origin,
                }
            }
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
                effects: new_eff,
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
                effects: new_eff,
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
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Vau { syntax_params, env_param, ret_ty, body } => TypedExpr {
                kind: TypedExprKind::Vau {
                    syntax_params,
                    env_param,
                    ret_ty: self.rewrite_type(&ret_ty),
                    body: Box::new(self.rewrite_expr(*body)),
                },
                ty: new_ty,
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Operate { operative, env, operands } => TypedExpr {
                kind: TypedExprKind::Operate {
                    operative: Box::new(self.rewrite_expr(*operative)),
                    env: Box::new(self.rewrite_expr(*env)),
                    operands,
                },
                ty: new_ty,
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::Lit(l) => TypedExpr {
                kind: TypedExprKind::Lit(l),
                ty: new_ty,
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
            TypedExprKind::CaptureEnv { bindings } => TypedExpr {
                kind: TypedExprKind::CaptureEnv { bindings },
                ty: new_ty,
                effects: new_eff,
                is_tail,
                span,
                origin,
            },
        }
    }
}

/// Lower standalone structured concurrency, fibers, and channels across ALL 4 standalone targets.
pub fn lower_standalone_concurrency(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    target: TargetTriple,
    external_declarations: &[ImportDeclaration],
    force_concurrency: bool,
) -> Result<bool, String> {
    let mut needed = force_concurrency
        || external_declarations.iter().any(|d| {
        let mut t = false;
        scan_type_conc(&d.signature.ty, &mut t);
        if let Some(e) = &d.signature.entry {
            if (e.effects.contains(flisp_common::Effect::Suspend) && e.effects != EffectSet::TOP)
                || matches!(
                    &d.signature.ty,
                    Type::Fn { effects, .. }
                        if effects.concrete.contains(flisp_common::Effect::Suspend)
                            && effects.concrete != EffectSet::TOP
                )
            {
                t = true;
            }
            for p in &e.params {
                scan_type_conc(p, &mut t);
            }
            scan_type_conc(&e.ret, &mut t);
        }
        t
    });
    if !needed {
        for td in &module.type_defs {
            match td.kind.effective() {
                TypeDefKind::Record(r) => {
                    for f in &r.fields {
                        scan_type_conc(&f.ty, &mut needed);
                    }
                }
                TypeDefKind::Sum(s) => {
                    for v in &s.variants {
                        for f in &v.fields {
                            scan_type_conc(f, &mut needed);
                        }
                    }
                }
                TypeDefKind::Opaque { .. } => {}
            }
            if needed {
                break;
            }
        }
    }
    if !needed {
        for d in &module.defs {
            if d.effects.contains(flisp_common::Effect::Suspend) && d.effects != EffectSet::TOP {
                needed = true;
                break;
            }
            scan_type_conc(&d.ty, &mut needed);
            scan_expr_conc(&d.init, &mut needed);
            if needed {
                break;
            }
        }
    }
    if !needed {
        return Ok(false);
    }

    // Every Wasm32 concurrency module uses the unified SharedArrayBuffer + local-fallback
    // channel and fiber representation so separately compiled `.flpkg` packages always share
    // an identical ABI regardless of which package calls `spawn-isolate`.
    let wasm_iso_mode = target == TargetTriple::Wasm32;

    // Expand, type-check, and monomorphize the pure-Flisp cooperative scheduler runtime.
    let rt_source = if wasm_iso_mode {
        format!("{CONC_RT_HEADER}{CONC_RT_WASM_EXPORTS}{CONC_RT_BODY}{CONC_RT_WASM_EXT}")
    } else {
        format!("{CONC_RT_HEADER}{CONC_RT_BODY}{CONC_RT_NON_WASM_EXT}")
    };
    let mut sources = SourceMap::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let expanded = load_and_expand_graph(
        "__flisp_conc_rt",
        None,
        &rt_source,
        &[],
        ExpandConfig { target, ..ExpandConfig::default() },
        &mut sources,
        syms,
        &mut origins,
        &mut diags,
    );
    if diags.has_errors() {
        return Err(format!(
            "internal error expanding standalone concurrency runtime:\n{}",
            diags.render_all(&sources, Some(&origins), Some(syms))
        ));
    }
    let mut rt_mono = TypeChecker::new().check_module(&expanded.module, syms, &mut diags).module;
    if !diags.has_errors() {
        monomorphize_module(&mut rt_mono, syms, &mut diags);
    }
    if diags.has_errors() {
        return Err(format!(
            "internal error typechecking standalone concurrency runtime:\n{}",
            diags.render_all(&sources, Some(&origins), Some(syms))
        ));
    }

    let tid_off = module.type_defs.len() as u32;
    let mut used_bids = collect_used_bids(module);
    for decl in external_declarations {
        used_bids.insert(decl.id.0);
    }
    let mut next_compact = 1u32;
    let mut alloc_compact = |used: &mut std::collections::HashSet<u32>| -> u32 {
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

    // Remap all TypeIds and BindingIds in rt_mono so there are zero collisions and globals stay < 8192.
    let mut fiber_tid = None;
    let mut scope_tid = None;
    let mut chan_tid = None;
    let mut wb_tid = None;
    let mut wr_tid = None;
    for td in &mut rt_mono.type_defs {
        td.map_nominals(&mut |id| TypeId(id.0 + tid_off));
        let name = syms.resolve(td.name);
        if name == "__ConcFiber" {
            fiber_tid = Some(td.id);
        } else if name == "__ConcScope" {
            scope_tid = Some(td.id);
        } else if name == "__ConcChan" {
            chan_tid = Some(td.id);
        } else if name == "__WireBuf" {
            wb_tid = Some(td.id);
        } else if name == "__WireReader" {
            wr_tid = Some(td.id);
        }
    }
    let fiber_tid = fiber_tid.ok_or("missing __ConcFiber in concurrency runtime")?;
    let scope_tid = scope_tid.ok_or("missing __ConcScope in concurrency runtime")?;
    let chan_tid = chan_tid.ok_or("missing __ConcChan in concurrency runtime")?;

    let mut helpers = HashMap::new();
    let mut top_level_defs: HashSet<BindingId> = module.defs.iter().map(|d| d.id).collect();
    for decl in external_declarations {
        top_level_defs.insert(decl.id);
    }
    for d in &mut rt_mono.defs {
        if let Some(&mapped) = bid_map.get(&d.id.0) {
            d.id.0 = mapped;
        }
        top_level_defs.insert(d.id);
        remap_rt_type(&mut d.ty, tid_off);
        remap_rt_expr(&mut d.init, &bid_map, tid_off);
        let name = syms.resolve(d.name).to_owned();
        helpers.insert(name, HelperRef { id: d.id, sym: d.name, ty: d.ty.clone() });
    }
    let max_rt_bid = used_bids.iter().copied().max().unwrap_or(0) + 1;

    let wsyms = WasmSyms {
        wb: syms.intern("__wb"),
        wr: syms.intern("__wr"),
        raw: syms.intern("__raw"),
        res: syms.intern("__res"),
        err: syms.intern("__err"),
        site_id: syms.intern("__site_id"),
        idx: syms.intern("__i"),
        len: syms.intern("__len"),
        buf: syms.intern("__buf"),
        val: syms.intern("__v"),
        tag: syms.intern("__tag"),
        worker_entry: syms.intern("__flisp_worker_entry"),
        loop_fn: syms.intern("__loop"),
    };

    let pkg_site_tag = flisp_ir::wasm_worker_pkg_tag(syms.resolve(module.name));
    let orig_type_defs = module.type_defs.clone();
    let mut orig_binding_types: HashMap<BindingId, Type> = HashMap::new();
    for d in &module.defs {
        orig_binding_types.insert(d.id, d.ty.clone());
        collect_orig_var_types(&d.init, &mut orig_binding_types);
    }
    let mut ctx = ConcCtx {
        fiber_tid,
        scope_tid,
        chan_tid,
        wb_tid,
        wr_tid,
        wasm_iso_mode,
        pkg_site_tag,
        top_level_defs,
        let_known_thunks: HashMap::new(),
        orig_type_defs,
        orig_binding_types,
        type_defs: Vec::new(),
        wasm_iso_sites: Vec::new(),
        ser_fns: HashMap::new(),
        deser_fns: HashMap::new(),
        generated_defs: Vec::new(),
        wsyms,
        helpers,
        next_bid: max_rt_bid,
    };

    // Rewrite user TypeDefs for Task/TaskScope/Channel & Suspend->Capture.
    for td in &mut module.type_defs {
        ctx.rewrite_typedef(td);
    }
    // Append concurrency runtime TypeDefs.
    module.type_defs.extend(rt_mono.type_defs);
    ctx.type_defs = module.type_defs.clone();

    // Rewrite user defs and wrap `main` (or `__eval_entry`) inside `__conc_run_main` trampoline.
    let main_sym = syms.intern("main");
    let eval_entry_sym = syms.intern("__eval_entry");
    let orig_defs = std::mem::take(&mut module.defs);
    let rt_def_count = rt_mono.defs.len();
    let mut new_defs: Vec<TypedDef> = Vec::with_capacity(rt_def_count + orig_defs.len());
    new_defs.extend(rt_mono.defs);

    for mut def in orig_defs {
        def.ty = ctx.rewrite_type(&def.ty);
        def.effects = ConcCtx::promote_effects(def.effects);
        def.init = ctx.rewrite_expr(def.init);
        if def.name == main_sym || def.name == eval_entry_sym {
            let span = def.init.span;
            let origin = def.init.origin;
            if let TypedExprKind::Fn { params, ret_ty, effect_row, body } = def.init.kind {
                let cap_eff = EffectSet::TOP.without(EffectSet::SUSPEND);
                let inner_row = EffectRow::concrete(cap_eff);
                let boxed = ConcCtx::box_any(*body);
                let thunk = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: inner_row.clone(),
                        body: Box::new(boxed),
                    },
                    ty: Type::Fn {
                        params: Vec::new(),
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Any),
                        effects: inner_row,
                    },
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let run_call = ctx.call_helper("__conc_run_main", vec![thunk], Type::Any, cap_eff, span, origin);
                let unboxed = ConcCtx::unbox_any(run_call, ret_ty.clone());
                let new_row = EffectRow::concrete(effect_row.upper_bound().union(EffectSet::CAPTURE));
                let param_tys: Vec<Type> = params.iter().map(|p| p.ty.clone()).collect();
                def.ty = Type::Fn {
                    params: param_tys,
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(ret_ty.clone()),
                    effects: new_row.clone(),
                };
                def.init = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params,
                        ret_ty,
                        effect_row: new_row,
                        body: Box::new(unboxed),
                    },
                    ty: def.ty.clone(),
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
            }
        }
        new_defs.push(def);
    }

    if ctx.wasm_iso_mode && !ctx.wasm_iso_sites.is_empty() {
        let span = ctx.wasm_iso_sites[0].span;
        let origin = ctx.wasm_iso_sites[0].origin;
        let worker_entry = ctx.build_wasm_worker_entry(span, origin);
        new_defs.extend(std::mem::take(&mut ctx.generated_defs));
        new_defs.push(worker_entry);
    } else if !ctx.generated_defs.is_empty() {
        new_defs.extend(std::mem::take(&mut ctx.generated_defs));
    }

    module.defs = new_defs;
    Ok(true)
}
