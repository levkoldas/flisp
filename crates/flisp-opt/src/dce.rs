use super::{InstOp, OptReport, SsaConst, SsaFunction, SsaModule, Terminator, ValueId};
use super::{prune_block_params, visit_inst_operands};
use flisp_ir::{BlockId, FuncId, Type};
use std::collections::HashMap;

#[derive(Clone, Copy)]
enum Source<'a> {
    Instruction(&'a InstOp),
    Incoming(usize),
}

struct Demand<'a> {
    sources: Vec<Source<'a>>,
    incoming: Vec<(usize, ValueId, usize)>,
    live: Vec<bool>,
    pending: Vec<(usize, ValueId)>,
}

impl<'a> Demand<'a> {
    fn new(values: usize) -> Self {
        Self {
            sources: vec![Source::Incoming(0); values],
            incoming: Vec::new(),
            live: vec![false; values],
            pending: Vec::new(),
        }
    }

    fn mark(&mut self, base: usize, value: ValueId) {
        let live = &mut self.live[base + value.0 as usize];
        if !*live {
            *live = true;
            self.pending.push((base, value));
        }
    }

    fn forward(&mut self, base: usize, args: &[ValueId], dest: usize, params: &[(ValueId, Type)]) {
        for (&actual, &(formal, _)) in args.iter().zip(params) {
            let Source::Incoming(head) = &mut self.sources[dest + formal.0 as usize] else {
                unreachable!("SSA parameter defined by an instruction")
            };
            self.incoming.push((base, actual, *head));
            *head = self.incoming.len();
        }
    }

    fn mark_all(&mut self, base: usize, args: &[ValueId]) {
        for &arg in args {
            self.mark(base, arg);
        }
    }

    fn scan(
        &mut self,
        base: usize,
        function: &'a SsaFunction,
        private: Option<(&SsaModule, &[Option<usize>])>,
    ) {
        let call = |demand: &mut Self, target: FuncId, args: &[ValueId]| {
            let i = target.0 as usize;
            if let Some((module, bases)) = private && let Some(&Some(dest)) = bases.get(i) {
                demand.forward(base, args, dest, &module.functions[i].params);
            } else {
                demand.mark_all(base, args);
            }
        };
        let edge = |demand: &mut Self, target: BlockId, args: &[ValueId]| {
            if private.is_some() {
                demand.forward(base, args, base, &function.block(target).params);
            } else {
                demand.mark_all(base, args);
            }
        };
        for block in &function.blocks {
            for inst in &block.insts {
                let result = base + inst.result.0 as usize;
                if let InstOp::CallDirect { func, args } = &inst.op {
                    self.live[result] = true;
                    call(self, *func, args);
                } else {
                    self.sources[result] = Source::Instruction(&inst.op);
                    if !inst.effect.is_pure() || matches!(inst.op, InstOp::CallIndirect { .. }) {
                        self.mark(base, inst.result);
                    }
                }
            }
            match &block.term {
                Terminator::Jump { target, args } => edge(self, *target, args),
                Terminator::Branch { cond, then_bb, then_args, else_bb, else_args } => {
                    self.mark(base, *cond);
                    edge(self, *then_bb, then_args);
                    edge(self, *else_bb, else_args);
                }
                Terminator::Switch { scrutinee, cases, default } => {
                    self.mark(base, *scrutinee);
                    for (_, target, args) in cases {
                        edge(self, *target, args);
                    }
                    edge(self, default.0, &default.1);
                }
                Terminator::Return(value) | Terminator::Raise(value) => self.mark(base, *value),
                Terminator::TailCallDirect { func, args, .. } => call(self, *func, args),
                Terminator::TailCallIndirect { callee, args, .. } => {
                    self.mark(base, *callee);
                    self.mark_all(base, args);
                }
                Terminator::Unreachable => {}
            }
        }
    }

    fn solve(mut self) -> Vec<bool> {
        while let Some((base, value)) = self.pending.pop() {
            match self.sources[base + value.0 as usize] {
                Source::Instruction(op) => visit_inst_operands(op, |v| self.mark(base, v)),
                Source::Incoming(mut head) => {
                    while head != 0 {
                        let (caller, actual, next) = self.incoming[head - 1];
                        self.mark(caller, actual);
                        head = next;
                    }
                }
            }
        }
        self.live
    }
}

fn sweep(func: &mut SsaFunction, live: &[bool], report: &mut OptReport) {
    for block in &mut func.blocks {
        let before = block.insts.len();
        block.insts.retain(|inst| live[inst.result.0 as usize]);
        report.dead_insts_removed += before - block.insts.len();
    }
    prune_block_params(func, live);
}

pub(super) fn eliminate_dead_values(func: &mut SsaFunction, report: &mut OptReport) {
    let mut demand = Demand::new(func.next_value as usize);
    demand.scan(0, func, None);
    let live = demand.solve();
    sweep(func, &live, report);
}

fn private_entries(module: &SsaModule) -> Vec<bool> {
    let mut private: Vec<_> = module.functions.iter().map(|f| {
        f.has_body()
            && !f.params.is_empty()
            && !f.is_exported
            && !f.is_closure_fn
            && Some(f.id) != module.entry_func
            && Some(f.id) != module.init_func
            && !matches!(f.name.as_str(),
                "main" | "__module_init" | "__native_eval" | "__eval_entry"
                | "__flisp_worker_entry" | "__flisp_eval_host_cb")
    }).collect();
    if !private.contains(&true) {
        return private;
    }
    let mut called = vec![false; private.len()];
    for caller in &module.functions {
        let mut observe = |target: FuncId, direct_arity| {
            let index = target.0 as usize;
            if let Some(callee) = module.functions.get(index) {
                called[index] |= caller.id != target;
                private[index] &= direct_arity == Some(callee.params.len());
            }
        };
        for block in &caller.blocks {
            for inst in &block.insts {
                match &inst.op {
                    InstOp::Const(SsaConst::FuncRef(func))
                    | InstOp::MakeClosure { func, .. }
                    | InstOp::MakeVau { func, .. } => observe(*func, None),
                    InstOp::CallDirect { func, args } => observe(*func, Some(args.len())),
                    _ => {}
                }
            }
            if let Terminator::TailCallDirect { func, args, .. } = &block.term {
                observe(*func, Some(args.len()));
            }
        }
    }
    for (eligible, called) in private.iter_mut().zip(called) {
        *eligible &= called;
    }
    private
}

fn compact<T>(values: &mut Vec<T>, slots: &[Option<u32>]) {
    let mut slots = slots.iter();
    values.retain(|_| slots.next().unwrap().is_some());
}

pub(super) fn eliminate_dead_arguments(module: &mut SsaModule, report: &mut OptReport) {
    let private = private_entries(module);
    if !private.contains(&true) {
        return;
    }
    let mut values = 0;
    let bases: Vec<_> = module.functions.iter().zip(private).map(|(func, private)| {
        private.then(|| {
            let base = values;
            values += func.next_value as usize;
            base
        })
    }).collect();
    let mut demand = Demand::new(values);
    for (func, &base) in module.functions.iter().zip(&bases) {
        if let Some(base) = base {
            demand.scan(base, func, Some((module, &bases)));
        }
    }
    let live = demand.solve();
    let mut removals = HashMap::new();
    for (func, base) in module.functions.iter_mut().zip(bases) {
        let Some(base) = base else { continue };
        let used = &live[base..base + func.next_value as usize];
        if func.params.iter().all(|(v, _)| used[v.0 as usize]) {
            continue;
        }
        let mut next = 0;
        let slots: Vec<_> = func.params.iter().map(|(v, _)| {
            used[v.0 as usize].then(|| {
                let slot = next;
                next += 1;
                slot
            })
        }).collect();
        compact(&mut func.params, &slots);
        compact(&mut func.param_names, &slots);
        func.optional_payload_params.retain_mut(|index| {
            let Some(updated) = slots[*index as usize] else { return false };
            *index = updated;
            true
        });
        removals.insert(func.id, slots);
        sweep(func, used, report);
    }
    if removals.is_empty() {
        return;
    }
    let rewrite = |func: &FuncId, args: &mut Vec<ValueId>| {
        if let Some(slots) = removals.get(func) {
            compact(args, slots);
        }
    };
    for func in &mut module.functions {
        for block in &mut func.blocks {
            for inst in &mut block.insts {
                if let InstOp::CallDirect { func, args } = &mut inst.op {
                    rewrite(func, args);
                }
            }
            if let Terminator::TailCallDirect { func, args, .. } = &mut block.term {
                rewrite(func, args);
            }
        }
    }
}
