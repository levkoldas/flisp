use flisp_ir::{
    InstOp, IntWidth, Intrinsic, SsaConst, SsaFunction, SsaInst, Type, ValueId, fold_int_binary,
    visit_inst_operands, wrapped_int,
};
use std::collections::{HashMap, HashSet};

const LIMIT: usize = 12;

#[derive(Default)]
pub(crate) struct ByteTables {
    pub data: Vec<[u8; 256]>,
    pub sites: HashMap<ValueId, (ValueId, usize, IntWidth)>,
}

#[derive(Clone, Copy)]
enum Operand {
    Immediate(u64),
    Slot(usize),
}

#[derive(Clone, Copy)]
enum Step {
    Cast(IntWidth, Operand),
    Shift(IntWidth, Operand, u32, bool),
    Binary(Intrinsic, IntWidth, Operand, Operand),
    Select(Operand, Operand, Operand),
}

fn evaluate(steps: &[Step], wide: bool) -> Option<[[u8; 256]; 2]> {
    let mut table = [[0; 256]; 2];
    let mut values = [0; LIMIT + 1];
    for byte in 0..256 {
        values[0] = byte as u64;
        for (i, &step) in steps.iter().enumerate() {
            let read = |operand| match operand {
                Operand::Immediate(n) => n,
                Operand::Slot(slot) => values[slot],
            };
            let value = match step {
                Step::Cast(width, x) => wrapped_int(read(x), width),
                Step::Shift(width, x, n, left) => {
                    let x = read(x);
                    wrapped_int(if left { x << n } else { x >> n }, width)
                }
                Step::Binary(op, width, x, y) => fold_int_binary(op, read(x), read(y), width)?,
                Step::Select(c, t, f) => {
                    values[i + 1] = read(if read(c) != 0 { t } else { f });
                    continue;
                }
            };
            values[i + 1] = match value {
                SsaConst::UInt(n, _) => n,
                SsaConst::Int(n, _) => n as u64,
                SsaConst::Bool(b) => u64::from(b),
                _ => return None,
            };
        }
        let value = values[steps.len()];
        if wide {
            let pair = u16::try_from(value).ok()?.to_le_bytes();
            let offset = 2 * (byte % 128);
            table[byte / 128][offset..offset + 2].copy_from_slice(&pair);
        } else {
            table[0][byte] = u8::try_from(value).ok()?;
        }
    }
    Some(table)
}

fn classify(
    input: ValueId,
    body: &[SsaInst],
    types: &HashMap<ValueId, Type>,
    uses: &HashMap<ValueId, usize>,
    constant: &impl Fn(ValueId) -> Option<u64>,
) -> Option<[[u8; 256]; 2]> {
    let mut steps = [Step::Cast(IntWidth::U8, Operand::Slot(0)); LIMIT];
    let mut consumed = [0; LIMIT];
    for (i, inst) in body.iter().enumerate() {
        let mut operand = |v| {
            if v == input {
                return Some(Operand::Slot(0));
            }
            if let Some(j) = body[..i].iter().position(|s| s.result == v) {
                consumed[j] += 1;
                return Some(Operand::Slot(j + 1));
            }
            Some(Operand::Immediate(constant(v)?))
        };
        steps[i] = match &inst.op {
            InstOp::Intrinsic { op: Intrinsic::IntCast, args } => {
                let Type::Int(w) = inst.ty else { return None };
                if !matches!(types[&args[0]], Type::Int(_)) { return None; }
                Step::Cast(w, operand(args[0])?)
            }
            InstOp::Intrinsic { op: op @ (Intrinsic::Shl | Intrinsic::Shr), args } => {
                let Type::Int(w) = types[&args[0]] else { return None };
                let n = constant(args[1])?;
                if w.is_signed() || n >= u64::from(w.bits()) { return None; }
                Step::Shift(w, operand(args[0])?, n as u32, *op == Intrinsic::Shl)
            }
            InstOp::Intrinsic { op, args } => {
                let &[x, y] = args.as_slice() else { return None };
                let Type::Int(w) = types[&x] else { return None };
                if types[&y] != types[&x] { return None; }
                Step::Binary(*op, w, operand(x)?, operand(y)?)
            }
            InstOp::Select { cond, then_val, else_val } => {
                if !matches!(inst.ty, Type::Int(_) | Type::Bool) { return None; }
                Step::Select(operand(*cond)?, operand(*then_val)?, operand(*else_val)?)
            }
            _ => return None,
        };
    }
    for (inst, count) in body[..body.len() - 1].iter().zip(consumed) {
        if count == 0 || uses.get(&inst.result) != Some(&count) { return None; }
    }
    evaluate(&steps[..body.len()], body.last()?.ty == Type::Int(IntWidth::U16))
}

pub(crate) fn plan(
    func: &SsaFunction,
    types: &HashMap<ValueId, Type>,
    uses: &HashMap<ValueId, usize>,
    constant: impl Fn(ValueId) -> Option<u64>,
    skipped: &mut HashSet<ValueId>,
    folded: &mut HashMap<ValueId, usize>,
) -> ByteTables {
    let mut tables = ByteTables::default();
    for block in &func.blocks {
        let mut start = None;
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.ty == Type::Int(IntWidth::U8) && matches!(inst.op,
                InstOp::CheckedLoad { .. } | InstOp::UncheckedLoad { .. }
                | InstOp::Intrinsic { op: Intrinsic::StrByteAt, .. })
            {
                start = Some(i);
                continue;
            }
            let Some(load) = start else { continue };
            if i - load > LIMIT || !inst.effect.is_pure() {
                start = None;
                continue;
            }
            if i - load < 6 { continue; }
            let width = match (&inst.op, &inst.ty) {
                (InstOp::Intrinsic { op: Intrinsic::IntAdd | Intrinsic::BitOr, .. }, Type::Int(IntWidth::U16))
                | (InstOp::Select { .. }, Type::Int(IntWidth::U16)) => IntWidth::U16,
                (InstOp::Select { .. }, Type::Int(_)) => IntWidth::U8,
                _ => continue,
            };
            let input = block.insts[load].result;
            let body = &block.insts[load + 1..=i];
            let Some(data) = classify(input, body, types, uses, &constant) else { continue };
            let entries = &data[..(width.bits() / 8) as usize];
            let index = tables.data.windows(entries.len()).position(|t| t == entries).unwrap_or_else(|| {
                let index = tables.data.len();
                tables.data.extend_from_slice(entries);
                index
            });
            tables.sites.insert(inst.result, (input, index, width));
            for step in body {
                if step.result != inst.result { skipped.insert(step.result); }
                visit_inst_operands(&step.op, |v| {
                    if constant(v).is_some() { *folded.entry(v).or_default() += 1; }
                });
            }
            start = None;
        }
    }
    tables
}
