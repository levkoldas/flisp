use super::*;
use crate::regalloc::{BufferReservation, MAX_GROUP, Reservation};
use crate::runtime_abi::constructor_token;
use flisp_gc::nursery::AllocationWindow;
use flisp_ir::SsaInst;
use std::mem::offset_of;

impl X86_64Codegen {
    pub(super) fn emit_constructor_site(&mut self, index: usize, func: &SsaFunction, inst: &SsaInst) {
        if self.hosted_runtime {
            let token = constructor_token(func, inst, self.profile_allocations);
            self.emit_site_token(index, token as i64);
        }
    }

    fn add_window_counter(&mut self, offset: usize, value: i32) {
        let small = i8::try_from(value).ok();
        self.emit_rex(true, 0, 0, R11);
        self.code.push(if small.is_some() { 0x83 } else { 0x81 });
        self.emit_modrm_disp(0, R11, offset as i32);
        if let Some(n) = small {
            self.code.push(n as u8);
        } else {
            self.code.extend_from_slice(&value.to_le_bytes());
        }
        self.annotate(format_args!("    add qword [r11+{offset}], {value}\n"));
    }

    fn adjust_countdown(&mut self, offset: usize, amount: u8, undo: bool) {
        let (op, name) = if undo { (0, "add") } else { (5, "sub") };
        self.emit_rex(false, 0, 0, R11);
        self.code.push(0x80);
        self.emit_modrm_disp(op, R11, offset as i32);
        self.code.push(amount);
        self.annotate(format_args!("    {name} byte [r11+{offset}], {amount}\n"));
    }

    pub(super) fn emit_ascii_seal(&mut self) -> usize {
        self.emit_mov_rm(R10, RAX, 8);
        self.emit_cmp_ri8(R10, 32);
        let other_length = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_cmp_ri8(R10, 8);
        let short = self.emit_jcc_rel32_placeholder(0x82);
        self.code.extend([0xf3, 0x42, 0x0f, 0x6f, 0x04, 0x10]);
        self.annotate(format_args!("    movdqu xmm0, [rax+r10]\n"));
        self.emit_cmp_ri8(R10, 16);
        let single = self.emit_jcc_rel32_placeholder(0x86);
        self.code.extend([0xf3, 0x0f, 0x6f, 0x48, 0x10]);
        self.emit_affine_xmm_rr(0xeb, 0, 1);
        self.annotate(format_args!("    movdqu xmm1, [rax+16]\n    por xmm0, xmm1\n"));
        self.code.push(0xe9);
        let pair = self.code.len();
        self.code.extend([0; 4]);
        self.patch_rel32(short, self.code.len());
        self.code.extend([0xf3, 0x42, 0x0f, 0x7e, 0x44, 0x10, 0x08]);
        self.annotate(format_args!("    movq xmm0, [rax+r10+8]\n"));
        for branch in [single, pair] { self.patch_rel32(branch, self.code.len()); }
        self.code.extend([0x66, 0x44, 0x0f, 0xd7, 0xd8]);
        self.annotate(format_args!("    pmovmskb r11d, xmm0\n"));
        self.emit_test_rr(R11, R11);
        let unicode = self.emit_jcc_rel32_placeholder(0x85);
        let desc = flisp_gc::BuiltInDescs::STRING.0;
        self.code.extend([0xc7, 0x40, 0x04]);
        self.code.extend(desc.to_le_bytes());
        self.annotate(format_args!("    mov dword [rax+4], {desc}\n"));
        self.code.push(0xe9);
        let done = self.code.len();
        self.code.extend([0; 4]);
        for branch in [other_length, unicode] { self.patch_rel32(branch, self.code.len()); }
        done
    }

    fn emit_buffer(
        &mut self, plan: &BufferReservation, result: ValueId, window: i32,
        locations: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>,
    ) -> usize {
        let fixed = plan.fixed;
        let mut large = None;
        if let Some(size) = fixed {
            self.emit_mov_ri64(R10, i64::from(size));
        } else {
            let length = self.load_to_reg_or(plan.len, RAX, locations, slots);
            self.emit_cmp_ri32(length, (BufferReservation::MAX_PAYLOAD >> plan.log) as i32);
            large = Some(self.emit_jcc_rel32_placeholder(0x87));
            if plan.log == 0 {
                self.emit_lea_mem(R10, length, 23);
            } else {
                let bias = if plan.log == 3 { 16i32 } else { 23 };
                self.emit_rex(true, R10, length, 0);
                self.code.extend([0x8d, 0x14, ((plan.log as u8) << 6) | ((length & 7) << 3) | 5]);
                self.code.extend(bias.to_le_bytes());
                self.annotate(format_args!("    lea r10, [{}*{}+{bias}]\n", reg_name(length), 1 << plan.log));
            }
            if plan.log != 3 {
                self.code.extend([0x49, 0x83, 0xe2, 0xf8]);
                self.annotate(format_args!("    and r10, -8\n"));
            }
        }
        self.emit_mov_rm(R11, RBP, window);
        self.emit_cmp_rm(R10, R11, offset_of!(AllocationWindow, cutoff) as i32);
        let excluded = self.emit_jcc_rel32_placeholder(0x83);
        let cursor = offset_of!(AllocationWindow, cursor) as i32;
        self.emit_mov_rm(RAX, R11, cursor);
        self.emit_add_rr(RAX, R10);
        self.emit_cmp_rm(RAX, R11, offset_of!(AllocationWindow, limit) as i32);
        let full = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_mov_mr(R11, cursor, RAX);
        self.add_window_counter(plan.counter, 1);
        let bytes = plan.counter + 8;
        self.emit_rex(true, R10, 0, R11);
        self.code.push(0x01);
        self.emit_modrm_disp(R10, R11, bytes as i32);
        self.annotate(format_args!("    add [r11+{bytes}], r10\n"));
        self.emit_sub_rr(RAX, R10);
        if fixed != Some(16) {
            if let Some(seed) = plan.seed {
                let source = self.load_to_reg_or(seed, R11, locations, slots);
                self.emit_sse2_splat(0, source, plan.log);
            } else {
                self.emit_affine_xmm_rr(0xef, 0, 0);
            }
            if let Some(size) = fixed.filter(|&n| n <= 80) {
                for i in 1..=(size - 16).div_ceil(16) {
                    let off = size - i * 16;
                    self.code.extend([0xf3, 0x0f, 0x7f, 0x40, off as u8]);
                    self.annotate(format_args!("    movdqu [rax+{off}], xmm0\n"));
                }
            } else {
                let top = self.code.len();
                self.code.extend([0xf3, 0x42, 0x0f, 0x7f, 0x44, 0x10, 0xf0]);
                self.annotate(format_args!("    movdqu [rax+r10-16], xmm0\n"));
                self.emit_sub_ri8(R10, 16);
                self.emit_cmp_ri8(R10, 16);
                let again = self.emit_jcc_rel32_placeholder(0x87);
                self.patch_rel32(again, top);
            }
        }
        self.emit_mov_ri64(R10, plan.header as i64);
        self.emit_mov_mr(RAX, 0, R10);
        let length = self.load_to_reg_or(plan.len, R10, locations, slots);
        self.emit_mov_mr(RAX, 8, length);
        self.store_val(result, RAX, locations, slots);
        self.code.push(0xe9);
        let done = self.code.len();
        self.code.extend_from_slice(&[0; 4]);
        for patch in large.into_iter().chain([excluded, full]) {
            self.patch_rel32(patch, self.code.len());
        }
        done
    }

    pub(super) fn emit_reservation(
        &mut self,
        func: &SsaFunction,
        insts: &[SsaInst],
        window: i32,
        types: &HashMap<ValueId, Type>,
        locations: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
        buffer: Option<&BufferReservation>,
    ) -> Option<(usize, usize)> {
        if let Some(plan) = buffer {
            return Some((1, self.emit_buffer(plan, insts[0].result, window, locations, slots)));
        }
        let group = Reservation::plan(func, insts)?;
        let total = group.total as i32;
        let objects = group.objects(types);
        let count = objects.len();
        self.annotate(format_args!("    reserve {count} aggregates, {total} bytes\n"));
        self.emit_mov_rm(R11, RBP, window);
        let cutoff = offset_of!(AllocationWindow, cutoff);
        self.emit_rex(true, 0, 0, R11);
        self.code.push(0x83);
        self.emit_modrm_disp(7, R11, cutoff as i32);
        self.code.push(group.largest as u8);
        self.annotate(format_args!("    cmp qword [r11+{cutoff}], {}\n", group.largest));
        let excluded = self.emit_jcc_rel32_placeholder(0x86);
        self.emit_mov_rm(R10, R11, offset_of!(AllocationWindow, cursor) as i32);
        self.emit_lea_mem(RAX, R10, total);
        self.emit_cmp_rm(RAX, R11, offset_of!(AllocationWindow, limit) as i32);
        let full = self.emit_jcc_rel32_placeholder(0x87);
        let mut samples = [0; MAX_GROUP];
        for (i, &(offset, amount)) in group.samples().iter().enumerate() {
            self.adjust_countdown(offset, amount, false);
            samples[i] = self.emit_jcc_rel32_placeholder(0x86);
        }
        self.emit_mov_mr(R11, offset_of!(AllocationWindow, cursor) as i32, RAX);
        for (counter, count, bytes) in group.counters() {
            self.add_window_counter(counter, count as i32);
            self.add_window_counter(counter + 8, bytes as i32);
        }
        let mut offset = 0;
        for (result, header, tag, fields) in objects {
            let start = offset;
            self.emit_mov_ri64(RAX, header as i64);
            self.emit_mov_mr(R10, offset, RAX);
            offset += 8;
            if let Some(tag) = tag {
                if let Ok(small) = i32::try_from(tag) {
                    self.emit_rex(true, 0, 0, R10);
                    self.code.push(0xc7);
                    self.emit_modrm_disp(0, R10, offset);
                    self.code.extend(small.to_le_bytes());
                    self.annotate(format_args!("    mov qword [r10+{offset}], {small}\n"));
                } else {
                    self.emit_mov_ri64(RAX, tag.into());
                    self.emit_mov_mr(R10, offset, RAX);
                }
                offset += 8;
            }
            for &field in fields {
                let src = self.load_to_reg_or(field, RAX, locations, slots);
                self.emit_mov_mr(R10, offset, src);
                offset += 8;
            }
            if start == 0 {
                self.store_val(result, R10, locations, slots);
            } else {
                let dst = Self::result_register(result, locations);
                self.emit_lea_mem(dst, R10, start);
                self.store_val(result, dst, locations, slots);
            }
        }
        debug_assert_eq!(offset, total);
        self.code.push(0xe9);
        let done = self.code.len();
        self.code.extend_from_slice(&[0; 4]);
        for (i, &(offset, amount)) in group.samples().iter().enumerate().rev() {
            self.patch_rel32(samples[i], self.code.len());
            self.adjust_countdown(offset, amount, true);
        }
        self.patch_rel32(excluded, self.code.len());
        self.patch_rel32(full, self.code.len());
        Some((count, done))
    }

    pub(super) fn emit_write_barrier(
        &mut self, mut owner: u8, through_slice: bool, stride: Option<u32>, window: Option<i32>,
    ) {
        let args = self.cc.arg_regs();
        if through_slice {
            self.emit_mov_rm(args[0], owner, 24);
            owner = args[0];
        }
        let mut skip = [None; 3];
        if self.hosted_runtime {
            if through_slice {
                self.emit_test_rr(owner, owner);
                self.code.extend_from_slice(&[0x74, 0]);
                skip[0] = Some(self.code.len() - 1);
            }
            self.emit_rex(false, 0, 0, owner);
            self.code.push(0xf6);
            self.emit_modrm_disp(0, owner, 0);
            let (mask, branch) = if stride.is_some() {
                (0x30, 0x74)
            } else {
                (0x30 | flisp_gc::object::HEADER_REMEMBERED_BIT as u8, 0x7e)
            };
            self.code.push(mask);
            self.annotate(format_args!("    test byte [{}], {mask}\n", reg_name(owner)));
            self.code.extend_from_slice(&[branch, 0]);
            skip[1] = Some(self.code.len() - 1);
        }
        self.emit_mov_rr(args[0], owner);
        if self.hosted_runtime {
            if let Some(stride) = stride {
                self.emit_rex(true, args[2], R11, R10);
                self.code.push(0x8d);
                self.emit_sib(args[2], R10, R11, stride.trailing_zeros() as u8);
                self.annotate(format_args!("    lea {}, [r10 + r11*{stride}]\n", reg_name(args[2])));
                if let Some(slot) = window {
                    self.emit_mov_rm(R11, RBP, slot);
                    self.emit_mov_rr(R10, args[2]);
                    self.emit_sub_rm(R10, R11, offset_of!(AllocationWindow, dirty_card) as i32);
                    self.emit_cmp_ri8(R10, (flisp_gc::heap::CARD_BYTES - 1).try_into().unwrap());
                    self.code.extend_from_slice(&[0x76, 0]);
                    skip[2] = Some(self.code.len() - 1);
                }
            } else {
                self.emit_xor_rr(args[2], args[2]);
            }
        }
        self.emit_mov_rr(args[1], RAX);
        self.emit_runtime_call(RuntimeHelper::WriteBarrier);
        for patch in skip.into_iter().flatten() {
            self.code[patch] = i8::try_from(self.code.len() - patch - 1).unwrap() as u8;
        }
    }
}
