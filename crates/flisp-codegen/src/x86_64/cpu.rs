use super::{IntWidth, Intrinsic, R10, R11, RAX, X86_64Codegen};
use crate::linux_rt::{emit_jcc_rel32, patch_rel32_here};

pub(crate) const CPU_SLOT: u8 = 0;
pub(crate) const FLJX_CPU_OFFSET: i32 = 24;
const LOAD_CPU: [u8; 2] = [0x8b, 0x05];

const AVX2: u8 = 1;
const AVX512: u8 = 2;
const POPCNT: u8 = 4;
const LZCNT: u8 = 8;
const BMI1: u8 = 16;

pub(super) enum Target {
    Fixed(u8),
    Hosted,
    Relocatable(Vec<usize>),
}

impl Target {
    pub(super) fn can_avx2(&self) -> bool {
        !matches!(self, Self::Fixed(features) if features & AVX2 == 0)
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn host_features() -> u8 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            AVX2 | AVX512
        } else {
            AVX2
        };
    }
    0
}

impl X86_64Codegen {
    #[cfg(not(target_arch = "aarch64"))]
    pub(crate) fn for_host(mut self) -> Self {
        let features = host_features();
        #[cfg(target_arch = "x86_64")]
        let features = features
            | (u8::from(std::is_x86_feature_detected!("popcnt")) * POPCNT)
            | (u8::from(std::is_x86_feature_detected!("lzcnt")) * LZCNT)
            | (u8::from(std::is_x86_feature_detected!("bmi1")) * BMI1);
        self.cpu = Target::Fixed(features);
        self
    }

    pub(super) fn emit_bit_count(&mut self, op: Intrinsic, bits: u32) {
        let (feature, opcode, mnemonic) = match op {
            Intrinsic::Popcnt => (POPCNT, 0xb8, "popcnt"),
            Intrinsic::Clz => (LZCNT, 0xbd, "lzcnt"),
            Intrinsic::Ctz => (BMI1, 0xbc, "tzcnt"),
            _ => unreachable!(),
        };
        if bits < 32 {
            if op == Intrinsic::Ctz {
                self.code.push(0x0d);
                self.code.extend_from_slice(&(1u32 << bits).to_le_bytes());
                self.code.extend_from_slice(&[0x0f, 0xbc, 0xc0]);
                return;
            }
            self.code.extend_from_slice(&[0x0f, if bits == 8 { 0xb6 } else { 0xb7 }, 0xc0]);
        }
        if matches!(self.cpu, Target::Fixed(features) if features & feature != 0) {
            let reg = if bits == 64 { "rax" } else { "eax" };
            self.annotate(format_args!("    {mnemonic} {reg}, {reg}\n"));
            self.code.push(0xf3);
            self.emit_rex(bits == 64, RAX, 0, RAX);
            self.code.extend_from_slice(&[0x0f, opcode, 0xc0]);
            if op == Intrinsic::Clz && bits < 32 {
                self.emit_sub_ri8(RAX, (32 - bits) as i8);
            }
        } else if op == Intrinsic::Popcnt {
            if bits == 32 {
                self.normalize_int(RAX, IntWidth::U32);
            }
            self.emit_swar_popcnt();
        } else {
            let leading = op == Intrinsic::Clz;
            self.emit_rex(bits == 64, R10, 0, RAX);
            self.code.extend_from_slice(&[0x0f, opcode, 0xd0]);
            let zero = if leading { 2 * bits - 1 } else { bits };
            self.emit_mov_ri64(RAX, i64::from(zero));
            self.emit_cmov_rr(0x85, RAX, R10);
            if leading {
                self.code.extend_from_slice(&[0x83, 0xf0, (bits - 1) as u8]);
            }
        }
    }

    fn emit_swar_popcnt(&mut self) {
        self.emit_mov_rr(R10, RAX);
        self.code.extend_from_slice(&[0x49, 0xD1, 0xEA]);
        self.emit_mov_ri64(R11, 0x5555_5555_5555_5555u64 as i64);
        self.emit_and_rr(R10, R11);
        self.emit_sub_rr(RAX, R10);
        self.emit_mov_rr(R10, RAX);
        self.code.extend_from_slice(&[0x49, 0xC1, 0xEA, 2]);
        self.emit_mov_ri64(R11, 0x3333_3333_3333_3333u64 as i64);
        self.emit_and_rr(RAX, R11);
        self.emit_and_rr(R10, R11);
        self.emit_add_rr(RAX, R10);
        self.emit_mov_rr(R10, RAX);
        self.code.extend_from_slice(&[0x49, 0xC1, 0xEA, 4]);
        self.emit_add_rr(RAX, R10);
        self.emit_mov_ri64(R11, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64);
        self.emit_and_rr(RAX, R11);
        self.emit_mov_ri64(R11, 0x0101_0101_0101_0101u64 as i64);
        self.emit_imul_rr(RAX, R11);
        self.code.extend_from_slice(&[0x48, 0xC1, 0xE8, 56]);
    }

    fn begin_feature(&mut self, feature: u8) -> Option<usize> {
        if let Target::Fixed(features) = self.cpu {
            return (features & feature != 0).then_some(self.code.len());
        }
        self.code.extend_from_slice(&LOAD_CPU);
        let offset = self.code.len();
        self.code.extend_from_slice(&[0; 4]);
        if let Target::Relocatable(sites) = &mut self.cpu {
            sites.push(offset);
        } else {
            self.patch_rel32(offset, 0);
        }
        self.code.extend_from_slice(&[0xa8, feature]);
        let token = self.emit_jcc_rel32_placeholder(0x84);
        self.annotate(format_args!(
            "    mov eax, [rip + cpu]\n    test al, {feature}\n    jz .fallback_{token}\n"
        ));
        Some(token)
    }

    fn end_feature(&mut self, token: usize) -> bool {
        if matches!(self.cpu, Target::Fixed(_)) {
            return true;
        }
        self.patch_rel32(token, self.code.len());
        self.annotate(format_args!(".fallback_{token}:\n"));
        false
    }

    pub(super) fn begin_avx2(&mut self) -> Option<usize> {
        self.begin_feature(AVX2)
    }

    pub(super) fn end_avx2(&mut self, token: usize) -> bool {
        self.end_feature(token)
    }

    pub(super) fn begin_avx512(&mut self) -> Option<usize> {
        self.begin_feature(AVX512)
    }

    pub(super) fn end_avx512(&mut self, token: usize) -> bool {
        self.end_feature(token)
    }
}

pub(crate) fn validate_cpu_load(code: &[u8], offset: usize) -> Result<(), String> {
    if offset < LOAD_CPU.len()
        || code.len().saturating_sub(offset) < 4
        || code[offset - LOAD_CPU.len()..offset] != LOAD_CPU
        || code[offset..offset + 4] != [0; 4]
    {
        return Err(format!("invalid CPU feature relocation at {offset}"));
    }
    Ok(())
}

pub(crate) fn patch_cpu_load(code: &mut [u8], offset: usize, target: i64) -> Result<(), String> {
    validate_cpu_load(code, offset)?;
    let disp = i32::try_from(target - (offset + 4) as i64)
        .map_err(|_| "CPU feature out of RIP-relative range")?;
    code[offset..offset + 4].copy_from_slice(&disp.to_le_bytes());
    Ok(())
}

pub(crate) fn emit_cpu_probe(code: &mut Vec<u8>) {
    const XSAVE_OSXSAVE_AVX: u32 = (1 << 26) | (1 << 27) | (1 << 28);
    code.extend_from_slice(&[0x45, 0x31, 0xdb]);
    code.extend_from_slice(&[0x31, 0xc0, 0x0f, 0xa2, 0x83, 0xf8, 7]);
    let no_leaf7 = emit_jcc_rel32(code, 0x82);
    code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0x0f, 0xa2]);
    code.extend_from_slice(&[0x81, 0xe1]);
    code.extend_from_slice(&XSAVE_OSXSAVE_AVX.to_le_bytes());
    code.extend_from_slice(&[0x81, 0xf9]);
    code.extend_from_slice(&XSAVE_OSXSAVE_AVX.to_le_bytes());
    let no_avx = emit_jcc_rel32(code, 0x85);
    code.extend_from_slice(&[0xb8, 7, 0, 0, 0, 0x31, 0xc9, 0x0f, 0xa2]);
    code.extend_from_slice(&[0x31, 0xc9, 0x0f, 0x01, 0xd0]);
    emit_vector_tier(code);
    patch_rel32_here(code, no_leaf7);
    patch_rel32_here(code, no_avx);
}

const F_DQ_BW_VL: u32 = (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31);

fn emit_vector_tier(code: &mut Vec<u8>) {
    const XMM_YMM: u8 = 0x06;
    const XMM_YMM_OPMASK_ZMM: u8 = 0xe6;
    code.extend_from_slice(&[0xf6, 0xc3, 1 << 5]);
    let no_avx2 = emit_jcc_rel32(code, 0x84);
    code.extend_from_slice(&[0x24, XMM_YMM_OPMASK_ZMM, 0x89, 0xc1, 0x24, XMM_YMM, 0x3c, XMM_YMM]);
    let no_ymm_state = emit_jcc_rel32(code, 0x85);
    code.extend_from_slice(&[0x41, 0xb3, AVX2, 0x80, 0xf9, XMM_YMM_OPMASK_ZMM]);
    let no_zmm_state = emit_jcc_rel32(code, 0x85);
    code.extend_from_slice(&[0x81, 0xe3]);
    code.extend_from_slice(&F_DQ_BW_VL.to_le_bytes());
    code.extend_from_slice(&[0x81, 0xfb]);
    code.extend_from_slice(&F_DQ_BW_VL.to_le_bytes());
    let no_avx512 = emit_jcc_rel32(code, 0x85);
    code.extend_from_slice(&[0x41, 0xb3, AVX2 | AVX512]);
    for branch in [no_avx2, no_ymm_state, no_zmm_state, no_avx512] {
        patch_rel32_here(code, branch);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::jit::{HOST_CALLING_CONV as HOST_CC, install_test_kernel};
    use crate::x86_64::{CallingConv, RBX};

    #[test]
    fn standalone_cpu_probe_agrees_with_host() {
        let mut cg = X86_64Codegen::new(CallingConv::SysV);
        cg.emit_push(RBX);
        emit_cpu_probe(&mut cg.code);
        cg.emit_mov_rr(RAX, R11);
        cg.emit_pop(RBX);
        cg.emit_ret();
        let jit = install_test_kernel(cg.code, 0);
        assert_eq!(
            unsafe { jit.call_0_i64("kernel") },
            Some(i64::from(host_features()))
        );
    }

    #[test]
    fn linked_dispatch_resolves_the_same_runtime_slot_in_elf_and_pe() {
        use crate::elf::{BSS_SIZE, BSS_VADDR};
        use crate::linux_rt::{LINUX_TEXT_VADDR, start_linux_text};
        use crate::pe::PeManagedLayout;
        use crate::windows_rt::{WIN_BSS_SIZE, start_windows_text};

        let mut cg = X86_64Codegen::new_object(CallingConv::SysV);
        let token = cg.begin_avx2().unwrap();
        cg.emit_ret();
        assert!(!cg.end_avx2(token));
        cg.emit_ret();
        let Target::Relocatable(sites) = cg.cpu else {
            unreachable!()
        };
        let site = sites[0];
        let resolve = |text: &[u8], site: usize, base: usize| {
            let disp = i32::from_le_bytes(text[site..site + 4].try_into().unwrap());
            (base + site + 4).checked_add_signed(disp as isize).unwrap()
        };
        let (elf, linux) = start_linux_text();
        let base = LINUX_TEXT_VADDR as usize + elf.len();
        let (mut pe, mut windows) = start_windows_text();
        let user = pe.len();
        pe.extend_from_slice(&cg.code);
        windows
            .patch_helper(&mut pe[user..], user, site, CPU_SLOT)
            .unwrap();
        let layout = PeManagedLayout::compute(pe.len(), 8192, &[], WIN_BSS_SIZE, 4096).unwrap();
        windows.finalize_rip_patches(&mut pe, &layout).unwrap();
        linux
            .patch_helper(&mut cg.code, base, site, CPU_SLOT)
            .unwrap();
        let offset = resolve(&cg.code, site, base) - BSS_VADDR as usize;
        assert!(offset < BSS_SIZE as usize);
        assert_eq!(
            resolve(&pe, user + site, layout.text_rva),
            layout.bss_rva + offset
        );
        assert!(
            linux
                .patch_helper(&mut cg.code, base, site, CPU_SLOT)
                .is_err()
        );
        assert!(
            windows
                .patch_helper(&mut pe[user..], user, site, CPU_SLOT)
                .is_err()
        );
    }

    #[test]
    fn vector_tier_requires_all_cpuid_and_xcr0_bits() {
        let mut cg = X86_64Codegen::new(HOST_CC);
        let args = HOST_CC.arg_regs();
        cg.emit_push(RBX);
        cg.emit_mov_rr(RBX, args[0]);
        cg.emit_mov_rr(RAX, args[1]);
        cg.emit_mov_ri64(R11, 0);
        emit_vector_tier(&mut cg.code);
        cg.emit_mov_rr(RAX, R11);
        cg.emit_pop(RBX);
        cg.emit_ret();
        let jit = install_test_kernel(cg.code, 0);
        let tier = |features, state| unsafe { jit.call_2_u64("kernel", features, state).unwrap() };
        let (features, state) = (0xc003_0020u64, 0xe7u64);
        assert_eq!(tier(features, state), u64::from(AVX2 | AVX512));
        assert_eq!(tier(features & !(1 << 5), state), 0);
        for bit in [1, 2] {
            assert_eq!(tier(features, state & !(1 << bit)), 0);
        }
        for bit in [5, 6, 7] {
            assert_eq!(tier(features, state & !(1 << bit)), u64::from(AVX2));
        }
        for bit in [16, 17, 30, 31] {
            assert_eq!(tier(features & !(1 << bit), state), u64::from(AVX2));
        }
    }

    #[test]
    fn bit_counts_respect_width_zero_and_independent_host_extensions() {
        for (op, opcode, available) in [
            (Intrinsic::Clz, 0xbd, std::is_x86_feature_detected!("lzcnt")),
            (Intrinsic::Ctz, 0xbc, std::is_x86_feature_detected!("bmi1")),
            (Intrinsic::Popcnt, 0xb8, std::is_x86_feature_detected!("popcnt")),
        ] {
            for bits in [8, 16, 32, 64] {
                for host in [false, true] {
                    let mut cg = X86_64Codegen::new(HOST_CC);
                    if host {
                        cg = cg.for_host();
                    }
                    cg.emit_mov_rr(RAX, HOST_CC.arg_regs()[0]);
                    cg.emit_bit_count(op, bits);
                    cg.emit_ret();
                    if bits == 64 {
                        let hardware = cg.code.windows(5).any(|x| x == [0xf3, 0x48, 0x0f, opcode, 0xc0]);
                        assert_eq!(hardware, host && available, "{op:?}");
                    }
                    let jit = install_test_kernel(cg.code, 0);
                    let mask = u64::MAX >> (64 - bits);
                    for x in [0, !mask, 1, 1 << (bits - 1), u64::MAX, 0xcafe_d00d_8001_2080] {
                        let value = x & mask;
                        let expected = match op {
                            Intrinsic::Clz => value.leading_zeros() - (64 - bits),
                            Intrinsic::Ctz => value.trailing_zeros().min(bits),
                            Intrinsic::Popcnt => value.count_ones(),
                            _ => unreachable!(),
                        };
                        assert_eq!(
                            unsafe { jit.call_1_i64("kernel", x as i64) },
                            Some(i64::from(expected)),
                            "{op:?} {bits} {x:#x} host={host}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn literal_search_keeps_the_lowest_lane_across_cpu_tiers() {
        for features in [0, host_features()] {
            for needle in [b"\0".as_slice(), b"xx", b"xy"] {
                for contains in [false, true] {
                    let mut cg = X86_64Codegen::new(HOST_CC);
                    cg.cpu = Target::Hosted;
                    cg.code.extend_from_slice(&u32::from(features).to_le_bytes());
                    let args = HOST_CC.arg_regs();
                    cg.emit_mov_rr(R10, args[0]);
                    cg.emit_mov_rr(R11, args[1]);
                    cg.emit_literal_search(needle, contains);
                    cg.emit_ret();
                    let jit = install_test_kernel(cg.code, 4);
                    let run: unsafe extern "C" fn(*const u8, usize) -> usize =
                        unsafe { std::mem::transmute(jit.fn_ptr("kernel").unwrap()) };
                    let mut buf = [b'a'; 16 + 260];
                    for n in [0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 66, 127, 128, 129, 257] {
                        buf.fill(b'a');
                        for pos in (0..=n).rev() {
                            buf[16 + pos..16 + pos + needle.len()].copy_from_slice(needle);
                            let hit = buf[16..16 + n].windows(needle.len()).position(|w| w == needle);
                            let expected = if contains { usize::from(hit.is_some()) } else { hit.unwrap_or(usize::MAX) };
                            assert_eq!(unsafe { run(buf.as_ptr(), n) }, expected, "{features} {needle:?} {n} {pos}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_byte_search_returns_absolute_offsets_across_cpu_tiers() {
        use crate::x86_64::{R8, R9};
        for features in [0, host_features()] {
            let mut cg = X86_64Codegen::new(HOST_CC);
            cg.cpu = Target::Hosted;
            cg.code.extend_from_slice(&u32::from(features).to_le_bytes());
            let args = HOST_CC.arg_regs();
            cg.emit_mov_rr(R10, args[3]);
            cg.emit_mov_rr(R11, args[1]);
            cg.emit_mov_rr(R9, args[2]);
            cg.emit_mov_rr(R8, args[0]);
            let token = cg.begin_avx2().unwrap();
            cg.emit_avx2_byte_find(None, true);
            cg.end_avx2(token);
            cg.emit_sse2_byte_find(None, true);
            let jit = install_test_kernel(cg.code, 4);
            let run: unsafe extern "C" fn(*const u8, usize, usize, u8) -> usize =
                unsafe { std::mem::transmute(jit.fn_ptr("kernel").unwrap()) };
            let mut buf = [0u8; 512];
            for lo in 1..=32 {
                for len in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 385] {
                    let hi = lo + len;
                    buf.fill(255);
                    buf[lo..hi].fill(0);
                    for first in (lo..=hi).rev() {
                        buf[first] = 255;
                        assert_eq!(unsafe { run(buf.as_ptr(), lo, hi, 255) }, first, "{features} {lo} {hi}");
                    }
                }
            }
        }
    }

    #[test]
    fn packed_sums_preserve_seeds_and_low_lanes_across_cpu_tiers() {
        use flisp_ir::{FloatWidth, Type, ValueId};
        let values: Vec<_> = (0..513u32).map(|x| (x as f32 - 128.5).to_bits()).collect();
        for features in [0, host_features()] {
            for ty in [Type::Float(FloatWidth::F32), Type::Int(IntWidth::I16)] {
                let mut cg = X86_64Codegen::new(HOST_CC);
                cg.cpu = Target::Hosted;
                cg.code.extend_from_slice(&u32::from(features).to_le_bytes());
                let args = HOST_CC.arg_regs();
                cg.emit_mov_rr(R10, args[0]);
                cg.emit_mov_rr(R11, args[1]);
                cg.emit_mov_rr(RAX, args[2]);
                let sum = crate::runtime_abi::Reduction::new(Intrinsic::ReduceFast, &ty, &[ValueId(0), ValueId(1)], None);
                cg.emit_reduction(&sum, &ty);
                cg.emit_ret();
                let jit = install_test_kernel(cg.code, 4);
                let run: unsafe extern "C" fn(*const u32, usize, u64) -> u64 =
                    unsafe { std::mem::transmute(jit.fn_ptr("kernel").unwrap()) };
                let int = matches!(ty, Type::Int(_));
                let seed = if int { 12345 } else { u64::from(9.5f32.to_bits()) };
                let mut expected = seed;
                for len in 0..512 {
                    assert_eq!(unsafe { run(values.as_ptr(), len, seed) }, expected, "{ty:?} {features} {len}");
                    expected = if int {
                        let v = (values[len / 2] >> (16 * (len % 2))) as i16;
                        (expected as i16).wrapping_add(v) as u64
                    } else {
                        u64::from((f32::from_bits(expected as u32) + f32::from_bits(values[len])).to_bits())
                    };
                }
            }
        }
    }

    #[test]
    fn wide_sums_dispatch_before_reading_and_preserve_tails_and_wrapping() {
        let (init, scale, bias) = (u64::MAX - 5, 0x1234_5678_8000_00ff, 0xfedc_ba98_7654_3210);
        let words: Vec<_> = (0..641u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let octets: Vec<_> = words.iter().map(|&x| x as u8).collect();
        for bytes in [false, true] {
            let mut cg = X86_64Codegen::new(HOST_CC).for_host();
            cg.emit_simd_input(false);
            let prefix = cg.code.len();
            let wide = cg.avx512_sum(init, scale, bias, bytes);
            assert_eq!(wide, host_features() & AVX512 != 0);
            let entry = if wide {
                0
            } else {
                assert_eq!(cg.code.len(), prefix);
                cg.cpu = Target::Hosted;
                cg.code.splice(..0, u32::from(host_features()).to_le_bytes());
                assert!(!cg.avx512_sum(init, scale, bias, bytes));
                cg.emit_sse2_packed_sum(init, scale, bias, bytes);
                4
            };
            let jit = install_test_kernel(cg.code, entry);
            let mut expected = init;
            for n in 0..words.len() {
                let value = if bytes {
                    unsafe { jit.call_slice_u8_to_u64("kernel", &octets[1..1 + n]) }
                } else {
                    unsafe { jit.call_slice_u64_to_u64("kernel", &words[1..1 + n]) }
                };
                assert_eq!(value, Some(expected), "bytes={bytes} n={n}");
                if n + 1 < words.len() {
                    let x = if bytes { u64::from(octets[n + 1]) } else { words[n + 1] };
                    expected = expected.wrapping_add(x.wrapping_mul(scale)).wrapping_add(bias);
                }
            }
        }
    }

    #[test]
    fn relocated_dispatch_preserves_slice_arguments_on_both_abis() {
        for cc in [CallingConv::SysV, CallingConv::Win64] {
            for (flags, expected) in [(0, 33), (AVX2, 47), (AVX2 | AVX512, 320)] {
                let mut cg = X86_64Codegen::new_object(cc);
                cg.code.extend_from_slice(&u32::from(flags).to_le_bytes());
                let entry = cg.code.len();
                let args = cc.arg_regs();
                let wide = cg.begin_avx512().unwrap();
                cg.emit_mov_rr(RAX, args[0]);
                for &arg in &args[1..4] {
                    cg.emit_imul_rr(RAX, arg);
                }
                cg.emit_ret();
                assert!(!cg.end_avx512(wide));
                let token = cg.begin_avx2().unwrap();
                cg.emit_mov_rr(RAX, args[0]);
                for &arg in &args[1..4] {
                    cg.emit_add_rr(RAX, arg);
                }
                cg.emit_ret();
                assert!(!cg.end_avx2(token));
                cg.emit_mov_rr(RAX, args[0]);
                for &arg in &args[1..4] {
                    cg.emit_sub_rr(RAX, arg);
                }
                cg.emit_ret();
                let Target::Relocatable(sites) = cg.cpu else {
                    unreachable!()
                };
                assert_eq!(sites.len(), 2);
                for site in sites {
                    patch_cpu_load(&mut cg.code, site, 0).unwrap();
                }
                let jit = install_test_kernel(cg.code, entry);
                let kernel = jit.fn_ptr("kernel").unwrap();
                let value = unsafe {
                    match cc {
                        CallingConv::SysV => std::mem::transmute::<
                            _,
                            extern "sysv64" fn(i64, i64, i64, i64) -> i64,
                        >(kernel)(40, 1, 2, 4),
                        CallingConv::Win64 => std::mem::transmute::<
                            _,
                            extern "win64" fn(i64, i64, i64, i64) -> i64,
                        >(kernel)(40, 1, 2, 4),
                    }
                };
                assert_eq!(value, expected);
            }
        }
    }
}
