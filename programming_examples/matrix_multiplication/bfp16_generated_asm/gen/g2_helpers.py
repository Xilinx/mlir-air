"""Case-1 helper functions for gen/g2.py, same symbols and semantics as mlir-air's mm_aie2p.cc:
  zero_f32_mn<SFX>(float *c), linalg_fill_f32_view1x1x{N/8}x{M/8}x8x8xf32as2(float *c): zero the M x N f32 tile;
  f32_to_bf16_n<SFX>(float *src, bf16 *dst, int n) (n a multiple of 16), f32_to_bf16_mn<SFX>(src, dst) (n = M*N):
  f32 -> bf16 with crRnd = conv_even (the reference sets the same mode and converts with the same rounding unit).
Timing: vst x / vlda bm (lat 7) / vst.conv.bf16.fp32 bm, vbcst.32 (lat 2), jnz 5 delay slots (RULES R9, R17, R18, R24).
"""


def _asm_ir(text):
    s = text.replace("$", "$$").replace("$${:uid}", "${:uid}").replace("$$0", "$0")
    return s.replace("\\", "\\5C").replace('"', "\\22").replace("\n", "\\0A")


def helpers_ll(cfg):
    sfx, MN = cfg.suffix, cfg.m * cfg.n
    assert (MN * 4) % 512 == 0
    zero = "\n".join(
        [
            "movs p6, p0; mova r0, #0; movxm r1, #%d" % (MN * 4 // 512),
            "vbcst.32 x0, r0",
            "nop",
            "nop",
            ".p2align 4",
            ".Lz${:uid}:",
            "vst x0, [p6], #64; add r1, r1, #-1",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64; jnz r1, #.Lz${:uid}",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
        ]
    )
    # 16 elements per iteration: load one bm quarter (visible after 7), converting store of it
    cast = "\n".join(
        [
            "movs p6, p0; mov r1, $0",
            "movs p7, p1",
            "jz r1, #.Ld${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Lc${:uid}:",
            "vlda bmll0, [p6], #64; add r1, r1, #-1",
            "nop",
            "jnz r1, #.Lc${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "vst.conv.bf16.fp32 bmll0, [p7], #32",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Ld${:uid}:",
            "nop",
            ".p2align 4",
        ]
    )
    clz = "~{p6},~{r0},~{r1},~{ex0},~{memory}"
    clc = "~{p6},~{p7},~{r1},~{dm0},~{memory}"
    out = []
    for nm in (
        "zero_f32_mn" + sfx,
        "linalg_fill_f32_view1x1x%dx%dx8x8xf32as2" % (cfg.N8, cfg.M8),
    ):
        out.append(
            "define void @%s(ptr %%c) #0 {\n"
            "  %%ci = ptrtoint ptr %%c to i32\n"
            '  call void asm sideeffect "%s", "{p0},%s"(i32 %%ci) #1\n'
            "  ret void\n}" % (nm, _asm_ir(zero), clz)
        )
    out.append(
        "define void @f32_to_bf16_n%s(ptr %%s, ptr %%d, i32 %%n) #0 {\n"
        "  tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)\n"
        "  %%cnt = lshr i32 %%n, 4\n"
        "  %%si = ptrtoint ptr %%s to i32\n"
        "  %%di = ptrtoint ptr %%d to i32\n"
        '  call void asm sideeffect "%s", "r,{p0},{p1},%s"(i32 %%cnt, i32 %%si, i32 %%di) #1\n'
        "  ret void\n}" % (sfx, _asm_ir(cast), clc)
    )
    out.append(
        "define void @f32_to_bf16_mn%s(ptr %%s, ptr %%d) #0 {\n"
        "  call void @f32_to_bf16_n%s(ptr %%s, ptr %%d, i32 %d)\n"
        "  ret void\n}" % (sfx, sfx, MN)
    )
    return "\n".join(out)


def f32acc_helpers_ll():
    """F32 helpers for the gemm_stripe f32-accumulator kernels (cases qkvb / qkvq with --ctype f32):
      zero_c_f32(float *c, int n)                : c[0:n] = 0, n a multiple of 32 (512 B per loop pass + 128 B tail).
      c_f32_to_bf16(float *src, bf16 *dst, int n) : dst[i] = bf16_rne(src[i]), n a multiple of 32; same element order.
    The cast is software-pipelined over one accumulator: per 8-bundle pass four vlda bm quarters (64 f32) and four
    converting stores of the quarters loaded one pass earlier (vlda result at +7, RULES R9/R18); 32-element tail.
    """
    zero = "\n".join(
        [
            "movs p6, p0; mova r0, #0",
            "vbcst.32 x0, r0",
            "jz r1, #.Lzt${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Lz${:uid}:",
            "vst x0, [p6], #64; add r1, r1, #-1",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64; jnz r1, #.Lz${:uid}",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            "vst x0, [p6], #64",
            ".p2align 4",
            ".Lzt${:uid}:",
            "jz r2, #.Lzd${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Lzu${:uid}:",
            "vst x0, [p6], #64; add r2, r2, #-1",
            "vst x0, [p6], #64",
            "jnz r2, #.Lzu${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Lzd${:uid}:",
            "nop",
            ".p2align 4",
        ]
    )
    cast = "\n".join(
        [
            "movs p6, p0",
            "movs p7, p1",
            "jz r1, #.Lct${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            "vlda bmll0, [p6], #64; add r1, r1, #-1",
            "vlda bmlh0, [p6], #64",
            "vlda bmhl0, [p6], #64",
            "vlda bmhh0, [p6], #64",
            "jz r1, #.Lce${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Lc${:uid}:",
            "vlda bmll0, [p6], #64; vst.conv.bf16.fp32 bmll0, [p7], #32; add r1, r1, #-1",
            "vlda bmlh0, [p6], #64; vst.conv.bf16.fp32 bmlh0, [p7], #32",
            "vlda bmhl0, [p6], #64; vst.conv.bf16.fp32 bmhl0, [p7], #32; jnz r1, #.Lc${:uid}",
            "vlda bmhh0, [p6], #64; vst.conv.bf16.fp32 bmhh0, [p7], #32",
            "nop",
            "nop",
            "nop",
            "nop",
            ".p2align 4",
            ".Lce${:uid}:",
            "nop",
            "nop",
            "vst.conv.bf16.fp32 bmll0, [p7], #32",
            "vst.conv.bf16.fp32 bmlh0, [p7], #32",
            "vst.conv.bf16.fp32 bmhl0, [p7], #32",
            "vst.conv.bf16.fp32 bmhh0, [p7], #32",
            ".p2align 4",
            ".Lct${:uid}:",
            "jz r2, #.Lcd${:uid}",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            "vlda bmll0, [p6], #64",
            "vlda bmlh0, [p6], #64",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            "nop",
            "vst.conv.bf16.fp32 bmll0, [p7], #32",
            "vst.conv.bf16.fp32 bmlh0, [p7], #32",
            ".p2align 4",
            ".Lcd${:uid}:",
            "nop",
            ".p2align 4",
        ]
    )
    return """define void @zero_c_f32(ptr %%c, i32 %%n) #0 {
  %%ci = ptrtoint ptr %%c to i32
  %%a = lshr i32 %%n, 7
  %%r = lshr i32 %%n, 5
  %%b = and i32 %%r, 3
  call void asm sideeffect "%s", "{p0},{r1},{r2},~{p6},~{r0},~{ex0},~{memory}"(i32 %%ci, i32 %%a, i32 %%b) #1
  ret void
}

define void @c_f32_to_bf16(ptr %%s, ptr %%d, i32 %%n) #0 {
  tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)
  %%si = ptrtoint ptr %%s to i32
  %%di = ptrtoint ptr %%d to i32
  %%a = lshr i32 %%n, 6
  %%r = lshr i32 %%n, 5
  %%b = and i32 %%r, 1
  call void asm sideeffect "%s", "{p0},{p1},{r1},{r2},~{p6},~{p7},~{dm0},~{memory}"(i32 %%si, i32 %%di, i32 %%a, i32 %%b) #1
  ret void
}""" % (_asm_ir(zero), _asm_ir(cast))
