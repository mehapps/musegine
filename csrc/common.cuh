// Device helpers shared by every kernel: PDL, NVFP4 / e4m3 conversion with the hardware cvt (kref module doc),
// R256 reductions, bf16 packing, the raw block-scaled and bf16 mma.sync wrappers.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "index.h"

namespace mg {

// ------------------------------------------------------------------------------------------------------------- PDL
// Every kernel calls pdl_wait() right before its first read of the previous kernel's output and pdl_launch() once
// the next kernel may start its prologue. Both are no-ops when the launch carries no programmatic edge.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// ------------------------------------------------------------------------------------------------ loads / stores
__device__ __forceinline__ uint4 ldg_nc_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_v4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ uint32_t ldg_u32(const void* p) { return __ldg(reinterpret_cast<const unsigned int*>(p)); }
__device__ __forceinline__ uint32_t ldg_nc_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

// ---------------------------------------------------------------------------------------------------- conversions
// e4m3 RTNE saturating (cvt.rn.satfinite.e4m3x2.f32), x >= 0 finite
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
  return uint8_t(r & 0xFF);
}
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
  __nv_fp8_e4m3 v;
  v.__x = uint8_t(b);
  return float(v);
}
// two e2m1 codes (lo -> low nibble) with cvt.rn.satfinite.e2m1x2.f32 (sign rule of the kref module doc)
__device__ __forceinline__ uint32_t f32x2_to_e2m1(float lo, float hi) {
  uint32_t r;
  asm("{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u32.u8 %0, t;\n}" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// 8 e2m1 codes (element i in nibble i) -> 4 f16x2 with the hardware cvt, exact (w4a4_decode_cc, fp8 attention)
__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t w, uint32_t h[4]) {
  asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(w));
}

// decode attn r14: the same with the sm_120a bf16 cvt (one F2FP.BF16.E2M1.UNPACK_B per byte), exact: == index.h
// e2m1x8_to_bf16x8's LUT bit for bit (every e2m1 value, -0 included, is a bf16)
__device__ __forceinline__ void e2m1x8_to_bf16x8_hw(uint32_t w, uint32_t h[4]) {
  asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
      " cvt.rn.bf16x2.e2m1x2 %0, b0;\n cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
      " cvt.rn.bf16x2.e2m1x2 %2, b2;\n cvt.rn.bf16x2.e2m1x2 %3, b3;\n}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(w));
}
// bytes 0 and 1 of w (e2m1 pairs) -> 2 bf16x2
__device__ __forceinline__ void e2m1x4_to_bf16x4_hw(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %2;\n"
      " cvt.rn.bf16x2.e2m1x2 %0, b0;\n cvt.rn.bf16x2.e2m1x2 %1, b1;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// e4m3 byte b of s -> bf16x2 (v, v), exact: == bf16x2_bcast(e4m3_to_f32(byte)) (e4m3 values are bf16 values); the
// byte is doubled first, so the cvt's half order does not matter
__device__ __forceinline__ uint32_t e4m3_bcast_bf16x2_hw(uint32_t s, int b) {
  uint32_t r;
  const uint32_t x = __byte_perm(s, 0u, uint32_t(b) * 0x11u);
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.bf16x2.e4m3x2 %0, l;\n}" : "=r"(r) : "r"(x));
  return r;
}

// e2m1 code (4 bits) -> fp32 value, exact
__device__ __forceinline__ float e2m1_dev(uint32_t c) {
  uint32_t i = c & 7, bits = i == 0 ? 0u : (i == 1 ? 0x3F000000u : (((i >> 1) + 126u) << 23) | ((i & 1u) << 22));
  return __uint_as_float(bits | ((c & 8u) << 28));
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf16x2_bcast(float x) {
  __nv_bfloat162 r = __float2bfloat162_rn(x);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// --------------------------------------------------------------------------------------------------------- MMA
// D += A(16x64 e2m1) B(64x8 e2m1) with ue4m3 scales per 16 k (scale_vec::4X); fragment layouts: index.h
__device__ __forceinline__ void mma_nvf4(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                         uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// D += A(16x16 bf16, row) B(16x8 bf16, col), fp32 accumulate
__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// D += A(16x32 e4m3, row) B(32x8 e4m3, col), fp32 accumulate (fp8 prefill attention; layouts: index.h f8_*)
__device__ __forceinline__ void mma_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// cold prefill r7: the same MMA with an f16 accumulator. GeForce Blackwell runs fp8 MMAs with fp32 accumulate at half
// the f16-accumulate rate (RTX Blackwell whitepaper: 5090 FP8 419 vs 838 dense TFLOPS), so this one is 2x the pipe
// rate. d: f16x2 {row g cols 2t, 2t + 1}, {row g + 8}, the fp32 form's c0 c1 / c2 c3 packed.
__device__ __forceinline__ void mma_e4m3_f16(uint32_t d[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// cold prefill r7b: s8 x s8 -> s32 (full rate on GeForce, exact integer sums); fragments as the e4m3 k32 MMA
__device__ __forceinline__ void mma_s8(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// fp32 -> s8 (round to nearest even, saturating; kref: torch.round + clamp to +-127.. -128)
__device__ __forceinline__ uint32_t f32_to_s8(float x) {
  int r;
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(x));
  return uint32_t(r) & 255u;
}
// 2^x, MUFU.EX2 (ex2.approx.ftz: 2^-inf = +0; kref.ex2 models it with torch.exp2)
__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// cold prefill r12 (MG_ATTN_FP8X 16 / 17, kref.ex2_poly): 2^x on the FMA pipe, FlashAttention-4's split of the
// softmax exps between MUFU and FMA. j = rint(x) by the 1.5 x 2^23 trick, f = x - j in [-0.5, 0.5] (exact), a
// degree-3 minimax polynomial (max rel err 7.5e-5, under f16's 2^-12 and far under e4m3's 2^-4), j added to the
// exponent bits. x is clamped at -126 (below, 2^x is 0 for e4m3 P and nothing next to l). Finite x only.
constexpr float EX2P_C0 = 0.9999281167984009f, EX2P_C1 = 0.6932609677314758f, EX2P_C2 = 0.24261054396629333f,
                EX2P_C3 = 0.05517132207751274f;
__device__ __forceinline__ float ex2p(float x) {
  x = fmaxf(x, -126.f);
  const float t = __fadd_rn(x, 12582912.f);
  const float f = __fsub_rn(x, __fsub_rn(t, 12582912.f));
  const float p = __fmaf_rn(__fmaf_rn(__fmaf_rn(EX2P_C3, f, EX2P_C2), f, EX2P_C1), f, EX2P_C0);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));  // (t's low bits = j + 2^22: << 23 = j << 23)
}
// mbarrier + bulk (non-tensor TMA) copy global -> this CTA's smem (sm_90+; cold prefill r7)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(smem_u32(bar)), "r"(parity) : "memory");
}
// generic-proxy accesses of this thread's view before async-proxy (bulk copy) writes
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// bytes (multiple of 16, 16-aligned both sides) global -> smem, completing as tx bytes on bar
__device__ __forceinline__ void bulk_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(smem)), "l"(gmem), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// two fp32 -> e4m3 (lo -> low byte), RTNE saturating (kref.e4m3s)
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// f16x2 -> e4m3x2 (low half -> low byte, as cuda_fp8.hpp's __nv_cvt_halfraw2_to_fp8x2), RTNE saturating
__device__ __forceinline__ uint32_t f16x2_to_e4m3x2(uint32_t h) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h));
  return r;
}
__device__ __forceinline__ uint32_t f16x2_mul(uint32_t a, uint32_t b) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t f16x2_bcast(float x) {
  __half2 r = __float2half2_rn(x);
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* smem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(gmem));
}
// 16 bytes, or 16 zero bytes when !ok (src-size 0: gmem is not read but must be a valid address)
__device__ __forceinline__ void cp_async16_z(void* smem, const void* gmem, bool ok) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(gmem), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// ------------------------------------------------------------------------------------------------- reductions
// R256 tree (kref.rowsum): each thread holds its lane's sequential partial; lanes halve down to one. 256 threads,
// `sm` >= 256 floats, returns the total to every thread. Ends with a barrier, so `sm` may be reused.
__device__ __forceinline__ float tree256(float p, float* sm) {
  const int j = threadIdx.x;
  sm[j] = p;
  __syncthreads();
  if (j < 128) sm[j] = p = __fadd_rn(p, sm[j + 128]);
  __syncthreads();
  if (j < 64) sm[j] = p = __fadd_rn(p, sm[j + 64]);
  __syncthreads();
  if (j < 32) {
    p = __fadd_rn(p, sm[j + 32]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, o));
    if (j == 0) sm[256] = p;
  }
  __syncthreads();
  p = sm[256];
  __syncthreads();
  return p;
}

// 32-lane tree inside one warp (R256 with lanes = 32; every lane gets the lane-0 result: index.h note)
__device__ __forceinline__ float tree32(float p) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, o));
  return p;
}

__device__ __forceinline__ float warp_max(float p) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) p = fmaxf(p, __shfl_xor_sync(0xffffffffu, p, o));
  return p;
}

// r = 1 / sqrt(sum / n + eps) (kref.rms_rsqrt), IEEE ops
__device__ __forceinline__ float rms_r(float sum, float n, float eps) {
  return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, n), eps)));
}

// NVFP4 quantization of one 16-block held by 16 consecutive lanes of a half-warp (one element per lane; kref
// nvfp4_quant): returns this lane's code; lane 0 of the 16 gets the scale byte in *sc.
__device__ __forceinline__ uint32_t quant16_lane(float x, float gs, uint8_t* sc) {
  float a = fabsf(x);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  uint8_t s8 = f32_to_e4m3(__fmul_rn(__fdiv_rn(a, 6.0f), gs));
  float s = e4m3_to_f32(s8);
  float q = s > 0.f ? __fdiv_rn(__fmul_rn(x, gs), s) : 0.f;
  *sc = s8;
  return f32x2_to_e2m1(q, 0.f) & 15u;
}

// NVFP4 quantization of a 16-block held by one thread (x[16]) -> 8 code bytes as two u32 + the scale byte
__device__ __forceinline__ uint8_t quant16_thread(const float x[16], float gs, uint32_t codes[2]) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) a = fmaxf(a, fabsf(x[i]));
  uint8_t s8 = f32_to_e4m3(__fmul_rn(__fdiv_rn(a, 6.0f), gs));
  float s = e4m3_to_f32(s8);
  codes[0] = codes[1] = 0;
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    float q0 = s > 0.f ? __fdiv_rn(__fmul_rn(x[i], gs), s) : 0.f;
    float q1 = s > 0.f ? __fdiv_rn(__fmul_rn(x[i + 1], gs), s) : 0.f;
    uint32_t b = f32x2_to_e2m1(q0, q1);
    codes[i / 8] |= b << (4 * (i % 8));
  }
  return s8;
}

__device__ __forceinline__ float act_scale(float amax) { return __fdiv_rn(ACT_RANGE, fmaxf(amax, 1e-12f)); }

}  // namespace mg
