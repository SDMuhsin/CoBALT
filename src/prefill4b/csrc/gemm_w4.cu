// gemm_w4.cu -- bf16 x W4 -> bf16/fp32 GEMM for the prefill4b stack (sm_120, mma.sync path).
//
//   Y[m, n] = sum_k A[m, k] * W_hat[n, k],   W_hat[n,k] = s[n,g] * (L[c[n,k]] - Z[z[n,g]]),  g = k / 128
//
// A : bf16 row-major [M, K] (already column-scaled by the matrix's col_scale)
// W : DENSE4 nibbles, row-major [N, K/2] bytes, nibble j of row n in byte j>>1, low nibble = even j (artifact as-is)
// SZ: float2 [G][N] = { s[n,g], s[n,g] * Z[z[n,g]] }   (repacked from the artifact's fp16 scale / u8 zero at load time)
// Asum: fp32 [G][M] = sum over the 128 columns of group g of the bf16 A values (exact w.r.t. what the mma consumes)
//
// Mainloop: CTA tile BM x 128 x BK (BM=64: 128 threads = 4 warps along N, warp tile 64x32 = 4 m-tiles x 4 n-tiles of
// m16n8k16, 2 CTAs/SM), STAGES-deep cp.async pipeline, ldmatrix.x4 for A from an XOR-swizzled smem tile, raw nibbles
// for B read as one uint4 per W row per 32 k.  Fragments for k16 step h+1 are loaded before the mma of step h.
// The B fragment is produced in registers as the bf16 *code value* L[c] (no scale, no zero) and accumulated into a
// per-128-group temporary `tmp`; at each group boundary the fold
//     acc += tmp * s[n,g] - (s[n,g] * Z[z[n,g]]) * Asum[m,g]
// is interleaved into the first k16 step of the next group (fp32-exact; one FMA pair per output per group).
// s / Asum slices for the CTA are staged through smem by cp.async with the group's first k-tile (double-buffered).
//
// Codebooks (template CB):
//   CB_MAGIC : L[c] = 128 + c (bf16 0x4300 | c), Z[z] = 128 + z.  The integer codebook, 3 ALU per code pair.
//   CB_LUT   : L[c] from a 256-entry smem table lut[byte] = bf16(L[lo]) | bf16(L[hi]) << 16 -- ANY 16-entry codebook
//              (e.g. power-of-two levels) is a host-side table swap; Z[] likewise goes into SZ on the host.
//
// Modes (template MODE):
//   MODE_BF16    : out bf16 [M][N]
//   MODE_PARTIAL : out fp32 [gridDim.z][M][N]  (split-K partials; the consumer reduces)
//   MODE_GEGLU   : W rows are interleaved (2i = gate_i, 2i+1 = up_i).  Warps 0,1 compute the 64 gate rows of the
//                  CTA tile against A[0] (gate col_scale), warps 2,3 the 64 up rows against A[1]; the epilogue pairs
//                  them through smem: out bf16 [M][N/2] = bf16(bf16(gelu_tanh(bf16(g))) * bf16(u)) [* ocs[i]].
// A selection (non-GEGLU): the CTA picks A[seg] / Asum[seg] by its n0 against seg_end[] (fused qkv has three
// column-scaled copies of the same activation).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace p4 {

constexpr int BN = 128, GROUP = 128;
constexpr int WARPS_N = 4, WM = 64, WN = 32, MT = WM / 16, NT = WN / 8;

enum { MODE_BF16 = 0, MODE_PARTIAL = 1, MODE_GEGLU = 2, MODE_SWIGLU = 3 };
__host__ __device__ constexpr bool mode_dual(int m) { return m == MODE_GEGLU || m == MODE_SWIGLU; }
enum { CB_MAGIC = 0, CB_LUT = 1 };

struct GemmArgs {
  const __nv_bfloat16* A[3];
  const float* Asum[3];
  int seg_end[3];
  const uint8_t* W;           // DENSE4 [N, K/2] bytes, or (BLK) BLK1632_4 planes [N, 3K/8]: [mask K/8][nibbles K/4]
  const uint8_t* zero;        // [N, G] integer zero codes (BLK only: pruned positions are expanded to the zero code)
  const float2* SZ;
  const uint32_t* lut;        // [256] (CB_LUT only)
  const __half* ocs;          // [N/2] (MODE_GEGLU only, nullable)
  void* out;
  int M, N, K, G, Ksplit;
  int raster;   // 0: blockIdx.x = n-tile (fastest), y = m-tile.  1: x = m-tile, y = n-tile -- CTAs that share a W tile run
                // together, so a W larger than L2 is streamed from DRAM once per GEMM instead of once per m-tile
};

__device__ __forceinline__ void ldmatrix_x4(uint32_t* d, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_zero(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));   // (a & b) | c
  return r;
}
// one packed byte (lo nibble = code k, hi nibble = code k+1) -> bf16x2 (L[lo] | L[hi] << 16)
template <int CB>
__device__ __forceinline__ uint32_t expand_pair(uint32_t byte, const uint32_t* lut) {
  if constexpr (CB == CB_MAGIC) {
    return lop3_and_or(byte | (byte << 12), 0x000F000Fu, 0x43004300u);   // 128 + c, exact
  } else {
    return lut[byte];
  }
}

__device__ __forceinline__ uint32_t bf2_sub(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }   // torch F.silu on bf16: fp32 x*sigmoid(x)
__device__ __forceinline__ float gelu_tanh_f(float x) {
  const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;
  float inner = kBeta * (x + kKappa * x * x * x);
  return 0.5f * x * (1.f + tanhf(inner));
}

template <int BM, int BK, int STAGES, bool DUAL, bool BLK = false>
struct Smem {
  static constexpr int A_ROW = BK * 2;                 // bytes per A smem row
  static constexpr int A_MAT = BM * A_ROW;
  static constexpr int NA = DUAL ? 2 : 1;
  static constexpr int A_STAGE = NA * A_MAT;
  static constexpr int B_STAGE = BN * (BK / 2);        // dense nibbles (BLK: the per-stage expansion target)
  static constexpr int STG_MASK = BLK ? BN * (BK / 8) : 0;    // BLK staging: mask plane slice
  static constexpr int STG_NIB = BLK ? BN * (BK / 4) : 0;     //              nibble plane slice
  static constexpr int STG_STAGE = STG_MASK + STG_NIB;
  static constexpr int SZ_BUF = BN * 16;             // PS0: float2 {s, s*Z} per n; PS1: uint32 bf16{s | Z<<16}; PS2: float4 {s, 1/s, bits(bf16x2 Z), 0}
  static constexpr int AS_BUF = NA * BM * 4;
  static constexpr int BLK_LUT = BLK ? 256 * 16 : 0;  // {sel0, sel1, mk0, mk1} per mask byte
  static constexpr int BYTES = STAGES * (A_STAGE + B_STAGE + STG_STAGE) + 2 * SZ_BUF + 2 * AS_BUF + 256 * 4 + BLK_LUT;
  static constexpr int EPI_BYTES = 2 * MT * NT * 4 * 32 * 4;   // GeGLU pairing buffer (reuses the pipeline smem)
  static_assert(!DUAL || EPI_BYTES <= STAGES * (A_STAGE + B_STAGE), "epilogue buffer");
};

// PS: 0 = fp32-exact Asum/fold (two accumulators); 1 = bf16 prescaled B (single acc, bf16 W rounding);
//     2 = fp32-exact RESCALE: B = exact integer (c - z) in bf16, one accumulator kept in units of the current group's
//         scale (acc *= s_prev/s_cur at each group boundary, acc *= s_last at the end). Requires s != 0 (host-checked).
// BLK: W is the BLK1632_4 plane format.  Each stage cp.asyncs the k-tile's mask (BK/8 B) and nibble (BK/4 B) slices
// per W row into a staging area; after the stage's barrier, thread t expands W row t of the tile into the dense
// B smem layout the fragment loader reads (a pruned position receives the group's zero code -> exactly 0 after the
// (c - z) / fold arithmetic), then one more barrier.  The mainloop and fragment path are untouched.
template <int MODE, int CB, int BM, int BK, int STAGES, int PS, bool BLK>
__global__ void __launch_bounds__(32 * (BM / WM) * WARPS_N, (BM == 64) ? 2 : 1) gemm_w4_kernel(const GemmArgs a) {
  constexpr bool DUAL = mode_dual(MODE);
  using SM = Smem<BM, BK, STAGES, DUAL, BLK>;
  static_assert(!BLK || BK == 64, "BLK staging assumes two 32-column blocks per k-tile");
  constexpr int NA = SM::NA;
  constexpr int WARPS_M = BM / WM, THREADS = 32 * WARPS_M * WARPS_N;
  constexpr int TPG = GROUP / BK;                 // k-tiles per group
  constexpr int HS = BK / 16;                     // k16 steps per tile
  constexpr int CPR = BK / 8;                     // 16-byte chunks per A row
  constexpr int A_CHUNKS = BM * CPR;
  constexpr int BCPR = BK / 32;                   // 16-byte chunks per B row (BK nibbles = BK/2 bytes)
  constexpr int B_CHUNKS = BN * BCPR;
  static_assert(STAGES - 1 <= TPG, "the SZ/Asum double buffer needs STAGES-1 <= k-tiles per group (see fold operand read)");
  static_assert(A_CHUNKS * NA % THREADS == 0 && B_CHUNKS % THREADS == 0, "cp.async split");
  static_assert(THREADS >= 64 + NA * BM / 4 && THREADS >= 128, "SZ/Asum cp.async split");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* As = smem;
  uint8_t* Bs = smem + STAGES * SM::A_STAGE;
  uint8_t* Stg = Bs + STAGES * SM::B_STAGE;           // BLK staging (empty otherwise)
  uint8_t* SZs = Stg + STAGES * SM::STG_STAGE;
  uint8_t* ASs = SZs + 2 * SM::SZ_BUF;
  uint32_t* lut = reinterpret_cast<uint32_t*>(ASs + 2 * SM::AS_BUF);
  uint4* blk_lut = reinterpret_cast<uint4*>(lut + 256);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N;
  const int m0 = (a.raster ? blockIdx.x : blockIdx.y) * BM, n0 = (a.raster ? blockIdx.y : blockIdx.x) * BN;
  const int K = a.K, N = a.N;
  const int kbeg = blockIdx.z * a.Ksplit;
  const int ktiles = a.Ksplit / BK;
  // DUAL: warps 0,1 -> gate (even W rows, A[0]); warps 2,3 -> up (odd W rows, A[1])
  const int half = DUAL ? (wn >> 1) : 0;          // which A this warp consumes
  const int wq = DUAL ? (wn & 1) : wn;            // warp's 32-column slot within its half

  if constexpr (CB == CB_LUT) { for (int i = tid; i < 256; i += THREADS) lut[i] = a.lut[i]; }
  if constexpr (BLK) {
    // per mask byte b: byte_perm selectors that gather, for output positions 0..3 (sel0) and 4..7 (sel1), the
    // r-th survivor nibble (r = popcount of the lower bits) from {lo = even survivors, hi = odd survivors} spread to
    // bytes, and the byte masks of the kept positions.
    for (int b = tid; b < 256; b += THREADS) {
      uint32_t sel0 = 0, sel1 = 0, mk0 = 0, mk1 = 0;
      int r = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t s_ = (uint32_t)((r >> 1) | ((r & 1) << 2));
        if (j < 4) { sel0 |= s_ << (4 * j); if ((b >> j) & 1) mk0 |= 0xFFu << (8 * j); }
        else       { sel1 |= s_ << (4 * (j - 4)); if ((b >> j) & 1) mk1 |= 0xFFu << (8 * (j - 4)); }
        r += (b >> j) & 1;
      }
      blk_lut[b] = make_uint4(sel0, sel1, mk0, mk1);
    }
  }

  // ---- A / Asum selection
  const __nv_bfloat16* Ap[NA];
  const float* ASp[NA];
  if constexpr (DUAL) {
    Ap[0] = a.A[0]; Ap[1] = a.A[1]; ASp[0] = a.Asum[0]; ASp[1] = a.Asum[1];
  } else {
    int seg = (n0 >= a.seg_end[0]) + (n0 >= a.seg_end[1]);
    Ap[0] = seg == 0 ? a.A[0] : (seg == 1 ? a.A[1] : a.A[2]);
    ASp[0] = seg == 0 ? a.Asum[0] : (seg == 1 ? a.Asum[1] : a.Asum[2]);
  }

  // ---- per-thread cp.async assignments
  constexpr int A_PER_T = NA * A_CHUNKS / THREADS, B_PER_T = B_CHUNKS / THREADS;
  const uint8_t* a_src[A_PER_T];
  uint32_t a_dst[A_PER_T];
#pragma unroll
  for (int i = 0; i < A_PER_T; ++i) {
    int idx = tid + i * THREADS;
    int which = idx / A_CHUNKS, r = (idx % A_CHUNKS) / CPR, c = idx % CPR;
    a_src[i] = reinterpret_cast<const uint8_t*>(Ap[which] + (size_t)(m0 + r) * K + kbeg) + c * 16;
    a_dst[i] = which * SM::A_MAT + r * SM::A_ROW + ((c ^ ((r * CPR / 8) & (CPR - 1))) << 4);
  }
  const uint8_t* b_src[B_PER_T];
  uint32_t b_dst[B_PER_T];
  const uint8_t* blk_msrc = nullptr; const uint8_t* blk_nsrc = nullptr;    // BLK: this thread's W row slices
#pragma unroll
  for (int i = 0; i < B_PER_T; ++i) {
    int idx = tid + i * THREADS;
    int r = idx / BCPR, c = idx % BCPR;
    b_src[i] = a.W + (size_t)(n0 + r) * (K / 2) + kbeg / 2 + c * 16;
    b_dst[i] = r * (BK / 2) + c * 16;
  }
  if constexpr (BLK) {
    static_assert(THREADS >= BN, "BLK staging: one W row per thread");
    const uint8_t* row = a.W + (size_t)(n0 + (tid & (BN - 1))) * ((size_t)K * 3 / 8);
    blk_msrc = row + kbeg / 8;
    blk_nsrc = row + K / 8 + kbeg / 4;
  }
  constexpr int SZ_T0 = 0, AS_T0 = 64, AS_CH = BM / 4;

  auto issue_stage = [&](int kt, int stage) {
    uint8_t* as = As + stage * SM::A_STAGE;
#pragma unroll
    for (int i = 0; i < A_PER_T; ++i) cp_async16(as + a_dst[i], a_src[i] + (size_t)kt * (BK * 2));
    if constexpr (BLK) {
      if (tid < BN) {
        uint8_t* st = Stg + stage * SM::STG_STAGE;
        cp_async8(st + tid * (BK / 8), blk_msrc + kt * (BK / 8));
        cp_async16(st + SM::STG_MASK + tid * (BK / 4), blk_nsrc + kt * (BK / 4));
      }
    } else {
#pragma unroll
      for (int i = 0; i < B_PER_T; ++i) cp_async16(Bs + stage * SM::B_STAGE + b_dst[i], b_src[i] + kt * (BK / 2));
    }
    if ((kt % TPG) == 0) {
      const int g = (kbeg + kt * BK) / GROUP, buf = (kt / TPG) & 1;
      if (PS == 1) {
        if (tid < 32) cp_async16(SZs + buf * SM::SZ_BUF + tid * 16, reinterpret_cast<const uint32_t*>(a.SZ) + (size_t)g * N + n0 + tid * 4);
      } else if (PS == 2) {
        if (tid < 128) cp_async16(SZs + buf * SM::SZ_BUF + tid * 16, reinterpret_cast<const float4*>(a.SZ) + (size_t)g * N + n0 + tid);
      } else if (tid >= SZ_T0 && tid < SZ_T0 + 64)      // PS 0: float2 {s, s*Z}
        cp_async16(SZs + buf * SM::SZ_BUF + (tid - SZ_T0) * 16, a.SZ + (size_t)g * N + n0 + (tid - SZ_T0) * 2);
      else if (PS == 0 && tid >= AS_T0 && tid < AS_T0 + NA * AS_CH) {
        int w = (tid - AS_T0) / AS_CH, c = (tid - AS_T0) % AS_CH;
        cp_async16(ASs + buf * SM::AS_BUF + w * (BM * 4) + c * 16, ASp[w] + (size_t)g * a.M + m0 + c * 4);
      }
    }
  };

  float acc[MT][NT][4], tmp[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  // B smem row read by this thread for n-tile nt (8 columns of an n8 tile = 8 W rows; lane>>2 picks one)
  int brow[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int r = wq * WN + nt * 8 + (lane >> 2);
    brow[nt] = DUAL ? (2 * r + half) : r;
  }
  // tile-local W row of the two C columns this thread holds in n-tile nt
  auto ncol = [&](int nt, int j) {
    int r = wq * WN + nt * 8 + 2 * (lane & 3) + j;
    return DUAL ? (2 * r + half) : r;
  };
  const uint32_t bsel = 0x4440u | (lane & 3);

  // A ldmatrix byte offsets within a stage per k16 step (m-tiles are 16 rows apart = same swizzle phase)
  uint32_t a_off[HS];
  {
    int r = wm * WM + (lane & 15);
#pragma unroll
    for (int h = 0; h < HS; ++h) {
      int c = h * 2 + (lane >> 4);
      a_off[h] = half * SM::A_MAT + r * SM::A_ROW + ((c ^ ((r * CPR / 8) & (CPR - 1))) << 4);
    }
  }
  static_assert((16 * CPR / 8) % CPR == 0 || CPR >= 8, "swizzle phase must repeat every 16 rows");

  // ---- prologue
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < ktiles) issue_stage(s, s);
    cp_async_commit();
  }

  float2 sz[NT][2];
  float as[MT][2];
  auto load_fold_operands = [&](int buf) {
    const float2* szs = reinterpret_cast<const float2*>(SZs + buf * SM::SZ_BUF);
    const float* ass = reinterpret_cast<const float*>(ASs + buf * SM::AS_BUF) + half * BM;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int j = 0; j < 2; ++j) sz[nt][j] = szs[ncol(nt, j)];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int m = wm * WM + mt * 16 + (lane >> 2);
      as[mt][0] = ass[m];
      as[mt][1] = ass[m + 8];
    }
  };
  auto fold_one = [&](int mt, int nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float2 s = sz[nt][e & 1];
      float v = fmaf(tmp[mt][nt][e], s.x, acc[mt][nt][e]);
      acc[mt][nt][e] = fmaf(-s.y, as[mt][e >> 1], v);
    }
  };

#ifdef P4_NO_AF_DB
  constexpr int AFB = 1;
#else
  constexpr int AFB = 2;
#endif
  uint32_t af[AFB][MT][4];
  uint32_t bf[2][NT][2];
  uint4 braw[NT];
  uint32_t ps_s[NT], ps_z[NT];          // PS: bf16x2 broadcast of s[n,g] and Z[z[n,g]] for this thread's B row
  float rs_cur[NT][2], rs_ratio[NT][2];   // PS 2
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) { rs_cur[nt][0] = rs_cur[nt][1] = 1.f; rs_ratio[nt][0] = rs_ratio[nt][1] = 1.f; }
  // PS 2: current group's scale for the thread's two C columns, and s_prev/s_cur
  auto load_prescale = [&](int pbuf) {
    if constexpr (PS == 1) {
      const uint32_t* t = reinterpret_cast<const uint32_t*>(SZs + pbuf * SM::SZ_BUF);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t w = t[brow[nt]];
        ps_s[nt] = __byte_perm(w, 0, 0x1010);
        ps_z[nt] = __byte_perm(w, 0, 0x3232);
      }
    } else {
      const float4* t = reinterpret_cast<const float4*>(SZs + pbuf * SM::SZ_BUF);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        ps_z[nt] = __float_as_uint(t[brow[nt]].z);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float4 v = t[ncol(nt, j)];
          rs_ratio[nt][j] = rs_cur[nt][j] * v.y;     // s_prev * (1 / s_cur), reciprocal precomputed on the host
          rs_cur[nt][j] = v.x;
        }
      }
    }
  };
  auto load_frags = [&](const uint8_t* as_, const uint8_t* bs, int h, int buf) {
    if ((h & 1) == 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) braw[nt] = *reinterpret_cast<const uint4*>(bs + brow[nt] * (BK / 2) + (h >> 1) * 16);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldmatrix_x4(af[buf % AFB][mt], as_ + a_off[h] + mt * 16 * SM::A_ROW);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      uint32_t w0 = (h & 1) ? braw[nt].z : braw[nt].x;
      uint32_t w1 = (h & 1) ? braw[nt].w : braw[nt].y;
      uint32_t e0 = expand_pair<CB>(__byte_perm(w0, 0, bsel), lut);
      uint32_t e1 = expand_pair<CB>(__byte_perm(w1, 0, bsel), lut);
      if constexpr (PS == 1) {   // bf16( bf16(L[c] - Z) * s ): the subtraction is exact for the integer codebook
        e0 = bf2_mul(bf2_sub(e0, ps_z[nt]), ps_s[nt]);
        e1 = bf2_mul(bf2_sub(e1, ps_z[nt]), ps_s[nt]);
      } else if constexpr (PS == 2) {   // exact integer (L[c] - Z) in bf16; the scale lives in the accumulator
        e0 = bf2_sub(e0, ps_z[nt]);
        e1 = bf2_sub(e1, ps_z[nt]);
      }
      bf[buf][nt][0] = e0;
      bf[buf][nt][1] = e1;
    }
  };

  // BLK: this thread's W row zero codes (one byte per group); the first is loaded before the prologue wait
  const uint8_t* zc_row = nullptr;
  uint32_t zc_cur = 0;
  if constexpr (BLK) {
    zc_row = a.zero + (size_t)(n0 + (tid & (BN - 1))) * a.G + kbeg / GROUP;
    zc_cur = zc_row[0];
  }
  // ---- main loop over groups of TPG k-tiles
  const int ngroups = ktiles / TPG;
  for (int kg = 0; kg < ngroups; ++kg) {
#pragma unroll
    for (int t = 0; t < TPG; ++t) {
      const int kt = kg * TPG + t;
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      {
        int nk = kt + STAGES - 1;
        if (nk < ktiles) issue_stage(nk, nk % STAGES);
        cp_async_commit();
      }
      const int stage = kt % STAGES;
      const uint8_t* as_ = As + stage * SM::A_STAGE;
      const uint8_t* bs = Bs + stage * SM::B_STAGE;
      if constexpr (BLK) {
        if (tid < BN) {
          const uint8_t* st = Stg + stage * SM::STG_STAGE;
          const uint2 mk = *reinterpret_cast<const uint2*>(st + tid * (BK / 8));
          const uint4 nb = *reinterpret_cast<const uint4*>(st + SM::STG_MASK + tid * (BK / 4));
          // zero code of this k-tile's group, prefetched one k-tile ahead (an exposed global load here would
          // serialise a DRAM latency into every k-tile: measured 0.55x before the prefetch)
          const uint32_t zb = zc_cur * 0x01010101u;
          if (kt + 1 < ktiles) zc_cur = zc_row[((kbeg + (kt + 1) * BK) / GROUP) - kbeg / GROUP];
          uint32_t w[8];
#pragma unroll
          for (int blk = 0; blk < 2; ++blk) {
            const uint32_t m = blk ? mk.y : mk.x;
            uint64_t codes = blk ? ((uint64_t)nb.z | ((uint64_t)nb.w << 32)) : ((uint64_t)nb.x | ((uint64_t)nb.y << 32));
#pragma unroll
            for (int q = 0; q < 4; ++q) {           // 4 mask bytes = 4 words of 8 positions
              const uint32_t b8 = (m >> (8 * q)) & 0xFFu;
              const uint32_t win = (uint32_t)codes;                 // next <= 8 survivor nibbles, in order
              codes >>= 4 * __popc(b8);
              const uint32_t lo = win & 0x0F0F0F0Fu, hi = (win >> 4) & 0x0F0F0F0Fu;
              const uint4 e = blk_lut[b8];
              const uint32_t e0 = (__byte_perm(lo, hi, e.x) & e.z) | (zb & ~e.z);   // codes of positions 0..3 as bytes
              const uint32_t e1 = (__byte_perm(lo, hi, e.y) & e.w) | (zb & ~e.w);   // positions 4..7
              const uint32_t t0 = e0 | (e0 >> 4), t1 = e1 | (e1 >> 4);              // bytes 0,2 = nibble pairs
              w[blk * 4 + q] = __byte_perm(t0, t1, 0x6420);
            }
          }
          uint4* dst = reinterpret_cast<uint4*>(Bs + stage * SM::B_STAGE + tid * (BK / 2));
          dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
          dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        }
        __syncthreads();
      }
      if (PS != 0 && t == 0) load_prescale(kg & 1);
      if (AFB == 2) load_frags(as_, bs, 0, 0);
#pragma unroll
      for (int h = 0; h < HS; ++h) {
        const int cur = (AFB == 2) ? (h & 1) : 0;
        if (AFB == 1) load_frags(as_, bs, h, 0);
        if (AFB == 2 && h + 1 < HS) load_frags(as_, bs, h + 1, cur ^ 1);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if constexpr (PS == 1) {
              mma16816(acc[mt][nt], af[cur % AFB][mt], bf[cur][nt][0], bf[cur][nt][1]);
            } else if constexpr (PS == 2) {
              if (t == 0 && h == 0 && kg > 0) {
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][nt][e] *= rs_ratio[nt][e & 1];
              }
              mma16816(acc[mt][nt], af[cur % AFB][mt], bf[cur][nt][0], bf[cur][nt][1]);
            } else if (t == 0 && h == 0) {
              if (kg > 0) fold_one(mt, nt);
              mma16816_zero(tmp[mt][nt], af[cur % AFB][mt], bf[cur][nt][0], bf[cur][nt][1]);
            } else {
              mma16816(tmp[mt][nt], af[cur % AFB][mt], bf[cur][nt][0], bf[cur][nt][1]);
            }
          }
      }
      // operands for this group's fold: read BEFORE the next barrier, after which the cp.async of group kg+2
      // (same buffer parity, issued STAGES-1 tiles ahead) may overwrite them.
      if (PS == 0 && t == TPG - 1) load_fold_operands(kg & 1);
    }
  }
  if constexpr (PS == 0) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) fold_one(mt, nt);
  } else if constexpr (PS == 2) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][nt][e] *= rs_cur[nt][e & 1];
  }
  cp_async_wait<0>();

  // ---- epilogue
  if constexpr (MODE == MODE_PARTIAL) {
    float* out = reinterpret_cast<float*>(a.out) + (size_t)blockIdx.z * a.M * N;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int m = m0 + wm * WM + mt * 16 + (lane >> 2), n = n0 + ncol(nt, 0);
        *reinterpret_cast<float2*>(out + (size_t)m * N + n) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
        *reinterpret_cast<float2*>(out + (size_t)(m + 8) * N + n) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
      }
  } else if constexpr (MODE == MODE_BF16) {
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(a.out);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int m = m0 + wm * WM + mt * 16 + (lane >> 2), n = n0 + ncol(nt, 0);
        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)m * N + n) = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(m + 8) * N + n) = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
      }
  } else {
    // gate warps (half 0) park bf16-rounded g in smem, indexed [wq][mt][nt][e][lane]; up warps (half 1) finish.
    __syncthreads();                                   // everyone is done with the pipeline smem
    float* g_buf = reinterpret_cast<float*>(smem);
    if (half == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            g_buf[(((wq * MT + mt) * NT + nt) * 4 + e) * 32 + lane] = bf16r(acc[mt][nt][e]);
    }
    __syncthreads();
    if (half == 1) {
      __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(a.out);
      const int NO = N / 2;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          int i0 = (n0 >> 1) + wq * WN + nt * 8 + 2 * (lane & 3);   // output column of e = 0 / 2
          float c0 = 1.f, c1 = 1.f;
          if (a.ocs) { c0 = __half2float(a.ocs[i0]); c1 = __half2float(a.ocs[i0 + 1]); }
          float v[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float g = g_buf[(((wq * MT + mt) * NT + nt) * 4 + e) * 32 + lane];
            float u = bf16r(acc[mt][nt][e]);
            float hh = bf16r(bf16r(MODE == MODE_SWIGLU ? silu_f(g) : gelu_tanh_f(g)) * u);
            v[e] = hh * ((e & 1) ? c1 : c0);
          }
          int m = m0 + wm * WM + mt * 16 + (lane >> 2);
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)m * NO + i0) = __floats2bfloat162_rn(v[0], v[1]);
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(m + 8) * NO + i0) = __floats2bfloat162_rn(v[2], v[3]);
        }
    }
  }
}

}  // namespace p4

// ----------------------------------------------------------------------------------------------- host launcher
namespace {
#ifndef P4_BM
#define P4_BM 64
#endif
#ifndef P4_BK
#define P4_BK 64
#endif
#ifndef P4_STAGES
#define P4_STAGES 3
#endif
#ifndef P4_BK_DUAL
#define P4_BK_DUAL 64
#endif
#ifndef P4_STAGES_DUAL
#define P4_STAGES_DUAL 2
#endif

template <int MODE, int CB, int BM, int BK, int STAGES, int PS, bool BLK>
void launch(const p4::GemmArgs& args, int splits, cudaStream_t st) {
  using SM = p4::Smem<BM, BK, STAGES, p4::mode_dual(MODE), BLK>;
  auto kern = p4::gemm_w4_kernel<MODE, CB, BM, BK, STAGES, PS, BLK>;
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM::BYTES);
    attr_set = true;
  }
  TORCH_CHECK(args.M % BM == 0, "M must be a multiple of ", BM);
  dim3 grid(args.raster ? args.M / BM : args.N / p4::BN, args.raster ? args.N / p4::BN : args.M / BM, splits);
  kern<<<grid, 32 * (BM / p4::WM) * p4::WARPS_N, SM::BYTES, st>>>(args);
}
#ifndef P4_BM_PS
#define P4_BM_PS 64
#endif
#ifndef P4_BK_PS
#define P4_BK_PS 64
#endif
#ifndef P4_STAGES_PS
#define P4_STAGES_PS 2
#endif
#ifndef P4_BK_DUAL_PS
#define P4_BK_DUAL_PS 64
#endif
#ifndef P4_STAGES_DUAL_PS
#define P4_STAGES_DUAL_PS 2
#endif
template <int CB, int PS, bool BLK>
void launch_ps(const p4::GemmArgs& args, int mode, int splits, cudaStream_t st) {
  if (mode == p4::MODE_BF16) launch<p4::MODE_BF16, CB, P4_BM_PS, P4_BK_PS, P4_STAGES_PS, PS, BLK>(args, 1, st);
  else if (mode == p4::MODE_PARTIAL) launch<p4::MODE_PARTIAL, CB, P4_BM_PS, P4_BK_PS, P4_STAGES_PS, PS, BLK>(args, splits, st);
  else if (mode == p4::MODE_GEGLU) launch<p4::MODE_GEGLU, CB, P4_BM_PS, P4_BK_DUAL_PS, P4_STAGES_DUAL_PS, PS, BLK>(args, 1, st);
  else launch<p4::MODE_SWIGLU, CB, P4_BM_PS, P4_BK_DUAL_PS, P4_STAGES_DUAL_PS, PS, BLK>(args, 1, st);
}
template <int CB, bool BLK>
void launch_cb(const p4::GemmArgs& args, int mode, int splits, int ps, cudaStream_t st) {
  if (ps == 1) launch_ps<CB, 1, BLK>(args, mode, splits, st);
  else if (ps == 2) launch_ps<CB, 2, BLK>(args, mode, splits, st);
  else {
    if (mode == p4::MODE_BF16) launch<p4::MODE_BF16, CB, P4_BM, P4_BK, P4_STAGES, 0, BLK>(args, 1, st);
    else if (mode == p4::MODE_PARTIAL) launch<p4::MODE_PARTIAL, CB, P4_BM, P4_BK, P4_STAGES, 0, BLK>(args, splits, st);
    else if (mode == p4::MODE_GEGLU) launch<p4::MODE_GEGLU, CB, P4_BM, P4_BK_DUAL, P4_STAGES_DUAL, 0, BLK>(args, 1, st);
    else launch<p4::MODE_SWIGLU, CB, P4_BM, P4_BK_DUAL, P4_STAGES_DUAL, 0, BLK>(args, 1, st);
  }
}
}  // namespace

// A: list of 1..3 bf16 [M,K] tensors; Asum: matching fp32 [G,M] (transposed); seg_end: output-row boundaries for A
// selection.  W: uint8 [N, K/2]; SZ: fp32 [G, N, 2]; out: preallocated (bf16 [M,N] | fp32 [splits,M,N] | bf16 [M,N/2]).
void gemm_w4(std::vector<torch::Tensor> A, std::vector<torch::Tensor> Asum, std::vector<int64_t> seg_end,
             torch::Tensor W, torch::Tensor SZ, torch::Tensor out, int64_t mode, int64_t splits, int64_t codebook,
             c10::optional<torch::Tensor> lut, c10::optional<torch::Tensor> ocs, int64_t prescale, int64_t raster,
             c10::optional<torch::Tensor> zero) {
  const int ps = (int)prescale;   // 0 Asum/fold, 1 bf16 prescale, 2 exact rescale
  TORCH_CHECK(ps >= 0 && ps <= 2);
  TORCH_CHECK(mode >= 0 && mode <= 3, "mode");
  TORCH_CHECK(A.size() >= 1 && A.size() <= 3 && (ps || A.size() == Asum.size()));
  const int M = A[0].size(0), K = A[0].size(1), N = W.size(0), G = K / p4::GROUP;
  const bool blk = W.size(1) == K * 3 / 8;      // BLK1632_4 planes; else DENSE4 nibbles
  TORCH_CHECK((blk || W.size(1) == K / 2) && N % p4::BN == 0 && K % p4::GROUP == 0, "W: [N, K/2] DENSE4 or [N, 3K/8] BLK1632_4");
  TORCH_CHECK(W.is_contiguous());
  if (blk) { TORCH_CHECK(zero.has_value() && zero->is_contiguous() && zero->scalar_type() == torch::kUInt8 && zero->size(0) == N && zero->size(1) == G, "BLK needs zero [N, G] u8"); }
  if (ps == 1) { TORCH_CHECK(SZ.dim() == 2 && SZ.size(0) == G && SZ.size(1) == N && SZ.scalar_type() == torch::kInt32, "prescale table: int32 [G,N] = bf16(s) | bf16(Z)<<16"); }
  else if (ps == 2) { TORCH_CHECK(SZ.dim() == 3 && SZ.size(0) == G && SZ.size(1) == N && SZ.size(2) == 4 && SZ.scalar_type() == torch::kFloat32, "rescale table: fp32 [G,N,4] = {s, 1/s, Zbits, 0}"); }
  else { TORCH_CHECK(SZ.size(0) == G && SZ.size(1) == N && SZ.size(2) == 2 && SZ.scalar_type() == torch::kFloat32); }
  TORCH_CHECK(K % (splits * p4::GROUP) == 0, "Ksplit must be a multiple of 128");
  p4::GemmArgs args{};
  for (size_t i = 0; i < 3; ++i) {
    size_t j = std::min(i, A.size() - 1);
    TORCH_CHECK(A[j].is_contiguous() && A[j].scalar_type() == torch::kBFloat16 && A[j].size(0) == M && A[j].size(1) == K);
    args.A[i] = reinterpret_cast<const __nv_bfloat16*>(A[j].data_ptr());
    if (ps == 0) {
      TORCH_CHECK(Asum[j].is_contiguous() && Asum[j].scalar_type() == torch::kFloat32 && Asum[j].size(0) == G && Asum[j].size(1) == M);
      args.Asum[i] = Asum[j].data_ptr<float>();
    }
    args.seg_end[i] = (i < seg_end.size()) ? (int)seg_end[i] : N;
  }
  args.W = W.data_ptr<uint8_t>();
  args.zero = blk ? zero->data_ptr<uint8_t>() : nullptr;
  args.SZ = reinterpret_cast<const float2*>(SZ.data_ptr());
  args.lut = lut.has_value() ? reinterpret_cast<const uint32_t*>(lut->data_ptr()) : nullptr;
  args.ocs = ocs.has_value() ? reinterpret_cast<const __half*>(ocs->data_ptr()) : nullptr;
  args.out = out.data_ptr();
  args.M = M; args.N = N; args.K = K; args.G = G; args.Ksplit = K / (int)splits; args.raster = (int)raster;
  if (mode == p4::MODE_PARTIAL) { TORCH_CHECK(out.scalar_type() == torch::kFloat32 && out.numel() == (int64_t)splits * M * N); }
  else if (mode == p4::MODE_BF16) { TORCH_CHECK(splits == 1 && out.scalar_type() == torch::kBFloat16 && out.numel() == (int64_t)M * N); }
  else { TORCH_CHECK(splits == 1 && A.size() == 2 && out.scalar_type() == torch::kBFloat16 && out.numel() == (int64_t)M * N / 2); }
  if (codebook == p4::CB_LUT) { TORCH_CHECK(lut.has_value() && lut->numel() == 256 && lut->scalar_type() == torch::kInt32); }
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  if (codebook == p4::CB_MAGIC) {
    if (blk) launch_cb<p4::CB_MAGIC, true>(args, (int)mode, (int)splits, ps, st);
    else launch_cb<p4::CB_MAGIC, false>(args, (int)mode, (int)splits, ps, st);
  } else {
    TORCH_CHECK(!blk, "BLK1632 W is instantiated for the integer (magic) codebook only");
    launch_cb<p4::CB_LUT, false>(args, (int)mode, (int)splits, ps, st);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
