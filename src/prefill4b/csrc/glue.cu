// glue.cu -- the non-GEMM kernels of the prefill4b pipeline (gemma-3 text, bf16 activations).
// Numerics follow src/cobaltkernel/ref_gemma3.py op by op (fp32 norm, bf16 rounding where HF rounds).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace p4g {

constexpr int GROUP = 128;
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float half_warp_sum(float v) {   // 16-lane groups
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---------------------------------------------------------------- embedding: DENSE4 rows -> bf16 * bf16(sqrt(H))
// W_emb bf16 = bf16((c - z) * s) (dequant_ref rounds once to bf16); h = bf16(W_emb * embed_scale_bf16)
__global__ void embed_kernel(const int32_t* ids, const uint8_t* data, const __half* scale, const uint8_t* zero,
                             bf16* h, int H, int G, float escale) {
  const int t = blockIdx.x, id = ids[t];
  const uint8_t* row = data + (size_t)id * (H / 2);
  for (int j = threadIdx.x * 2; j < H; j += blockDim.x * 2) {
    const int g = j / GROUP;
    const float s = __half2float(scale[(size_t)id * G + g]);
    const float z = (float)zero[(size_t)id * G + g];
    const uint8_t b = row[j >> 1];
    float w0 = bf16r(((float)(b & 0xF) - z) * s), w1 = bf16r(((float)(b >> 4) - z) * s);
    *reinterpret_cast<__nv_bfloat162*>(h + (size_t)t * H + j) = __floats2bfloat162_rn(w0 * escale, w1 * escale);
  }
}

// ---------------------------------------------------------------- fused row kernel (H/8 threads x 8 elements)
// Per row t:
//   src = SRC_BF16 ? in_bf16[t] : bf16(sum_z partial[z][t])           (bf16 GEMM output, like F.linear)
//   if (W_POST)  { y = rmsnorm(src, w_post); h[t] = bf16(h[t] + y) }   (post-norm + residual, in place)
//   x = W_PRE ? rmsnorm(h[t] or src, w_pre) : src
//   for i in 0..NCS-1: out[i][t] = bf16(x * cs[i]);  Asum[i][g][t] = sum of the bf16 values over group g
// rmsnorm(x, w) = bf16( x * rsqrt(mean(x^2) + eps) * (1 + w) ) in fp32.
// LLAMA (PLUS_ONE = false): rmsnorm(x, w) = bf16( bf16(x * rsqrt(mean(x^2) + eps)) * w )  (MistralRMSNorm), and
// W_POST is a PLAIN residual add h[t] = bf16(h[t] + src) with no norm (Mistral has no post-attention / post-FFN norm).
template <bool SRC_BF16, bool W_POST, bool W_PRE, int NCS, bool PLUS_ONE = true>
__global__ void __launch_bounds__(1024) row_kernel(const bf16* in_bf16, const float* partial, int nsplit,
                                                  const bf16* w_post, const bf16* w_pre, bf16* h,
                                                  const __half* cs, bf16* out, float* asum,
                                                  int T, int H, float eps) {   // T = row stride of out/asum/h
  constexpr int V = 8;
  const int t = blockIdx.x, tid = threadIdx.x, j0 = tid * V;
  if (j0 >= H) return;
  float v[V];
  if (SRC_BF16) {
    uint4 raw = *reinterpret_cast<const uint4*>(in_bf16 + (size_t)t * H + j0);
    const bf16* p = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = __bfloat162float(p[i]);
  } else {
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = 0.f;
    for (int z = 0; z < nsplit; ++z) {
      const float4* p = reinterpret_cast<const float4*>(partial + ((size_t)z * T + t) * H + j0);
      float4 a = p[0], b = p[1];
      v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w; v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
    }
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = bf16r(v[i]);
  }
  __shared__ float red[32];
  auto block_sum = [&](float s) {
    s = warp_sum(s);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < (blockDim.x + 31) / 32; ++w) tot += red[w];
    return tot;
  };
  auto rmsnorm = [&](float* x, const bf16* w) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) ss += x[i] * x[i];
    float rr = rsqrtf(block_sum(ss) / (float)H + eps);
    uint4 wr = *reinterpret_cast<const uint4*>(w + j0);
    const bf16* wp = reinterpret_cast<const bf16*>(&wr);
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (PLUS_ONE) x[i] = bf16r(x[i] * rr * (1.f + __bfloat162float(wp[i])));
      else          x[i] = bf16r(bf16r(x[i] * rr) * __bfloat162float(wp[i]));
    }
  };
  if (W_POST) {
    if (PLUS_ONE) rmsnorm(v, w_post);      // llama: plain residual add, no post-norm
    uint4 hr = *reinterpret_cast<const uint4*>(h + (size_t)t * H + j0);
    const bf16* hp = reinterpret_cast<const bf16*>(&hr);
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = bf16r(__bfloat162float(hp[i]) + v[i]);
    uint4 wr;
    bf16* wp = reinterpret_cast<bf16*>(&wr);
#pragma unroll
    for (int i = 0; i < V; ++i) wp[i] = __float2bfloat16(v[i]);
    *reinterpret_cast<uint4*>(h + (size_t)t * H + j0) = wr;
  }
  if (W_PRE) rmsnorm(v, w_pre);
#pragma unroll
  for (int c = 0; c < NCS; ++c) {
    uint4 cr0 = *reinterpret_cast<const uint4*>(cs + (size_t)c * H + j0);
    const __half* cp = reinterpret_cast<const __half*>(&cr0);
    uint4 wr;
    bf16* wp = reinterpret_cast<bf16*>(&wr);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
      float y = bf16r(v[i] * __half2float(cp[i]));
      wp[i] = __float2bfloat16(y);
      s += y;
    }
    *reinterpret_cast<uint4*>(out + ((size_t)c * T + t) * H + j0) = wr;
    s = half_warp_sum(s);                        // 16 threads x 8 = one 128-group
    if ((tid & 15) == 0) asum[((size_t)c * (H / GROUP) + (j0 / GROUP)) * T + t] = s;
  }
}

// ---------------------------------------------------------------- Asum of an arbitrary-width bf16 activation
// A [T, K] bf16 -> asum [K/128][T]; one block per row, each warp takes groups round-robin (32 lanes x 4 elements)
__global__ void asum_kernel(const bf16* A, float* asum, int T, int K) {
  const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int G = K / GROUP;
  for (int g = warp; g < G; g += nw) {
    const uint2 raw = *reinterpret_cast<const uint2*>(A + (size_t)t * K + g * GROUP + lane * 4);
    const bf16* p = reinterpret_cast<const bf16*>(&raw);
    float s = __bfloat162float(p[0]) + __bfloat162float(p[1]) + __bfloat162float(p[2]) + __bfloat162float(p[3]);
    s = warp_sum(s);
    if (lane == 0) asum[(size_t)g * T + t] = s;
  }
}

// ---------------------------------------------------------------- QK-norm + RoPE (in place on the qkv buffer) + KV cache
// qkv [T, nq*D + 2*nkv*D]; block = (token, head) over nq + nkv heads; D/2 threads x 2 elements (i, i + D/2).
// q/k: (optional, wq/wk != nullptr) rmsnorm over D -> bf16; cos/sin = bf16(cos(pos * inv_freq));
// out = bf16(bf16(x*cos) + bf16(rot(x)*sin)).
// K (post-RoPE) and V (raw) are also written to kcache/vcache [nkv][Tcap][D] (one layer's slice) at row pos0 + t --
// the decode megakernel's layout for M = 1 (pf::kv_off with B = 1).
template <bool PLUS_ONE>
__global__ void __launch_bounds__(128) qk_rope_kernel(bf16* qkv, const bf16* wq, const bf16* wk, const float* inv_freq,
                                                      bf16* kcache, bf16* vcache, int T, int Tcap, int nq, int nkv,
                                                      int D, float eps, int pos0, const int* posT) {
  const int t = blockIdx.x, hd = blockIdx.y, i = threadIdx.x;   // D/2 threads
  if (posT != nullptr) {          // position-independent launch (offset prefill): {pos0, T} live in device memory;
    pos0 = posT[0];               // the grid covers the padded rows and rows >= T neither rotate nor touch the cache
    if (t >= posT[1]) return;
  }
  const int row = nq * D + 2 * nkv * D;
  const bool is_q = hd < nq;
  const int h = is_q ? hd : hd - nq;
  bf16* x = qkv + (size_t)t * row + (is_q ? h * D : nq * D + h * D);
  const bf16* w = is_q ? wq : wk;
  float a = __bfloat162float(x[i]), b = __bfloat162float(x[i + D / 2]);
  if (w != nullptr) {
    __shared__ float red[4];
    float ss = warp_sum(a * a + b * b);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int wi = 0; wi < (int)(blockDim.x >> 5); ++wi) tot += red[wi];
    float rr = rsqrtf(tot / (float)D + eps);
    if (PLUS_ONE) {
      a = bf16r(a * rr * (1.f + __bfloat162float(w[i])));
      b = bf16r(b * rr * (1.f + __bfloat162float(w[i + D / 2])));
    } else {
      a = bf16r(bf16r(a * rr) * __bfloat162float(w[i]));
      b = bf16r(bf16r(b * rr) * __bfloat162float(w[i + D / 2]));
    }
  }
  const float ang = (float)(pos0 + t) * inv_freq[i];
  const float c = bf16r(cosf(ang)), s = bf16r(sinf(ang));
  // rotate_half: out[i] = a*c - b*s ; out[i + D/2] = b*c + a*s
  float o0 = bf16r(bf16r(a * c) + bf16r(-b * s));
  float o1 = bf16r(bf16r(b * c) + bf16r(a * s));
  x[i] = __float2bfloat16(o0);
  x[i + D / 2] = __float2bfloat16(o1);
  if (!is_q) {
    bf16* kc = kcache + ((size_t)h * Tcap + pos0 + t) * D;
    kc[i] = __float2bfloat16(o0);
    kc[i + D / 2] = __float2bfloat16(o1);
    const bf16* v = qkv + (size_t)t * row + nq * D + nkv * D + h * D;
    bf16* vc = vcache + ((size_t)h * Tcap + pos0 + t) * D;
    vc[i] = v[i];
    vc[i + D / 2] = v[i + D / 2];
  }
}

// ---------------------------------------------------------------- BLK1632_4 -> DENSE4 expansion (FORMAT.md sec.3.2)
// src row = [mask plane N/8 B][nibble plane N/4 B]; dst row = N/2 B of DENSE4 nibbles.  A pruned position receives the
// group's integer zero code z (0..15 for 4-bit), so it dequantises to EXACTLY (z - z) * s = 0: the expansion is exact.
// One thread per (row, 32-column block): 4 B mask + 8 B codes in, 16 B out.
__global__ void expand_blk1632_kernel(const uint8_t* __restrict__ src, const uint8_t* __restrict__ zero,
                                      uint8_t* __restrict__ dst, int K, int N) {
  const int NB = N >> 5, G = N >> 7;
  const long long total = (long long)K * NB;
  // grid-stride over (row, block) items: a bounded grid (P4_EXPAND_BLOCKS) leaves CTA slots to the concurrent GEMMs
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long long)gridDim.x * blockDim.x) {
  const int r = (int)(idx / NB), t = (int)(idx % NB);
  const uint8_t* row = src + (size_t)r * (size_t)(N * 3 / 8);
#ifdef P4_EXPAND_PLAIN
  const uint32_t mask = __ldg(reinterpret_cast<const uint32_t*>(row + 4 * t));
  const uint2 nib = __ldg(reinterpret_cast<const uint2*>(row + (N >> 3) + 8 * t));
#else
  // streaming (evict-first) loads and stores: the expansion must not evict the GEMMs' A / W tiles from L2
  const uint32_t mask = __ldcs(reinterpret_cast<const uint32_t*>(row + 4 * t));
  const uint2 nib = __ldcs(reinterpret_cast<const uint2*>(row + (N >> 3) + 8 * t));
#endif
  const uint32_t z = zero[(size_t)r * G + (t >> 2)];
  uint32_t out[4] = {0u, 0u, 0u, 0u};
  uint64_t codes = (uint64_t)nib.x | ((uint64_t)nib.y << 32);
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const bool keep = (mask >> j) & 1u;
    const uint32_t c = keep ? (uint32_t)(codes & 0xFu) : z;
    if (keep) codes >>= 4;
    out[j >> 3] |= c << (4 * (j & 7));
  }
#ifdef P4_EXPAND_PLAIN
  *reinterpret_cast<uint4*>(dst + (size_t)r * (size_t)(N >> 1) + 16 * t) = make_uint4(out[0], out[1], out[2], out[3]);
#else
  __stcs(reinterpret_cast<uint4*>(dst + (size_t)r * (size_t)(N >> 1) + 16 * t), make_uint4(out[0], out[1], out[2], out[3]));
#endif
  }
}

// ---------------------------------------------------------------- lm_head GEMV, last row only, DENSE4 tied embedding
// logits[v] = sum_k x[k] * bf16((c - z) * s)   (fp32 accumulate; the torch reference's F.linear on bf16 W_emb)
// 8 lanes per vocab row, 16-byte chunks (32 codes) at lane stride; 256 threads = 32 rows per block.
__global__ void __launch_bounds__(256) lm_head_kernel(const bf16* x, const uint8_t* data, const __half* scale,
                                                      const uint8_t* zero, float* logits, int V, int H, int G) {
  extern __shared__ float xs[];
  for (int j = threadIdx.x; j < H; j += blockDim.x) xs[j] = __bfloat162float(x[j]);
  __syncthreads();
  const int lane8 = threadIdx.x & 7, slot = threadIdx.x >> 3;
  const int v = blockIdx.x * 32 + slot;
  if (v >= V) return;
  const uint8_t* row = data + (size_t)v * (H / 2);
  const int nchunks = H / 32;
  float acc = 0.f;
  for (int c = lane8; c < nchunks; c += 8) {
    const int g = c / 4;
    const float s = __half2float(scale[(size_t)v * G + g]);
    const float z = (float)zero[(size_t)v * G + g];
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + c * 16));
    const uint32_t wds[4] = {raw.x, raw.y, raw.z, raw.w};
    const float* xp = xs + c * 32;
    float part = 0.f;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      uint32_t wv = wds[wi];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        uint32_t byte = (wv >> (8 * b)) & 0xFF;
        float w0 = bf16r(((float)(byte & 0xF) - z) * s), w1 = bf16r(((float)(byte >> 4) - z) * s);
        part += xp[wi * 8 + b * 2] * w0 + xp[wi * 8 + b * 2 + 1] * w1;
      }
    }
    acc += part;
  }
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane8 == 0) logits[v] = acc;
}

// ---------------------------------------------------------------- split-K reduce: bf16 [rows, N] = bf16(sum_z part[z])
__global__ void sum_partials_kernel(const float* __restrict__ part, bf16* __restrict__ out, int nsplit, long long rows, int N) {
  const long long i8 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i8 >= rows * N) return;
  float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int z = 0; z < nsplit; ++z) {
    const float4* p = reinterpret_cast<const float4*>(part + (size_t)z * rows * N + i8);
    float4 a = p[0], b = p[1];
    v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w; v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
  }
  uint4 wr; bf16* wp = reinterpret_cast<bf16*>(&wr);
#pragma unroll
  for (int i = 0; i < 8; ++i) wp[i] = __float2bfloat16(v[i]);
  *reinterpret_cast<uint4*>(out + i8) = wr;
}

// ---------------------------------------------------------------- GEMM scale/zero tables from the artifact's fp16 scale / u8 zero
// mode 2 (exact rescale, gemm.pack_szr): fp32 [G][N][4] = { s, 1/s, bits(bf16x2 of 128+z), 0 }
// mode 0 (fold, gemm.pack_sz):           fp32 [G][N][2] = { s, s * (128+z) }
// Bit-identical to the host versions: s = fp32(fp16), 1/s correctly rounded (__frcp_rn), 128+z exact in bf16.
__global__ void pack_sz_kernel(const __half* __restrict__ scale, const uint8_t* __restrict__ zero, float* __restrict__ out,
                               int N, int G, int mode) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)G * N) return;
  const int g = (int)(i / N), n = (int)(i % N);
  const float s = __half2float(scale[(size_t)n * G + g]);
  const float zv = 128.f + (float)zero[(size_t)n * G + g];
  if (mode == 2) {
    const uint32_t zb = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(zv));
    reinterpret_cast<float4*>(out)[i] = make_float4(s, __frcp_rn(s), __uint_as_float(zb | (zb << 16)), 0.f);
  } else {
    reinterpret_cast<float2*>(out)[i] = make_float2(s, s * zv);
  }
}

}  // namespace p4g

// ================================================================================================ host wrappers
static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

void embed(torch::Tensor ids, torch::Tensor data, torch::Tensor scale, torch::Tensor zero, torch::Tensor h, double escale) {
  const int T = ids.size(0), H = h.size(1), G = H / p4g::GROUP;
  p4g::embed_kernel<<<T, 256, 0, cur()>>>(ids.data_ptr<int32_t>(), data.data_ptr<uint8_t>(),
                                          reinterpret_cast<const __half*>(scale.data_ptr()), zero.data_ptr<uint8_t>(),
                                          reinterpret_cast<p4g::bf16*>(h.data_ptr()), H, G, (float)escale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// src: bf16 [T,H] or fp32 partial [nsplit,T,H]; w_post / w_pre optional; h bf16 [T,H] (updated in place if w_post)
// cs fp16 [ncs, H]; out bf16 [ncs, T, H]; asum fp32 [ncs, H/128, T]
// conv: 0 = gemma ((1 + w) norms, W_POST = post-norm + residual), 1 = llama (w norms, W_POST = plain residual add; pass
// any non-null tensor as w_post to request the add -- its values are not read)
void row_op(torch::Tensor src, c10::optional<torch::Tensor> w_post, c10::optional<torch::Tensor> w_pre, torch::Tensor h,
            torch::Tensor cs, torch::Tensor out, torch::Tensor asum, double eps, int64_t conv) {
  const int T = h.size(0), H = cs.size(1), ncs = cs.size(0);
  TORCH_CHECK(H % 8 == 0 && H / 8 <= 1024 && H % 128 == 0, "row_op: H/8 threads x 8 elements");
  TORCH_CHECK(!w_post || h.size(1) == H);
  const bool src_bf16 = src.scalar_type() == torch::kBFloat16;
  const int rows = src_bf16 ? (int)src.size(0) : T;        // a bf16 source may cover only the first `rows` rows
  const int nsplit = src_bf16 ? 1 : (int)src.size(0);
  const p4g::bf16* in = src_bf16 ? reinterpret_cast<const p4g::bf16*>(src.data_ptr()) : nullptr;
  const float* part = src_bf16 ? nullptr : src.data_ptr<float>();
  const p4g::bf16* wpo = w_post ? reinterpret_cast<const p4g::bf16*>(w_post->data_ptr()) : nullptr;
  const p4g::bf16* wpr = w_pre ? reinterpret_cast<const p4g::bf16*>(w_pre->data_ptr()) : nullptr;
  auto hp = reinterpret_cast<p4g::bf16*>(h.data_ptr());
  auto csp = reinterpret_cast<const __half*>(cs.data_ptr());
  auto op = reinterpret_cast<p4g::bf16*>(out.data_ptr());
  auto ap = asum.data_ptr<float>();
  const float e = (float)eps;
#define ROW_LAUNCH(SB, WP, WR, NCS, PO) \
  p4g::row_kernel<SB, WP, WR, NCS, PO><<<rows, H / 8, 0, cur()>>>(in, part, nsplit, wpo, wpr, hp, csp, op, ap, T, H, e)
#define ROW_NCS(SB, WP, WR, PO) \
  if (ncs == 1) ROW_LAUNCH(SB, WP, WR, 1, PO); else if (ncs == 2) ROW_LAUNCH(SB, WP, WR, 2, PO); else ROW_LAUNCH(SB, WP, WR, 3, PO)
#define ROW_CONV(SB, WP, WR) \
  if (conv == 0) { ROW_NCS(SB, WP, WR, true); } else { ROW_NCS(SB, WP, WR, false); }
  const bool WP = (bool)w_post, WR = (bool)w_pre;
  if (src_bf16) {
    if (WP && WR) { ROW_CONV(true, true, true); } else if (WR) { ROW_CONV(true, false, true); }
    else if (WP) { ROW_CONV(true, true, false); } else { ROW_CONV(true, false, false); }
  } else {
    TORCH_CHECK(WP && WR, "partial-sum source implies (post-norm +) residual + pre-norm");
    ROW_CONV(false, true, true);
  }
#undef ROW_CONV
#undef ROW_NCS
#undef ROW_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// part fp32 [nsplit, rows, N] -> out bf16 [rows, N]
void sum_partials(torch::Tensor part, torch::Tensor out) {
  TORCH_CHECK(part.dim() == 3 && part.is_contiguous() && out.is_contiguous() && part.scalar_type() == torch::kFloat32);
  const int nsplit = part.size(0); const long long rows = part.size(1); const int N = part.size(2);
  TORCH_CHECK(out.numel() == rows * N && N % 8 == 0);
  const long long n8 = rows * N / 8;
  p4g::sum_partials_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, cur()>>>(part.data_ptr<float>(),
      reinterpret_cast<p4g::bf16*>(out.data_ptr()), nsplit, rows, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// scale fp16 [N, G], zero u8 [N, G] -> out fp32 [G, N, 4] (mode 2) or [G, N, 2] (mode 0)
void pack_sz(torch::Tensor scale, torch::Tensor zero, torch::Tensor out, int64_t mode) {
  const int N = scale.size(0), G = scale.size(1);
  TORCH_CHECK(scale.is_contiguous() && zero.is_contiguous() && out.is_contiguous() && (mode == 0 || mode == 2));
  TORCH_CHECK(out.numel() == (int64_t)G * N * (mode == 2 ? 4 : 2) && out.scalar_type() == torch::kFloat32);
  const long long n = (long long)G * N;
  p4g::pack_sz_kernel<<<(unsigned)((n + 255) / 256), 256, 0, cur()>>>(reinterpret_cast<const __half*>(scale.data_ptr()),
      zero.data_ptr<uint8_t>(), out.data_ptr<float>(), N, G, (int)mode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void asum_of(torch::Tensor A, torch::Tensor asum) {
  const int T = A.size(0), K = A.size(1);
  p4g::asum_kernel<<<T, 256, 0, cur()>>>(reinterpret_cast<const p4g::bf16*>(A.data_ptr()), asum.data_ptr<float>(), T, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qk_rope(torch::Tensor qkv, c10::optional<torch::Tensor> wq, c10::optional<torch::Tensor> wk, torch::Tensor inv_freq,
             torch::Tensor kcache, torch::Tensor vcache, int64_t T, int64_t nq, int64_t nkv, int64_t D, double eps,
             int64_t pos0, int64_t conv, c10::optional<torch::Tensor> posT) {
  TORCH_CHECK(D == 256 || D == 128 || D == 64, "qk_rope: head_dim 64/128/256");
  TORCH_CHECK(!posT || (posT->scalar_type() == torch::kInt32 && posT->numel() >= 2 && posT->is_cuda()), "posT: int32 {pos0, T}");
  TORCH_CHECK(kcache.dim() == 3 && kcache.size(0) == nkv && kcache.size(2) == D, "kcache [nkv][Tcap][D]");
  TORCH_CHECK((bool)wq == (bool)wk, "q/k norm weights: both or neither");
  const int Tcap = kcache.size(1);
  TORCH_CHECK(posT || pos0 + T <= Tcap, "KV cache too short");   // posT: the caller checks pos0 + T <= Tcap on the host
  dim3 grid((unsigned)T, (unsigned)(nq + nkv));
  auto wqp = wq ? reinterpret_cast<const p4g::bf16*>(wq->data_ptr()) : nullptr;
  auto wkp = wk ? reinterpret_cast<const p4g::bf16*>(wk->data_ptr()) : nullptr;
  auto launch = [&](auto kern) {
    kern<<<grid, (unsigned)(D / 2), 0, cur()>>>(reinterpret_cast<p4g::bf16*>(qkv.data_ptr()), wqp, wkp,
                                                inv_freq.data_ptr<float>(),
                                                reinterpret_cast<p4g::bf16*>(kcache.data_ptr()),
                                                reinterpret_cast<p4g::bf16*>(vcache.data_ptr()), (int)T, Tcap, (int)nq,
                                                (int)nkv, (int)D, (float)eps, (int)pos0,
                                                posT ? posT->data_ptr<int32_t>() : nullptr);
  };
  if (conv == 0) launch(p4g::qk_rope_kernel<true>); else launch(p4g::qk_rope_kernel<false>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// src: uint8 [K, 3N/8] (BLK1632_4 planes); zero: uint8 [K, N/128]; dst: uint8 [K, N/2] DENSE4
// blocks: 0 = one 256-thread block per 256 (row, block) items; else a bounded grid-stride grid
void expand_blk1632(torch::Tensor src, torch::Tensor zero, torch::Tensor dst, int64_t blocks) {
  const int K = dst.size(0), N = dst.size(1) * 2;
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous() && zero.is_contiguous());
  TORCH_CHECK(src.size(0) == K && src.size(1) == N * 3 / 8 && zero.size(0) == K && zero.size(1) == N / 128 && N % 128 == 0);
  const long long total = (long long)K * (N / 32);
  long long nb = (total + 255) / 256;
  if (blocks > 0 && blocks < nb) nb = blocks;
  p4g::expand_blk1632_kernel<<<(unsigned)nb, 256, 0, cur()>>>(src.data_ptr<uint8_t>(), zero.data_ptr<uint8_t>(),
                                                               dst.data_ptr<uint8_t>(), K, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void lm_head(torch::Tensor x, torch::Tensor data, torch::Tensor scale, torch::Tensor zero, torch::Tensor logits) {
  const int V = logits.size(0), H = x.size(0), G = H / p4g::GROUP;
  p4g::lm_head_kernel<<<(V + 31) / 32, 256, H * 4, cur()>>>(reinterpret_cast<const p4g::bf16*>(x.data_ptr()),
                                                            data.data_ptr<uint8_t>(),
                                                            reinterpret_cast<const __half*>(scale.data_ptr()),
                                                            zero.data_ptr<uint8_t>(), logits.data_ptr<float>(), V, H, G);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
