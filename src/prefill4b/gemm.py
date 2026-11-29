"""Python side of gemm_w4: artifact -> kernel operands, codebooks, Asum, and a reference."""
import torch

MODE_BF16, MODE_PARTIAL, MODE_GEGLU, MODE_SWIGLU = 0, 1, 2, 3
CB_MAGIC, CB_LUT = 0, 1
GROUP = 128


class Codebook:
    """16-entry nibble -> value table L[c] and zero-code -> value table Z[z].  W = s * (L[c] - Z[z])."""
    def __init__(self, levels, zlevels=None, name="int4"):
        self.levels = torch.as_tensor(levels, dtype=torch.float32)
        self.zlevels = self.levels if zlevels is None else torch.as_tensor(zlevels, dtype=torch.float32)
        self.name = name
        assert self.levels.numel() == 16

    def lut256(self, device):
        """uint32 [256]: bf16(L[lo]) | bf16(L[hi]) << 16 for every packed byte."""
        bf = self.levels.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        b = torch.arange(256, dtype=torch.int32)
        lut = bf[b & 0xF] | (bf[b >> 4] << 16)
        return lut.to(torch.int32).contiguous().to(device)


INT4 = Codebook(list(range(16)), name="int4")                    # the artifact's integer codes


def pot_codebook():
    """Signed power-of-two codebook (P2Q strict_pot style, code = s<<3|e -> (-1)^s 2^-e). Table swap only."""
    lv = [(-1.0 if c >> 3 else 1.0) * 2.0 ** (-(c & 7)) for c in range(16)]
    return Codebook(lv, zlevels=[0.0] * 16, name="pot")


def pack_sz(scale_f16, zero_u8, codebook=INT4, magic=True):
    """scale fp16 [N,G], zero u8 [N,G] -> fp32 [G, N, 2] {s, s*Z[z]} for the kernel.
    magic=True uses the CB_MAGIC code value L[c] = 128 + c, i.e. Z[z] = 128 + z."""
    N, G = scale_f16.shape
    s = scale_f16.float()
    z = zero_u8.long()
    if magic:
        zv = (128 + z).float()
    else:
        zv = codebook.zlevels.to(scale_f16.device)[z]
    sz = torch.stack([s, s * zv], dim=-1)                 # [N, G, 2]
    return sz.permute(1, 0, 2).contiguous()               # [G, N, 2]


def pack_szb(scale_f16, zero_u8, codebook=INT4, magic=True):
    """Prescale table for the single-accumulator path: int32 [G, N] = bf16bits(s) | bf16bits(Z[z]) << 16,
    Z[z] = 128 + z for CB_MAGIC (the magic expansion yields 128 + c), else codebook.zlevels[z]."""
    N, G = scale_f16.shape
    s = scale_f16.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    z = zero_u8.long()
    zv = (128 + z).to(torch.bfloat16) if magic else codebook.zlevels.to(scale_f16.device)[z].to(torch.bfloat16)
    zb = zv.view(torch.int16).to(torch.int32) & 0xFFFF
    return (s | (zb << 16)).t().contiguous()


def pack_szr(scale_f16, zero_u8, codebook=INT4, magic=True):
    """Exact-rescale table (prescale=2): fp32 [G, N, 4] = { s, 1/s, bitcast(bf16x2 broadcast of Z[z]), 0 }.  Requires s != 0."""
    assert not (scale_f16 == 0).any(), "exact-rescale path needs nonzero group scales"
    N, G = scale_f16.shape
    z = zero_u8.long()
    zv = (128 + z).to(torch.bfloat16) if magic else codebook.zlevels.to(scale_f16.device)[z].to(torch.bfloat16)
    zb = zv.view(torch.int16).to(torch.int32) & 0xFFFF
    zbits = (zb | (zb << 16)).view(torch.float32)
    sf = scale_f16.float()
    return torch.stack([sf, 1.0 / sf, zbits, torch.zeros_like(sf)], -1).permute(1, 0, 2).contiguous()


def asum(A):
    """fp32 [K/128, M] (transposed) group sums of a bf16 activation (exact w.r.t. what the mma consumes)."""
    M, K = A.shape
    return A.float().view(M, K // GROUP, GROUP).sum(-1).t().contiguous()


def dequant_fp32(data_u8, scale_f16, zero_u8, codebook=INT4):
    """Reference W_hat [N, K] fp32 from DENSE4 bytes (same arithmetic as dequant_ref.dequant_matrix, no col_scale)."""
    N, Kh = data_u8.shape
    lo = (data_u8 & 0xF).long(); hi = (data_u8 >> 4).long()
    q = torch.stack([lo, hi], dim=2).reshape(N, 2 * Kh)
    L = codebook.levels.to(data_u8.device)[q]
    Z = codebook.zlevels.to(data_u8.device)[zero_u8.long()]
    G = scale_f16.shape[1]
    w = (L.view(N, G, GROUP) - Z[:, :, None]) * scale_f16.float()[:, :, None]
    return w.reshape(N, 2 * Kh)


def run(ext, A_list, Asum_list, seg_end, W, SZ, out, mode, splits=1, codebook=CB_MAGIC, lut=None, ocs=None, prescale=False, raster=0, zero=None):
    """prescale: 0/False = fp32-exact Asum/fold (SZ = pack_sz); 1/True = bf16-prescaled B (SZ = pack_szb);
    2 = fp32-exact single-accumulator rescale (SZ = pack_szr).  Asum_list is only read for prescale 0."""
    ps = int(prescale)
    ext.gemm_w4(list(A_list), list(Asum_list) if ps == 0 else [], [int(x) for x in seg_end], W, SZ, out, mode, splits,
                codebook, lut, ocs, ps, int(raster), zero)
    return out
