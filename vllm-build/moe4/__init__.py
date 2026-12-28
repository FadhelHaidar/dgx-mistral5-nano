"""Sparse 4-bit routed experts for decode steps of 1..8 tokens (NEMO_MOE4=1). Kernels: moe4.cu."""
import ctypes
import os

import torch

EXPERTS, LAT, TOPK = 512, 768, 10
_SUPPORTED_MIDS = (4096, 2048)
_libs = {}
_scratch = _scratch_mid = _rows = _used = None
_loaded = []
KEEP_ROWS = int(os.environ.get("NEMO_KEEP_ROWS", "0"))  # layers whose row-major copy stays in memory for prompts


def _library(mid):
    if mid not in _libs:
        name = "libnemo_moe4.so" if mid == 4096 else f"libnemo_moe4_{mid}.so"
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), name))
        lib.nemo_moe4_run.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int, ctypes.c_void_p]
        lib.nemo_moe4_expand.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
        lib.nemo_moe4_scratch_bytes.restype = ctypes.c_long
        _libs[mid] = lib
    return _libs[mid]


def _unswizzle(scale):
    """FlashInfer's 128-row x 4-block scale tiles -> plain [experts, rows, blocks]."""
    e, rows, blocks = scale.shape
    return (scale.reshape(e, rows // 128, blocks // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5).reshape(e, rows, blocks))


def _nibbles(scale):
    """Block scales -> 4-bit exponents below each row's largest scale, and those row scales."""
    scale = scale.float().unflatten(-1, (-1, 2)).amax(-1)  # 16-weight blocks come in equal pairs
    top = scale.amax(-1, keepdim=True).clamp_min(2.0**-9)
    k = torch.where(scale > 0, torch.log2(top / scale.clamp_min(2.0**-9)).round(), 15.0).clamp(0, 15)
    return k.to(torch.uint8), top.squeeze(-1)


class Experts:
    keeps_rows = False

    def __init__(self, layer):
        global _scratch, _scratch_mid
        w1, w2 = layer.w13_weight, layer.w2_weight
        mid = w1.shape[1]
        assert mid in _SUPPORTED_MIDS, f"Unsupported moe4 intermediate size {mid} (expected {_SUPPORTED_MIDS})"
        assert w1.shape == (EXPERTS, mid, LAT // 2) and w2.shape == (EXPERTS, LAT, mid // 2)
        self.mid = mid
        self.lib = _library(mid)
        self.w1, device = w1, w1.device
        self.rows1 = torch.empty((EXPERTS, mid, 16), dtype=torch.uint8, device=device)
        self.cols2 = torch.empty((EXPERTS, mid // 32, 33, LAT // 2), dtype=torch.uint8, device=device)
        self.rows2 = torch.empty((EXPERTS, LAT), dtype=torch.float32, device=device)
        for a in range(0, EXPERTS, 32):
            part = slice(a, a + 32)
            k, top = _nibbles(_unswizzle(layer.w13_weight_scale[part]))
            self.rows1[part, :, :12] = k[..., 0::2] | k[..., 1::2] << 4
            top = (top * layer.w13_weight_scale_2[part].float().view(-1, 1)).contiguous()
            self.rows1[part, :, 12:] = top.unsqueeze(-1).view(torch.uint8)
            k, top = _nibbles(_unswizzle(layer.w2_weight_scale[part]))
            k = k.transpose(1, 2)
            self.cols2[part, :, 0] = k[..., 0::2] | k[..., 1::2] << 4
            self.rows2[part] = top * layer.w2_weight_scale_2[part].float().view(-1, 1)
            w = w2[part]
            for odd in range(2):
                c = ((w >> 4) if odd else (w & 15)).transpose(1, 2)
                self.cols2[part, :, 1 + odd::2] = (c[..., 0::2] | c[..., 1::2] << 4).reshape(-1, mid // 32, 16, LAT // 2)
        if _scratch is None:
            _scratch = torch.zeros(self.lib.nemo_moe4_scratch_bytes(), dtype=torch.uint8, device=device)
            _scratch_mid = mid
        else:
            assert _scratch_mid == mid, f"Mixed moe4 intermediate sizes in one process: {_scratch_mid} vs {mid}"

    def run(self, x, weights, ids):
        assert x.dtype == torch.bfloat16 and x.shape[1] == LAT and ids.shape[1] == TOPK
        x, weights, ids = x.contiguous(), weights.float().contiguous(), ids.to(torch.int32).contiguous()
        out = torch.empty_like(x)
        code = self.lib.nemo_moe4_run(
            self.w1.data_ptr(), self.rows1.data_ptr(), self.cols2.data_ptr(), self.rows2.data_ptr(), x.data_ptr(),
            ids.data_ptr(), weights.data_ptr(), out.data_ptr(), _scratch.data_ptr(), x.shape[0],
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"sparse 4-bit expert kernel failed: {code}")
        return out


    def expand(self, ids):
        """Rebuild the row-major second matrix of the routed experts, for prompts."""
        if self.keeps_rows:
            return
        ids = ids.to(torch.int32).contiguous()
        code = self.lib.nemo_moe4_expand(self.cols2.data_ptr(), ids.data_ptr(), _used.data_ptr(), _rows.data_ptr(),
                                           ids.numel(), torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"expert expansion failed: {code}")

    def share_rows(self, layer):
        """Free this layer's row-major copy; all layers rebuild theirs in one shared buffer."""
        global _rows, _used
        if len(_loaded) < KEEP_ROWS:
            self.keeps_rows = True
            return
        if _rows is None:
            _rows = torch.empty_like(layer.w2_weight)
            _used = torch.empty(EXPERTS, dtype=torch.uint8, device=_rows.device)
        _rows.fill_(0)
        every = torch.arange(EXPERTS, device=_rows.device)
        self.expand(every)
        if not torch.equal(_rows, layer.w2_weight):
            raise RuntimeError(f"rebuilt experts differ in {layer.layer_name}")
        layer.w2_weight.data = _rows


def attach(method, layer):
    """Build this layer's decode copy and check it against FlashInfer's kernel."""
    experts = Experts(layer)
    device = layer.w13_weight.device
    gen = torch.Generator(device).manual_seed(len(_loaded))
    worst = 1.0
    for tokens in (1, 2, 5, 8):
        x = torch.randn(tokens, LAT, device=device, generator=gen).to(torch.bfloat16)
        ids = torch.rand(tokens, EXPERTS, device=device, generator=gen).topk(TOPK).indices.to(torch.int32)
        weights = torch.full((tokens, TOPK), 0.316, dtype=torch.float32, device=device)
        ids[:, 7:], weights[:, 7:] = -1, 0.0
        if tokens > 1:
            ids[1:, :7] = ids[0, :7]  # shared experts take the multi-token path
        got = experts.run(x, weights, ids).float()
        want = method.apply(layer, x, weights, ids, None, None).float()
        worst = min(worst, torch.cosine_similarity(got, want, dim=1).min().item())
        ratio = (got.norm() / want.norm()).item()
        if not (worst > 0.95 and 0.9 < ratio < 1.1):
            raise RuntimeError(f"sparse 4-bit experts do not match {layer.layer_name}: cos={worst:.3f} ratio={ratio:.3f}")
    experts.share_rows(layer)
    torch.cuda.empty_cache()
    _loaded.append(layer.layer_name)
    print(f"[moe4] {layer.layer_name} worst cosine {worst:.4f}, torch {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    method._moe4 = experts
    if len(_loaded) == 28:
        # The host shares this memory: fail inside the engine rather than starve the machine.
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("NEMO_MEMORY_CAP", "0.84")))
