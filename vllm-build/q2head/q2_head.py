import ctypes
from pathlib import Path

import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops


@triton.jit
def _scatter(exact, ids, scores, result, MARGIN: tl.constexpr,
             ROWS: tl.constexpr, VOCAB: tl.constexpr, CAP: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.arange(0, CAP)
    score = tl.load(scores + row * CAP + rank)
    best = tl.load(scores + row * CAP)
    valid = (score > -float('inf')) & ((rank < 16) | (score >= best - MARGIN))
    token = tl.load(ids + row * CAP + rank)
    values = tl.load(exact + row * ROWS * CAP + row * CAP + rank)
    tl.store(result + row * VOCAB + token, values, mask=valid)


class Q2Head:
    def __init__(self, codes, scales):
        self.codes, self.scales = codes, scales
        lib = ctypes.CDLL(str(Path(__file__).with_name('screen.so')))
        self.launch = lib.launch_screen
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

    def screen(self, hidden):
        source = hidden.to(torch.float16).contiguous()
        result = torch.empty((hidden.shape[0], 262144), dtype=torch.float32, device=hidden.device)
        status = self.launch(source.data_ptr(), self.codes.data_ptr(), self.scales.data_ptr(),
                             result.data_ptr(), source.shape[0], torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'Q2 screen kernel launch failed: {status}')
        return result

    def __call__(self, hidden, weight, scale, margin=10.0, cap=512, approximate=None):
        if approximate is None:
            approximate = self.screen(hidden)
        scores, ids = approximate.topk(cap, dim=-1)
        activation, activation_scale = ops.scaled_fp8_quant(hidden, use_per_token_if_dynamic=True)
        flat_ids = ids.view(-1)
        gathered = weight.view(torch.uint8).index_select(0, flat_ids).view(weight.dtype)
        gathered_scale = scale.reshape(-1).index_select(0, flat_ids)
        exact = ops.cutlass_scaled_mm(activation, gathered.t(), activation_scale,
                                     gathered_scale, hidden.dtype)
        result = torch.full(approximate.shape, -torch.inf, dtype=hidden.dtype, device=hidden.device)
        _scatter[(hidden.shape[0],)](exact, ids, scores, result, margin, hidden.shape[0],
                                    approximate.shape[1], cap, num_warps=4)
        return result


def quantize(weight, channel_scale):
    device = weight.device
    lane = torch.arange(32, device=device).repeat(2)[:, None]
    slot = torch.arange(8, device=device)[None, :]
    row = lane // 4 + (slot // 2 % 2) * 8
    col = (torch.arange(64, device=device)[:, None] // 32) * 32 + (slot // 4) * 8
    col = col + (lane % 4) * 2 + slot % 2
    shifts = slot.to(torch.int32) * 2
    packed = []
    params = []
    for start in range(0, weight.shape[0], 4096):
        values = weight[start:start + 4096].float() * channel_scale[start:start + 4096].float()
        values = values.reshape(-1, 16, 48, 64).transpose(1, 2).contiguous()
        low = values.amin(-1, keepdim=True)
        high = values.amax(-1, keepdim=True)
        center = values.mean(-1, keepdim=True)
        best_error = torch.full_like(low, torch.inf)
        for lower in (0.70, 0.85, 1.00):
            for upper in (0.70, 0.85, 1.00):
                offset = (center + (low - center) * lower).half().float()
                step = ((center + (high - center) * upper - offset) / 3).half().float()
                codes = ((values - offset) / step.clamp_min(1e-12)).round().clamp_(0, 3)
                reconstructed = (codes * step + offset).half().float()
                error = (reconstructed - values).square().sum(-1, keepdim=True)
                better = error < best_error
                if lower == upper == 0.70:
                    best_codes, best_step, best_offset = codes, step, offset
                else:
                    best_codes = torch.where(better, codes, best_codes)
                    best_step = torch.where(better, step, best_step)
                    best_offset = torch.where(better, offset, best_offset)
                best_error = torch.minimum(best_error, error)
        first = best_codes[..., row, col].to(torch.int32)
        second = best_codes[..., row, col + 16].to(torch.int32)
        packed.append((((first << shifts).sum(-1) | (second << (shifts + 16)).sum(-1)).int()).cpu())
        params.append(torch.cat((best_step, best_offset), dim=-1).half().cpu())
    return torch.cat(packed), torch.cat(params)
