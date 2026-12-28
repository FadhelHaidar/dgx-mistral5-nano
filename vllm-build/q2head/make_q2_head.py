"""Builds the 2-bit (group-64) screening copy of the output head from the checkpoint.

Usage (inside the serving image): python make_q2_head.py /model /out/q2-head-g64-v1.pt
Takes about a minute on a DGX Spark; the file is ~250 MB.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.model_executor.layers.quantization.online.fp8 import _fp8_channel_scale, _fp8_quant_per_channel

from q2_head import quantize

model, target = Path(sys.argv[1]), Path(sys.argv[2])
torch.set_grad_enabled(False)
key = 'output.weight'
index = json.loads((model / 'consolidated.safetensors.index.json').read_text())['weight_map']
with safe_open(model / index[key], framework='pt', device='cpu') as shard:
    original = shard.get_tensor(key).cuda()
# Same per-channel FP8 the serving head uses, so the screen tracks the exact rescore.
scale = _fp8_channel_scale(original.abs().amax(dim=-1, keepdim=True))
weight = _fp8_quant_per_channel(original, scale)
del original
codes, scales = quantize(weight, scale)
target.parent.mkdir(parents=True, exist_ok=True)
tmp = target.with_suffix('.tmp')
torch.save((codes.cpu(), scales.cpu()), tmp)
tmp.replace(target)
print(f'wrote {target}')
