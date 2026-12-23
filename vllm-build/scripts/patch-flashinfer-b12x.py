"""Adds Mistral's clamped squared ReLU (relu(16*tanh(x/16))^2) to FlashInfer's SM12x b12x static MoE kernel,
used for decode steps of up to 8 tokens (NEMO_B12X_DECODE=1)."""
from importlib.metadata import distribution
from pathlib import Path


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source in {path}: {old!r}")
    source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


flashinfer = distribution("flashinfer-python")
if flashinfer.version != "0.7.6.post1":
    raise RuntimeError(f"Untested FlashInfer: {flashinfer.version}")
static = flashinfer.locate_file(
    "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_static_kernel.py"
)
square = "tRS_rD_slice[elem_idx] = relu_g * relu_g"
line, = (line for line in static.read_text().splitlines() if line.strip() == square)
indent = line[:-len(square)]
replace(static, line, "\n".join(indent + step for step in (
    "relu_g = cutlass.Float32(cutlass.BFloat16(relu_g))",
    "relu_g = cutlass.Float32(cutlass.BFloat16(",
    "    cutlass.Float32(16.0) * cute.math.tanh(",
    "        cutlass.Float32(0.0625) * relu_g, approx=False)))",
    square,
)))
print('patched b12x static MoE kernel: clamped squared ReLU (L=16)')
