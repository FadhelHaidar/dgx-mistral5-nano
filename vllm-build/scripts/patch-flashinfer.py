from importlib.metadata import distribution


flashinfer = distribution("flashinfer-python")
assert flashinfer.version == "0.7.6.post1", flashinfer.version
root = flashinfer.locate_file("flashinfer")
backend = root / "data/csrc/fused_moe/cutlass_backend"


def replace(path, edits):
    source = path.read_text()
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"Expected one match in {path}: {before}")
        source = source.replace(before, after)
    path.write_text(source)


replace(root / "fused_moe/core.py", [
    ('        if major != 10:\n            raise NotImplementedError("ClampedRelu2 requires an SM10x GPU")',
     '        is_sm12x_nvfp4 = major == 12 and input.dtype == torch.uint8 and fc1_expert_weights.dtype == torch.int64\n'
     '        if major != 10 and not is_sm12x_nvfp4:\n'
     '            raise NotImplementedError("ClampedRelu2 requires SM10x or SM12x NVFP4")'),
    ('        if not (use_mxfp8_act_scaling or is_bf16):',
     '        if not (use_mxfp8_act_scaling or is_bf16 or is_sm12x_nvfp4):'),
])
replace(backend / "flashinfer_cutlass_fused_moe_binding.cu", [
    ('TVM_FFI_ICHECK(!is_clamped_relu2 || requires_activation_fusion_gemm1)',
     'TVM_FFI_ICHECK(!is_clamped_relu2 || requires_activation_fusion_gemm1 ||\n'
     '                   (common::getSMVersion() / 10 == 12 && isNvfp4Quant()))'),
])
replace(backend / "cutlass_fused_moe_kernels.cuh", [
    ('template <class ActFn>\n__device__ void setPerExpertActivationParams',
     '''struct ClampedRelu2Adaptor {
  constexpr static bool IS_GLU = false;
  float limit;

  template <class Arr>
  __device__ Arr operator()(Arr const& input) const {
    Arr output;
    CUTLASS_PRAGMA_UNROLL
    for (int idx = 0; idx < Arr::kElements; ++idx) {
      float clamped = float(cutlass::bfloat16_t(limit * tanhf(input[idx] / limit)));
      float positive = fmaxf(clamped, 0.0f);
      output[idx] = float(cutlass::bfloat16_t(positive * positive));
    }
    return output;
  }
};

template <class ActFn>
__device__ void setPerExpertActivationParams'''),
    ('  if constexpr (std::is_same_v<ActFn, SituAdaptor>) {',
     '  if constexpr (std::is_same_v<ActFn, ClampedRelu2Adaptor>) {\n'
     '    fn.limit = *params.clamped_relu2_limit;\n'
     '  } else if constexpr (std::is_same_v<ActFn, SituAdaptor>) {'),
    ('  using KernelPtr = ActivationKernelPtr<T, GemmOutputType, ScaleBiasType>;',
     '  using KernelPtr = ActivationKernelPtr<T, GemmOutputType, ScaleBiasType>;\n'
     '  if constexpr (BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4) {\n'
     '    if (activation_type == ActivationType::ClampedRelu2) {\n'
     '      return &doActivationKernel<T, GemmOutputType, ScaleBiasType, ClampedRelu2Adaptor,\n'
     '                                 BlockScalingType, DisableFP4QuantFastMath, NVFP4Config>;\n'
     '    }\n'
     '  }'),
    ('                           use_fused_activation_epilogue,\n'
     '                       "ClampedRelu2 requires a supported SM10x activation-fusion tactic");',
     '                           use_fused_activation_epilogue ||\n'
     '                           (config.sm_version >= 120 && config.sm_version < 130 && use_fp4),\n'
     '                       "ClampedRelu2 requires SM10x activation fusion or SM12x NVFP4");'),
    ('  if (use_activation_fusion) {\n    TLLM_CHECK(swiglu_limit != nullptr);\n'
     '    initializeProfilerClampedRelu2Limit',
     '  if (mActivationType == ActivationType::ClampedRelu2 &&\n'
     '      mGemmToProfile == GemmToProfile::GEMM_1) {\n'
     '    TLLM_CHECK(swiglu_limit != nullptr);\n'
     '    initializeProfilerClampedRelu2Limit'),
])
