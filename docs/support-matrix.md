# Support Matrix

Verified against `magnetar-provider-cpu` (`ReferenceCpu`) through `Magnetar/integration-tests/qnn-hardware` on **Nubia Z60 Ultra (`SM8650`, Hexagon HTP `v75`, Android 14 API 34, QAIRT `2.53.0.261127`)**.

## Advertised Operator Coverage (`39` kernels across `3` Devices)

| Operator | Kernel Name Pattern | `qnn:htp:0` Max Abs Err | `qnn:gpu:0` Max Abs Err | `qnn:cpu:0` Max Abs Err | Notes |
|---|---|---|---|---|---|
| `add` | `{engine}-add` | `1.81e-3` | `0.00e0` | `0.00e0` | Verified same-shape & `[1, cols]` row-broadcast |
| `mul` | `{engine}-mul` | `9.23e-4` | `0.00e0` | `0.00e0` | Verified same-shape & `[1]` scalar-broadcast |
| `residual-add` | `{engine}-residual-add` | `1.41e-3` | `0.00e0` | `0.00e0` | Element-wise residual sum |
| `matmul` | `{engine}-matmul` | `1.98e-3` | `4.77e-7` | `4.77e-7` | Verified NN (`[4,16]x[16,12]`), NT square (`[4,16]x[16,16]^T`), and NT rectangular (`[4,16]x[12,16]^T` via `QnnBackendSession`) |
| `matmul-bias` | `{engine}-matmul-bias` | `9.73e-4` | `2.38e-7` | `2.38e-7` | Verified NN & NT |
| `matmul-residual` | `{engine}-matmul-residual` | `9.53e-4` | `0.00e0` | `4.77e-7` | Fused `MatMul` + `ElementWiseAdd` |
| `rmsnorm` | `{engine}-rmsnorm` | `2.86e-3` | `0.00e0` | `2.38e-7` | Verified with weight, `with_scale=false`, and `weight_offset=1.0` |
| `softmax` | `{engine}-softmax` | `6.06e-4` | `4.47e-8` | `8.94e-8` | Last-axis row softmax |
| `silu` | `{engine}-silu` | `1.91e-3` | `2.38e-7` | `0.00e0` | `Sigmoid` + `ElementWiseMultiply` |
| `silu-mul` | `{engine}-silu-mul` | `1.59e-3` | `1.19e-7` | `0.00e0` | SwiGLU `silu(gate) * up` |
| `gelu` | `{engine}-gelu` | `1.23e-3` | `2.38e-7` | `0.00e0` | Lowered using tanh approximation (`0.5 * x * (1 + Tanh(...))`) to match `magnetar-provider-cpu::gelu` |
| `concat` | `{engine}-concat` | `4.69e-4` | `0.00e0` | `0.00e0` | `axis=rows` (`axis=0`) |
| `embedding` | `{engine}-embedding` | `9.37e-4` | `0.00e0` | `0.00e0` | QNN `Gather` (`INT_32` indices), verified unscaled & `scale=4.0` |

## Chained & Caching Validation

- **SwiGLU Transformer MLP block** (`[4, 64] -> [4, 128] -> [4, 64]`, `rmsnorm -> 2x matmul -> silu-mul -> matmul -> residual-add`):
  - `qnn:htp:0`: max abs err `8.91e-3` (HTP FP16)
  - `qnn:gpu:0`: max abs err `5.96e-7` (FP32)
  - `qnn:cpu:0`: max abs err `2.59e-6` (FP32)
- **HTP Context Binary Cache** (`compile_context_binary` + `execute_context_binary` on `qnn:htp:0`):
  - Exported size: `49,152` bytes for `[4, 64] x [128, 64]^T` `MatMul`, max abs err `2.19e-3`.
- **Strict Routing & Cancellation**: Verified mismatched device targeting fails with `KernelError::KernelDeviceUnsupported` (zero fallback), unknown operators fail explicitly, and `ProviderExecutionApi::cancel` returns `ProviderCancellationOutcome::Unsupported`.
