# Architecture

## Crate Structure

- **`src/ffi.rs`**: The only QNN C ABI FFI module (plus `libloading` in `sdk.rs`). Defines verified `#[repr(C)]` QNN 2.x layouts (`RawInterface`, `RawInterfaceV2`, `RawTensor` 144 B, `RawParam` 160 B, `RawOpConfig` 80 B, `RawHtpGraphCustomConfig` 56 B, `RawDevicePlatformInfo` 24 B) guarded by compile/unit size and alignment assertions.
- **`src/config.rs`**: Strict `LoadPolicy` reading `MAGNETAR_QNN_LIB_DIR`, rejecting relative paths, missing directories, and group/world-writable directories (`mode & 0o022 != 0` on Unix).
- **`src/sdk.rs`**: `QnnSdk` trait (`probe`, `probe_executable`), `DynamicQnnSdk` (`RTLD_NOW | RTLD_LOCAL` + `NeverUnload`, `QnnInterface_getProviders`), and `MockSdk` for unit tests.
- **`src/runtime.rs`**: Safe Rust QNN execution layer with zero `unsafe`:
  - `QnnBackendSession`: creates `QnnBackend`, probes `QnnProperty_hasCapability` (`composition`, `caching`, `online_prepare`, `device`) and HTP platform info, creates device/context handles.
  - `GraphBuilder` + `build_and_finalize_graph`: creates registered graph tensors (`QnnTensor_createGraphTensor`, including `STATIC` parameter tensors such as `ReduceMean` axes), adds `qti.aisw` nodes, configures HTP FP16 precision (`QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION`), and finalizes graphs.
  - In-memory graph cache keyed by `(QnnOpKind, input_shapes, output_shape)` so repeated dispatches reuse finalized `Qnn_GraphHandle_t`s.
  - Context binary cache: `compile_and_export_context_binary` and `execute_from_context_binary` (`QnnContext_getBinarySize`, `QnnContext_getBinary`, `QnnContext_createFromBinary`, `QnnGraph_retrieve`).
- **`src/device.rs`**: Maps each engine to a distinct Magnetar `Device` (`qnn:htp:0`, `qnn:gpu:0`, `qnn:cpu:0`). Discovery-only probes expose empty compute capabilities; executable sessions expose verified precision, layouts, memory classes (`Device`, `ProviderOwned`), and execution capabilities (`qnn-graph-compose`, `qnn-graph-execute`, and `qnn-context-cache` when supported).
- **`src/advertisements.rs`**: Builds per-engine `KernelAdvertisement`s with unique `KernelId::stable_key()` values (`{htp|gpu|cpu}-{op}`) and honest precision metadata (HTP marked `approximate_math = true`, FP16 accumulation; GPU/CPU marked FP32).
- **`src/executor.rs`**: `QnnExecutor` implements `ProviderExecutionApi`, manages host-staged resource buffers alongside `MemoryManager` admission/residency tracking, emits `KernelObservation` events, and enforces strict Device routing (never falling back across QNN engines or to host Rust execution).
- **`src/provider.rs`**: `QnnProvider` implements `Provider`, exposing `ProviderHealth::{Available, Degraded, Unavailable}`, redacted `HealthDiagnostic` entries (never leaking filesystem paths or pointers), advertised kernels, and `execution_api()`.

## Design Invariants

1. **No SDK in Git**: Host builds compile and pass unit tests without Qualcomm headers or `.so` libraries.
2. **Strict Device Isolation**: An invocation targeting `qnn:htp:0` never executes on GPU/CPU or host Rust; mismatched targets fail with `KernelError::KernelDeviceUnsupported`.
3. **Portable Operator Contract**: Where `qti.aisw` differs mathematically from Magnetar's portable operator contract (notably `gelu`, where QNN's built-in `Gelu` uses exact `erf` vs Magnetar's tanh approximation), `GraphBuilder` lowers the op with QNN primitives (`Tanh`, `ElementWiseMultiply`, `ElementWiseAdd`) so all backends agree with `magnetar-provider-cpu`.
