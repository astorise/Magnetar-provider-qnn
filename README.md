# magnetar-provider-qnn

Qualcomm AI Runtime (QAIRT / QNN) execution `Provider` for Magnetar.

One Magnetar `Provider` (`"qnn"`) exposing each live Qualcomm backend as its own Magnetar `Device`:

| Device | Engine | Hardware / Library | Precision |
|---|---|---|---|
| `qnn:htp:0` | `QnnEngine::Htp` | Hexagon Tensor Processor (`libQnnHtp.so`) | `QNN_PRECISION_FLOAT16` graph execution over `f32` I/O slots |
| `qnn:gpu:0` | `QnnEngine::Gpu` | Adreno GPU (`libQnnGpu.so`) | FP32 |
| `qnn:cpu:0` | `QnnEngine::Cpu` | Qualcomm CPU (`libQnnCpu.so`) | FP32 |

## Implementation Status (Phases 1–3 Complete)

- **Discovery & C ABI (`ffi.rs`, `sdk.rs`)**: `DynamicQnnSdk` validates `MAGNETAR_QNN_LIB_DIR` (`LoadPolicy`), opens each backend library with `RTLD_NOW | RTLD_LOCAL` (`NeverUnload`), queries `QnnInterface_getProviders`, and checks `major == 2`. All QNN 2.x struct sizes and field offsets are verified against QAIRT `2.53.0.261127` headers (`QNN_SDK_BUILD_ID = v2.53.0.261127142438`, core API `2.42.0`).
- **Session Lifecycle & Execution (`runtime.rs`, `executor.rs`)**:
  - `QnnBackendSession` initializes `QnnBackend`, queries `QnnProperty_hasCapability` and `QnnDevice_getPlatformInfo` (HTP SoC model, Hexagon arch, VTCM MB, cores, signed PD), creates a device handle and persistent `QnnContext`.
  - `GraphBuilder` lowers Magnetar operators to `qti.aisw` QNN graphs, compiles and finalizes them once per `(QnnOpKind, input_shapes, output_shape)` key in an in-memory graph cache, and executes via `QnnGraph_execute`.
  - Context binary caching (`compile_context_binary` / `execute_context_binary`) exports serialized backend graphs (verified on Hexagon HTP `v75`).
  - `QnnExecutor` implements Magnetar's `ProviderExecutionApi` with `MemoryManager` admission/residency tracking, `KernelObservation` events, and strict Device routing (never falling back across QNN engines or to host Rust code).
- **Kernel Advertisements (`advertisements.rs`)**: Advertises 13 operators per executable engine (39 kernels total across HTP, GPU, CPU): `add`, `mul`, `residual-add`, `matmul`, `matmul-bias`, `matmul-residual`, `rmsnorm` (optional weight + `weight_offset`), `softmax`, `silu`, `silu-mul`, `gelu` (tanh approximation matching `magnetar-provider-cpu`), `concat` (`axis=rows`), and `embedding` (optional `scale`).

## Verified Hardware Target & Test Split

- **Standalone provider crate (`Magnetar-provider-qnn`)**: builds cleanly without `magnetar-provider-cpu` or `magnetar-runtime`. `tests/hardware.rs` contains opt-in hardware discovery and strict-routing smoke tests.
- **Full Magnetar integration tests (`Magnetar/integration-tests/qnn-hardware`)**: exercises `Runtime` registration alongside `ReferenceCpuProvider`, all 13 operators × 3 engines against `magnetar-provider-cpu`, heterogeneous CPU → HTP → GPU execution, SwiGLU Transformer MLP chaining, and HTP context binary caching. Orchestrated on `[self-hosted, android-qualcomm]` by `astorise/Magnetar` (`.github/workflows/android-qualcomm-smoke.yml`).

End-to-end tests (`12` unit tests, `2` provider smoke tests, plus full `qnn-hardware` conformance across all 13 operators × 3 engines) passed on a live **Nubia Z60 Ultra (`NX721J`)**:
- **SoC / NPU**: Qualcomm `SM8650` (Snapdragon 8 Gen 3, SoC model `57`), Hexagon HTP `v75`, `8 MB` VTCM, `1` core (`signed_pd_support = false`)
- **OS / Kernel**: Android `14` (API `34`, `arm64-v8a`), Linux `6.1.145-android14-11-g11c274d0441f-ab14259673`
- **QAIRT**: `2.53.0.261127` (core API `2.42.0`, HTP `5.53.0`, GPU `3.17.0`, CPU `1.1.0`)

See:
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/sdk-setup.md`](docs/sdk-setup.md)
- [`docs/compatibility.md`](docs/compatibility.md)
- [`docs/support-matrix.md`](docs/support-matrix.md)
- [`docs/performance.md`](docs/performance.md)
- [`docs/qdc.md`](docs/qdc.md)
- [`docs/security.md`](docs/security.md)

## Host & Device Testing

Host builds never require the Qualcomm SDK:

```bash
cargo fmt --manifest-path providers/qnn/Cargo.toml -- --check
cargo clippy --locked --manifest-path providers/qnn/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path providers/qnn/Cargo.toml
```

On a Qualcomm Android device (via ADB or `scripts/run-on-device.sh`):

```bash
export LD_LIBRARY_PATH=/data/local/tmp/qnn-libs
export ADSP_LIBRARY_PATH="/data/local/tmp/qnn-libs;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
export MAGNETAR_QNN_HARDWARE=1
export MAGNETAR_QNN_LIB_DIR=/data/local/tmp/qnn-libs
./unit-tests --nocapture
./hardware-tests --ignored --nocapture --test-threads=1
```

Without `MAGNETAR_QNN_HARDWARE=1`, the hardware tests report themselves `SKIPPED` cleanly.
