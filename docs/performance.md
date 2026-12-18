# Performance

Single-device observations recorded on a live **Nubia Z60 Ultra (`NX721J`, `SM8650` / Snapdragon 8 Gen 3, Hexagon HTP `v75` with `8 MB` VTCM, Android 14 API 34, QAIRT `2.53.0.261127`)** running the release QNN conformance suite (`--release --test-threads=1`). These are single-device measurements on small conformance shapes (including host-staged I/O through `QnnExecutor`), not cross-device benchmarks.

## Cold Graph Prepare vs. Warm In-Memory Cache (`add` `[4, 16]`)

| Backend | Cold (build + finalize + exec) | Warm (in-memory graph cache hit) |
|---|---|---|
| `qnn:htp:0` | `170.763 ms` | `0.884 ms` |
| `qnn:gpu:0` | `155.030 ms` | `0.929 ms` |
| `qnn:cpu:0` | `43.874 ms` | `0.042 ms` |

## Chained SwiGLU Transformer MLP Block (`[4, 64] -> [4, 128] -> [4, 64]`)

6 consecutive `ProviderExecutionApi` dispatches (`rmsnorm -> matmul(gate) -> matmul(up) -> silu-mul -> matmul(down) -> residual-add`):

| Backend | Cold Total | Warm Total (cached graphs) | Max Abs Err vs `ReferenceCpu` |
|---|---|---|---|
| `qnn:htp:0` | `306.292 ms` | `5.638 ms` | `8.907318e-3` |
| `qnn:gpu:0` | `436.839 ms` | `4.644 ms` | `5.960464e-7` |
| `qnn:cpu:0` | `21.666 ms` | `6.288 ms` | `2.592802e-6` |

## HTP Context Binary Serialization (`MatMul [4, 64] x [128, 64]^T`)

Measured in `htp_context_binary_cache_round_trip` on `qnn:htp:0`:

| Metric | Observed Value |
|---|---|
| Exported binary size | `49,152` bytes |
| Offline compile + export (`compile_context_binary`) | `168.975 ms` |
| Context reload + execute (`execute_context_binary`) | `17.951 ms` |
| Online cold compile + execute (`QnnBackendSession::execute`) | `49.213 ms` |
| Online warm cached execute (`QnnBackendSession::execute`) | `0.458 ms` |
| Max Abs Err (reloaded & online warm vs `ReferenceCpu`) | `2.188206e-3` |
