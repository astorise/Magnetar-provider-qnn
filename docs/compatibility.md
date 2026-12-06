# Compatibility

## Verified SDK & Runtime Version

| Component | Version |
|---|---|
| Qualcomm AI Runtime (QAIRT) SDK | `2.53.0.261127` (`QNN_SDK_BUILD_ID = v2.53.0.261127142438`) |
| QNN Core Interface API | `2.42.0` (crate requires major `== 2`) |
| HTP Backend API | `5.53.0` (`HTP_QTI_AISW`, backend ID `6`) |
| GPU Backend API | `3.17.0` (`GPU_QTI_AISW`, backend ID `4`) |
| CPU Backend API | `1.1.0` (`CPU_QTI_AISW`, backend ID `3`) |

## Verified Reference Device

| Property | Value |
|---|---|
| Manufacturer / Model | Nubia Z60 Ultra (`NX721J`) |
| SoC | Qualcomm `SM8650` (Snapdragon 8 Gen 3 / `pineapple`, SoC model `57`) |
| Hexagon DSP | HTP `v75` (`8 MB` VTCM, `1` core, `signed_pd_support = false`) |
| OS / ABI | Android `14` (API `34`, `arm64-v8a`) |
| Linux Kernel | `6.1.145-android14-11-g11c274d0441f-ab14259673` |

## Runtime Environment Requirements

- **Trusted directory permissions**: `MAGNETAR_QNN_LIB_DIR` must be an existing absolute directory with mode `0755` (not group- or world-writable).
- **Dynamic linker path**: `LD_LIBRARY_PATH` must include `MAGNETAR_QNN_LIB_DIR` so backend `.so` dependencies (`libQnnHtpPrepare.so`, `libQnnHtpV75Stub.so`, etc.) resolve.
- **Hexagon FastRPC (`HTP` backend)**: `ADSP_LIBRARY_PATH` must include both `MAGNETAR_QNN_LIB_DIR` and the system DSP directories using semicolon (`;`) separators so the CDSP skel (`libQnnHtpV75Skel.so`) can be loaded over FastRPC:
  `ADSP_LIBRARY_PATH="/data/local/tmp/qnn-libs;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"`
- **`ShapeRule::Matmul` note**: Magnetar's current `magnetar-core` `ShapeRule::Matmul` validates inner dimensions as `a[last] == b[rank - 2]` regardless of `transpose_b`. Transposed non-square weights execute directly via `QnnBackendSession` / `QnnGraphSpec`, while `ProviderExecutionApi::submit_kernel` validation requires inner dims compatible with `ShapeRule::Matmul`.
