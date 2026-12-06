# Qualcomm AI Runtime (QAIRT) SDK Setup

The Qualcomm AI Runtime SDK is proprietary and is never stored in this repository or built into Git artifacts.

## 1. Required Runtime Libraries on Device (`arm64-v8a`)

For QAIRT `2.53.0.261127` on Snapdragon 8 Gen 3 (`SM8650`, Hexagon HTP `v75`), push these 7 libraries from `<QAIRT_SDK>/lib/aarch64-android` and `<QAIRT_SDK>/lib/hexagon-v75/unsigned` to `/data/local/tmp/qnn-libs` (verified with `llvm-readobj --needed-libs`: none depend on `libc++_shared.so`):

1. `libQnnHtp.so`
2. `libQnnHtpPrepare.so`
3. `libQnnHtpV75Stub.so`
4. `libQnnGpu.so`
5. `libQnnCpu.so`
6. `libQnnSystem.so`
7. `libQnnHtpV75Skel.so` (Hexagon `v75` unsigned CDSP skel)

Enforce `LoadPolicy` permissions on the device directory:

```sh
adb shell "chmod 755 /data/local/tmp/qnn-libs && chmod 644 /data/local/tmp/qnn-libs/*.so"
```

`LoadPolicy` rejects group- or world-writable directories (`0775` / `0777`).

## 2. Environment Variables

Set these when executing on device:

```sh
export MAGNETAR_QNN_HARDWARE=1
export MAGNETAR_QNN_LIB_DIR=/data/local/tmp/qnn-libs
export LD_LIBRARY_PATH=/data/local/tmp/qnn-libs
export ADSP_LIBRARY_PATH="/data/local/tmp/qnn-libs;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
```

- `LD_LIBRARY_PATH` allows `dlopen` (`RTLD_NOW | RTLD_LOCAL`) to resolve `libQnnHtpPrepare.so` and `libQnnHtpV75Stub.so`.
- `ADSP_LIBRARY_PATH` uses semicolon (`;`) separators and is required by Hexagon FastRPC so the CDSP loads `libQnnHtpV75Skel.so`.

## 3. Host Compilation & Verification

Host builds (`cargo build`, `cargo test`, `cargo clippy`, `cargo deny`) require **no Qualcomm SDK**:

```powershell
rustup target add aarch64-linux-android
cargo test --locked --manifest-path providers/qnn/Cargo.toml
```
