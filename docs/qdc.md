# Qualcomm Device Cloud (QDC) & Self-Hosted ADB Runner

To test real Qualcomm NPU (`qnn:htp:0`), Adreno GPU (`qnn:gpu:0`), and QNN CPU (`qnn:cpu:0`) hardware without checking the QAIRT SDK into CI, this repository cross-compiles standalone Android test binaries and executes them on a device via [`scripts/run-on-device.sh`](../scripts/run-on-device.sh).

## 1. Build Bundle ([`.github/workflows/build-qdc.yml`](../.github/workflows/build-qdc.yml))

Checks out `astorise/Magnetar` and this crate (no `providers/cpu` sibling needed), cross-compiles `--release --target aarch64-linux-android --lib --test hardware`, and packages an artifact `qnn-tests-aarch64-linux-android` containing:

- `unit-tests` (`src/lib.rs` test binary, including ABI layout & `LoadPolicy` checks)
- `hardware-tests` (`tests/hardware.rs` integration binary)
- `run-on-device.sh`
- `MANIFEST.txt` + `SHA256SUMS`

## 2. Running on Device ([`scripts/run-on-device.sh`](../scripts/run-on-device.sh))

Supports three `TRANSPORT` modes:

- `TRANSPORT=adb` (default): uses an already connected ADB device (`SERIAL` optional arg) or automatically `adb connect`s and disconnects `ADB_TARGET` (e.g., over WireGuard or `kubectl port-forward`).
- `TRANSPORT=ssh`: copies and runs on a device reachable over SSH (`SSH_TARGET`, `SSH_PORT`, `SSH_KEY`).
- `TRANSPORT=local`: runs directly on a Qualcomm host/device without `adb` or `ssh`.

The runner automatically exports `LD_LIBRARY_PATH="$LIB_DIR"` and `ADSP_LIBRARY_PATH="$LIB_DIR;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"`, runs `unit-tests` and `hardware-tests --ignored --nocapture --test-threads=1`, detects any `SKIPPED` output, and writes `result.json` + logs under `results/<timestamp>/`.

## 3. Manual Opt-In Workflows

- [`run-on-qdc.yml`](../.github/workflows/run-on-qdc.yml): downloads a `build-qdc.yml` bundle and executes via `TRANSPORT=ssh` on a QDC host.
- [`hardware-qnn.yml`](../.github/workflows/hardware-qnn.yml): standalone Provider smoke tests on `[self-hosted, qualcomm-hardware]`.
- `astorise/Magnetar/.github/workflows/android-qualcomm-smoke.yml`: full Android Qualcomm integration suite (`integration-tests/qnn-hardware`) on the Talos `[self-hosted, android-qualcomm]` ARC runner.
