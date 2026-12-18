//! Qualcomm (QAIRT/QNN) execution Provider for the Magnetar local AI
//! Runtime: Hexagon HTP/NPU, Adreno GPU and Qualcomm CPU backends, each
//! exposed as its own Magnetar `Device` (`qnn:htp:0`, `qnn:gpu:0`, `qnn:cpu:0`).

mod advertisements;
mod config;
mod device;
mod engine;
mod executor;
mod ffi;
mod provider;
mod runtime;
mod sdk;

#[cfg(any(test, feature = "mock"))]
pub mod mock;

pub use advertisements::{QNN_CONFORMANCE_PROFILE, QNN_KERNEL_FAMILY, qnn_kernel_advertisements};
pub use config::{LIBRARY_DIR_ENV, LoadPolicy, PolicyViolation};
pub use device::{qnn_device_descriptor, qnn_device_id, qnn_executable_device_descriptor};
pub use engine::QnnEngine;
pub use executor::QnnExecutor;
pub use provider::{
    BackendDiagnostic, BackendStatus, QNN_PROVIDER_NAME, QnnProvider, qnn_provider_metadata,
};
pub use runtime::{
    BackendCapabilities, ExportedContextBinary, HtpPlatformInfo, QnnBackendSession, QnnGraphSpec,
    QnnInputData, QnnOpKind, QnnRuntimeError,
};
pub use sdk::{
    BackendProbe, DynamicQnnSdk, ProbeFailure, QnnSdk, QnnVersion, SUPPORTED_CORE_API_MAJOR,
};
