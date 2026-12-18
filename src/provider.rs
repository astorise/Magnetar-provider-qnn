//! `QnnProvider`: one logical Provider, one Magnetar Device per QNN
//! backend (HTP, GPU, CPU) that is actually present.
//!
//! - No backend found -> [`ProviderHealth::Unavailable`], zero Devices.
//! - Backend(s) probed without an executable runtime surface (e.g. `MockSdk` or
//!   discovery-only test libraries) -> [`ProviderHealth::Degraded`], Devices
//!   registered with empty compute capabilities and zero Kernel advertisements.
//! - Backend(s) loaded and initialized with a live QNN session ->
//!   [`ProviderHealth::Available`], executable Devices, `KernelAdvertisement`s,
//!   and [`ProviderExecutionApi`].
//!
//! `new()` never fails for a missing SDK, driver, or hardware.

use std::{collections::BTreeMap, sync::Arc};

use magnetar_core::{
    ProviderBinding, ProviderHealth,
    device::{Device, DeviceDescriptor},
    provider_status::{HealthDiagnostic, HealthScope, HealthState, ProviderHealthReport},
};
use magnetar_kernel::kernel::KernelAdvertisement;
use magnetar_provider_api::{
    Provider, ProviderError, ProviderExecutionApi, ProviderMetadata, ProviderRegistry,
};

use crate::{
    advertisements::qnn_kernel_advertisements,
    config::LoadPolicy,
    device::{qnn_device_descriptor, qnn_executable_device_descriptor},
    engine::QnnEngine,
    executor::QnnExecutor,
    runtime::{BackendCapabilities, QnnBackendSession},
    sdk::{BackendProbe, DynamicQnnSdk, ProbeFailure, QnnSdk},
};

pub const QNN_PROVIDER_NAME: &str = "qnn";
const QNN_PROVIDER_VERSION: &str = env!("CARGO_PKG_VERSION");
const QNN_PROVIDER_VENDOR: &str = "Qualcomm (QAIRT/QNN)";

pub fn qnn_provider_metadata() -> ProviderMetadata {
    ProviderMetadata::new(
        QNN_PROVIDER_NAME,
        QNN_PROVIDER_VERSION,
        QNN_PROVIDER_VENDOR,
        "Qualcomm QNN execution Provider (Hexagon HTP, Adreno GPU, Qualcomm CPU)",
    )
}

/// Outcome of probing and optionally initializing one engine.
#[derive(Clone, Debug)]
pub enum BackendStatus {
    Executable {
        probe: BackendProbe,
        capabilities: BackendCapabilities,
        device: Arc<DeviceDescriptor>,
    },
    Discovered {
        probe: BackendProbe,
        device: Arc<DeviceDescriptor>,
    },
    InitializationFailed {
        probe: BackendProbe,
        device: Arc<DeviceDescriptor>,
        reason: String,
    },
    Unavailable {
        engine: QnnEngine,
        failure: ProbeFailure,
    },
}

impl BackendStatus {
    pub fn engine(&self) -> QnnEngine {
        match self {
            Self::Executable { probe, .. }
            | Self::Discovered { probe, .. }
            | Self::InitializationFailed { probe, .. } => probe.engine,
            Self::Unavailable { engine, .. } => *engine,
        }
    }
}

/// Redacted, loggable view of one backend's status.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendDiagnostic {
    pub engine: QnnEngine,
    /// `"executable"`, `"discovered"`, `"session-init-failed"`, or a [`ProbeFailure::code`].
    pub code: &'static str,
    pub message: String,
}

pub struct QnnProvider {
    metadata: ProviderMetadata,
    backends: Vec<BackendStatus>,
    executor: Option<Arc<QnnExecutor>>,
}

impl QnnProvider {
    /// Probes backends from the directories in `MAGNETAR_QNN_LIB_DIR`.
    pub fn new() -> Self {
        Self::with_policy(LoadPolicy::from_env())
    }

    pub fn with_policy(policy: LoadPolicy) -> Self {
        Self::with_sdk(&DynamicQnnSdk::new(policy))
    }

    /// Probes every engine through `sdk` (a mock in tests).
    pub fn with_sdk(sdk: &dyn QnnSdk) -> Self {
        let mut sessions: BTreeMap<QnnEngine, Arc<QnnBackendSession>> = BTreeMap::new();
        let backends = QnnEngine::ALL
            .into_iter()
            .map(|engine| match sdk.probe_executable(engine) {
                Ok((probe, Some(iface))) => match QnnBackendSession::open(engine, iface) {
                    Ok(session) => {
                        let capabilities = session.capabilities();
                        let device = Arc::new(qnn_executable_device_descriptor(
                            &probe,
                            &capabilities,
                            QNN_PROVIDER_NAME,
                        ));
                        sessions.insert(engine, Arc::new(session));
                        BackendStatus::Executable {
                            probe,
                            capabilities,
                            device,
                        }
                    }
                    Err(err) => {
                        let device = Arc::new(qnn_device_descriptor(&probe, QNN_PROVIDER_NAME));
                        BackendStatus::InitializationFailed {
                            probe,
                            device,
                            reason: err.to_string(),
                        }
                    }
                },
                Ok((probe, None)) => {
                    let device = Arc::new(qnn_device_descriptor(&probe, QNN_PROVIDER_NAME));
                    BackendStatus::Discovered { probe, device }
                }
                Err(failure) => BackendStatus::Unavailable { engine, failure },
            })
            .collect();
        let executor =
            (!sessions.is_empty()).then(|| Arc::new(QnnExecutor::new(QNN_PROVIDER_NAME, sessions)));
        Self {
            metadata: qnn_provider_metadata(),
            backends,
            executor,
        }
    }

    /// Whether at least one backend was discovered (even if not executable).
    pub fn is_available(&self) -> bool {
        self.backends.iter().any(|b| {
            matches!(
                b,
                BackendStatus::Executable { .. }
                    | BackendStatus::Discovered { .. }
                    | BackendStatus::InitializationFailed { .. }
            )
        })
    }

    /// Whether at least one backend initialized a live execution session.
    pub fn is_executable(&self) -> bool {
        self.executor.is_some()
    }

    pub fn executor(&self) -> Option<Arc<QnnExecutor>> {
        self.executor.clone()
    }

    pub fn backends(&self) -> &[BackendStatus] {
        &self.backends
    }

    pub fn diagnostics(&self) -> Vec<BackendDiagnostic> {
        self.backends
            .iter()
            .map(|status| match status {
                BackendStatus::Executable {
                    probe,
                    capabilities,
                    ..
                } => BackendDiagnostic {
                    engine: probe.engine,
                    code: "executable",
                    message: match capabilities.htp_info {
                        Some(htp) => format!(
                            "executable (core API {}, arch v{}, soc {}, vtcm {} MB, caching={})",
                            probe.core_api,
                            htp.arch,
                            htp.soc_model,
                            htp.vtcm_mb,
                            capabilities.supports_caching
                        ),
                        None => format!(
                            "executable (core API {}, caching={})",
                            probe.core_api, capabilities.supports_caching
                        ),
                    },
                },
                BackendStatus::Discovered { probe, .. } => BackendDiagnostic {
                    engine: probe.engine,
                    code: "discovered",
                    message: format!(
                        "backend discovered (core API {}); execution not initialized",
                        probe.core_api
                    ),
                },
                BackendStatus::InitializationFailed { probe, reason, .. } => BackendDiagnostic {
                    engine: probe.engine,
                    code: "session-init-failed",
                    message: format!(
                        "backend discovered (core API {}), session init failed: {reason}",
                        probe.core_api
                    ),
                },
                BackendStatus::Unavailable { engine, failure } => BackendDiagnostic {
                    engine: *engine,
                    code: failure.code(),
                    message: failure.to_string(),
                },
            })
            .collect()
    }
}

impl Default for QnnProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Provider for QnnProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        // Devices are registered by the Runtime through `devices()`;
        // registering them here too would double-register them.
        Ok(())
    }

    fn health(&self) -> ProviderHealth {
        if self.is_executable() {
            ProviderHealth::Available
        } else if self.is_available() {
            ProviderHealth::Degraded
        } else {
            ProviderHealth::Unavailable
        }
    }

    fn health_report(&self) -> ProviderHealthReport {
        let mut report =
            ProviderHealthReport::new(ProviderBinding::new(QNN_PROVIDER_NAME), self.health());
        report.diagnostics = self
            .diagnostics()
            .into_iter()
            .map(|d| {
                let state = match d.code {
                    "executable" => HealthState::Available,
                    "discovered" | "session-init-failed" => HealthState::Degraded,
                    _ => HealthState::Unavailable,
                };
                HealthDiagnostic::new(HealthScope::Device, state)
                    .with_code(format!("qnn.{}.{}", d.engine.as_str(), d.code))
                    .with_message(d.message)
            })
            .collect();
        report
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.backends
            .iter()
            .filter_map(|status| match status {
                BackendStatus::Executable { device, .. }
                | BackendStatus::Discovered { device, .. }
                | BackendStatus::InitializationFailed { device, .. } => {
                    Some(device.clone() as Arc<dyn Device>)
                }
                BackendStatus::Unavailable { .. } => None,
            })
            .collect()
    }

    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.backends
            .iter()
            .filter_map(|status| match status {
                BackendStatus::Executable { probe, .. } => {
                    Some(qnn_kernel_advertisements(probe.engine, QNN_PROVIDER_NAME))
                }
                _ => None,
            })
            .flatten()
            .collect()
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.executor
            .clone()
            .map(|exec| exec as Arc<dyn ProviderExecutionApi>)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{device::qnn_device_id, mock::MockSdk};
    use magnetar_core::{
        DeviceBinding, ScheduledOperationId,
        device::{DeviceId, DeviceType},
    };
    use magnetar_provider_api::{
        ExecutionPlanId, ProviderCancellationOutcome, ProviderExecutionHandle,
    };
    use std::collections::BTreeSet;

    #[test]
    fn absent_sdk_is_unavailable_with_no_devices() {
        let provider = QnnProvider::with_sdk(&MockSdk::absent());
        assert!(!provider.is_available());
        assert!(!provider.is_executable());
        assert_eq!(provider.health(), ProviderHealth::Unavailable);
        assert!(provider.devices().is_empty());
        assert!(provider.kernel_advertisements().is_empty());
        assert!(provider.execution_api().is_none());
        let diagnostics = provider.diagnostics();
        assert_eq!(diagnostics.len(), QnnEngine::ALL.len());
        assert!(diagnostics.iter().all(|d| d.code == "library-not-found"));
    }

    #[test]
    fn each_discovered_backend_is_its_own_device() {
        let sdk = MockSdk::absent()
            .with_backend(QnnEngine::Htp)
            .with_backend(QnnEngine::Gpu);
        let provider = QnnProvider::with_sdk(&sdk);
        assert_eq!(provider.health(), ProviderHealth::Degraded);
        let devices = provider.devices();
        let mut ids: Vec<_> = devices.iter().map(|d| d.id().to_string()).collect();
        ids.sort();
        assert_eq!(ids, ["qnn:gpu:0", "qnn:htp:0"]);
        let htp = devices
            .iter()
            .find(|d| d.id() == &DeviceId::new("qnn:htp:0"))
            .expect("htp device");
        assert_eq!(htp.device_type(), DeviceType::Npu);
        let gpu = devices
            .iter()
            .find(|d| d.id() == &DeviceId::new("qnn:gpu:0"))
            .expect("gpu device");
        assert_eq!(gpu.device_type(), DeviceType::Gpu);
        assert_ne!(htp.metadata().architecture, gpu.metadata().architecture);
    }

    #[test]
    fn discovery_only_devices_do_not_claim_unproven_capabilities() {
        let sdk = MockSdk::absent().with_backend(QnnEngine::Htp);
        let provider = QnnProvider::with_sdk(&sdk);
        let devices = provider.devices();
        let metadata = devices[0].metadata();
        assert!(metadata.dtype_support.is_empty());
        assert!(metadata.layout_support.is_empty());
        assert!(metadata.memory_class_support.is_empty());
        assert!(metadata.execution_capabilities.is_empty());
        assert_eq!(metadata.memory_capacity, 0);
        assert!(provider.kernel_advertisements().is_empty());
        assert!(provider.execution_api().is_none());
    }

    #[test]
    fn devices_register_in_the_runtime_registry_once() {
        let sdk = MockSdk::absent()
            .with_backend(QnnEngine::Htp)
            .with_backend(QnnEngine::Cpu);
        let provider = QnnProvider::with_sdk(&sdk);
        let mut registry = ProviderRegistry::default();
        registry
            .register_devices(QNN_PROVIDER_NAME, provider.devices())
            .expect("registration");
        assert_eq!(registry.devices().count(), 2);
        // Registering the same Devices again is a duplicate, not a no-op.
        assert!(
            registry
                .register_devices(QNN_PROVIDER_NAME, provider.devices())
                .is_err()
        );
    }

    #[test]
    fn failures_are_reported_per_backend_and_redacted() {
        let sdk = MockSdk::absent().with_backend(QnnEngine::Gpu).with_failure(
            QnnEngine::Htp,
            ProbeFailure::IncompatibleCoreApi {
                found: crate::sdk::QnnVersion {
                    major: 9,
                    minor: 1,
                    patch: 0,
                },
            },
        );
        let provider = QnnProvider::with_sdk(&sdk);
        let diagnostics = provider.diagnostics();
        let htp = diagnostics
            .iter()
            .find(|d| d.engine == QnnEngine::Htp)
            .expect("htp");
        assert_eq!(htp.code, "incompatible-core-api");
        assert!(diagnostics.iter().all(|d| !d.message.contains('/')));
        assert_eq!(provider.devices().len(), 1);

        let report = provider.health_report();
        assert_eq!(report.diagnostics.len(), QnnEngine::ALL.len());
        assert!(report.diagnostics.iter().any(|d| {
            d.code.as_deref() == Some("qnn.htp.incompatible-core-api")
                && d.state == HealthState::Unavailable
        }));
    }

    #[test]
    fn unconfigured_dynamic_sdk_is_unavailable() {
        let provider = QnnProvider::with_policy(LoadPolicy::default());
        assert_eq!(provider.health(), ProviderHealth::Unavailable);
        assert!(
            provider
                .diagnostics()
                .iter()
                .all(|d| d.code == "no-trusted-directory")
        );
    }

    #[test]
    fn metadata_is_well_formed() {
        let metadata = QnnProvider::with_sdk(&MockSdk::absent()).metadata();
        assert_eq!(metadata.name, QNN_PROVIDER_NAME);
        assert!(!metadata.description.is_empty());
        assert!(metadata.compute_operation_schema_support.is_empty());
    }

    #[test]
    fn kernel_stable_keys_are_unique_across_all_three_engines() {
        let mut keys = BTreeSet::new();
        let mut total = 0usize;
        for engine in QnnEngine::ALL {
            for adv in qnn_kernel_advertisements(engine, QNN_PROVIDER_NAME) {
                total += 1;
                assert!(
                    keys.insert(adv.id.stable_key()),
                    "duplicate KernelId::stable_key() across engines: {}",
                    adv.id.stable_key()
                );
            }
        }
        assert!(total >= 39);
        assert_eq!(keys.len(), total);
    }

    #[test]
    fn executor_cancel_reports_unsupported_and_missing_session_errors() {
        let executor = QnnExecutor::new(QNN_PROVIDER_NAME, BTreeMap::new());
        let handle = ProviderExecutionHandle::new(
            ScheduledOperationId::new(1),
            ExecutionPlanId::new("plan-1"),
            ProviderBinding::new(QNN_PROVIDER_NAME),
            Some(DeviceBinding::new(qnn_device_id(QnnEngine::Htp, 0))),
        );
        assert_eq!(
            executor.cancel(&handle).unwrap(),
            ProviderCancellationOutcome::Unsupported
        );
        assert!(executor.status(&handle).is_err());
        assert!(executor.complete(&handle).is_err());
    }
}
