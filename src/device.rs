//! Runtime-owned Device metadata for discovered QNN backends.
//!
//! Only portable, stable metadata is exposed -- never a QNN handle, context
//! or library path. Discovery-only backends leave `dtype_support`,
//! `layout_support`, `memory_class_support` and `execution_capabilities` empty;
//! executable backends populate only what runtime queries and execution have
//! actually verified.

use magnetar_core::{
    ComputeDType, ProviderPressureLevel,
    capability::CapabilityId,
    device::{DeviceDescriptor, DeviceId, DeviceMetadata},
    operator::TensorLayoutKind,
};
use magnetar_kernel::kernel::KernelMemoryClass;

use crate::{engine::QnnEngine, runtime::BackendCapabilities, sdk::BackendProbe};

/// Stable Device identifier, e.g. `qnn:htp:0`. One Device per engine.
pub fn qnn_device_id(engine: QnnEngine, ordinal: u32) -> DeviceId {
    DeviceId::new(format!("qnn:{}:{ordinal}", engine.as_str()))
}

/// Builds the Device a discovery-only backend is advertised as (no unproven
/// compute capabilities).
pub fn qnn_device_descriptor(probe: &BackendProbe, provider_name: &str) -> DeviceDescriptor {
    let engine = probe.engine;
    let mut metadata = DeviceMetadata::new(
        qnn_device_id(engine, 0),
        format!("{} (QNN {})", engine.display_name(), probe.provider_name),
        engine.device_type(),
        provider_name,
    );
    metadata.vendor = "Qualcomm".into();
    metadata.architecture = format!(
        "qnn-{}/core-api-{}/backend-api-{}",
        engine.as_str(),
        probe.core_api,
        probe.backend_api
    );
    metadata.pressure = ProviderPressureLevel::Unknown;
    DeviceDescriptor::new(metadata)
}

/// Builds the Device descriptor for a backend whose QNN runtime session
/// initialized successfully and can compile and execute graphs.
pub fn qnn_executable_device_descriptor(
    probe: &BackendProbe,
    caps: &BackendCapabilities,
    provider_name: &str,
) -> DeviceDescriptor {
    let engine = probe.engine;
    let mut metadata = DeviceMetadata::new(
        qnn_device_id(engine, 0),
        format!("{} (QNN {})", engine.display_name(), probe.provider_name),
        engine.device_type(),
        provider_name,
    );
    metadata.vendor = "Qualcomm".into();
    metadata.architecture = match caps.htp_info {
        Some(htp) => format!(
            "qnn-{}/arch-v{}/soc-{}/vtcm-{}mb/core-api-{}/backend-api-{}",
            engine.as_str(),
            htp.arch,
            htp.soc_model,
            htp.vtcm_mb,
            probe.core_api,
            probe.backend_api
        ),
        None => format!(
            "qnn-{}/core-api-{}/backend-api-{}",
            engine.as_str(),
            probe.core_api,
            probe.backend_api
        ),
    };
    if let Some(htp) = caps.htp_info {
        metadata.compute_units = htp.num_cores;
    }
    metadata.dtype_support = [ComputeDType::Float32].into_iter().collect();
    metadata.layout_support = [TensorLayoutKind::Contiguous].into_iter().collect();
    metadata.memory_class_support = [KernelMemoryClass::ProviderOwned, KernelMemoryClass::Device]
        .into_iter()
        .collect();
    if caps.supports_composition {
        metadata
            .execution_capabilities
            .insert(CapabilityId::new("qnn-graph-compose"));
    }
    metadata
        .execution_capabilities
        .insert(CapabilityId::new("qnn-graph-execute"));
    if caps.supports_caching {
        metadata
            .execution_capabilities
            .insert(CapabilityId::new("qnn-context-cache"));
    }
    metadata.pressure = ProviderPressureLevel::Low;
    DeviceDescriptor::new(metadata)
}
