//! Kernel advertisements for executable QNN backends.
//!
//! Each discovered, initialized QNN engine (`Htp`, `Gpu`, `Cpu`) exposes its
//! own `Device` (`qnn:htp:0`, `qnn:gpu:0`, `qnn:cpu:0`). To guarantee
//! `KernelId::stable_key()` never collides across engines under the single
//! `"qnn"` Provider while still implementing Magnetar's portable `OperatorId`s,
//! each kernel name is prefixed by its engine (`htp-add`, `gpu-add`, `cpu-add`).

use magnetar_core::{
    ComputeDType, DeviceBinding, ProviderBinding,
    capability::CapabilityVersion,
    device::DeviceId,
    operator::{
        EMBEDDING_SCALE_FEATURE, OperatorFamily, OperatorId, RMSNORM_WEIGHT_OFFSET_FEATURE,
        RMSNORM_WITHOUT_WEIGHT_FEATURE, TensorLayoutKind, TensorRole,
    },
};
use magnetar_kernel::kernel::{
    KernelAdvertisement, KernelCancellationSupport, KernelId, KernelImplementationFamily,
    KernelMemoryClass, KernelOperatorVersionRange,
};

use crate::{device::qnn_device_id, engine::QnnEngine};

pub const QNN_KERNEL_FAMILY: KernelImplementationFamily = KernelImplementationFamily::Qnn;
pub const QNN_CONFORMANCE_PROFILE: &str = "qnn-conformance-v1";

fn qnn_kernel_id(operator: OperatorId, kernel_name: String, provider_name: &str) -> KernelId {
    KernelId::new(
        ProviderBinding::new(provider_name),
        kernel_name,
        CapabilityVersion::new(1, 0, 0),
        operator,
        KernelOperatorVersionRange::exact(1),
        QNN_KERNEL_FAMILY,
    )
    .with_conformance_profile(QNN_CONFORMANCE_PROFILE)
}

fn build_advertisement(
    engine: QnnEngine,
    op_name: &str,
    family: OperatorFamily,
    device_id: &DeviceId,
    provider_name: &str,
    features: &[&str],
) -> KernelAdvertisement {
    let operator = OperatorId::magnetar(op_name, 1, family);
    let kernel_name = format!("{}-{op_name}", engine.as_str());
    let mut id = qnn_kernel_id(operator, kernel_name, provider_name);
    id.features
        .extend(features.iter().map(|f| (*f).to_string()));

    let mut adv = KernelAdvertisement::new(id)
        .with_dtypes(TensorRole::Input, [ComputeDType::Float32])
        .with_dtypes(TensorRole::Output, [ComputeDType::Float32])
        .with_layouts([TensorLayoutKind::Contiguous])
        .with_memory_classes([KernelMemoryClass::ProviderOwned, KernelMemoryClass::Device])
        .with_devices([DeviceBinding::new(device_id.clone())]);
    adv.cancellation = KernelCancellationSupport::TimeoutOnly;
    if engine == QnnEngine::Htp {
        adv.precision.approximate_math = true;
        adv.precision.accumulation_dtype = Some(ComputeDType::Float16);
        adv.precision.tolerance_profile = Some("qnn-htp-fp16-v1".into());
    } else {
        adv.precision.approximate_math = false;
        adv.precision.accumulation_dtype = Some(ComputeDType::Float32);
    }
    if matches!(op_name, "matmul" | "softmax") {
        adv.shape.rank = Some(2);
    }
    adv
}

/// Advertised QNN kernels for one initialized, executable `engine`.
pub fn qnn_kernel_advertisements(
    engine: QnnEngine,
    provider_name: &str,
) -> Vec<KernelAdvertisement> {
    let device_id = qnn_device_id(engine, 0);
    let adv = |op_name: &str, family: OperatorFamily, features: &[&str]| {
        build_advertisement(engine, op_name, family, &device_id, provider_name, features)
    };
    vec![
        adv("add", OperatorFamily::Tensor, &[]),
        adv("mul", OperatorFamily::Tensor, &[]),
        adv("residual-add", OperatorFamily::Tensor, &[]),
        adv("matmul", OperatorFamily::LinearAlgebra, &[]),
        adv("matmul-bias", OperatorFamily::LinearAlgebra, &[]),
        adv("matmul-residual", OperatorFamily::LinearAlgebra, &[]),
        adv(
            "rmsnorm",
            OperatorFamily::Normalization,
            &[
                RMSNORM_WITHOUT_WEIGHT_FEATURE,
                RMSNORM_WEIGHT_OFFSET_FEATURE,
            ],
        ),
        adv("softmax", OperatorFamily::Activation, &[]),
        adv("silu", OperatorFamily::Activation, &[]),
        adv("silu-mul", OperatorFamily::Activation, &[]),
        adv("gelu", OperatorFamily::Activation, &[]),
        adv("concat", OperatorFamily::Tensor, &[]),
        adv(
            "embedding",
            OperatorFamily::Tensor,
            &[EMBEDDING_SCALE_FEATURE],
        ),
    ]
}
