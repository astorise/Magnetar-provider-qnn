//! Standalone QNN Provider hardware smoke tests.
//!
//! Opt-in only: set `MAGNETAR_QNN_HARDWARE=1` and `MAGNETAR_QNN_LIB_DIR` on a
//! Qualcomm target (or via `scripts/run-on-device.sh` over ADB) and run:
//! `cargo test --test hardware -- --ignored --nocapture --test-threads=1`
//!
//! Full end-to-end integration tests — including `magnetar-runtime`
//! registration, multi-provider execution alongside `ReferenceCpuProvider`,
//! all-operator conformance against `magnetar-provider-cpu`, SwiGLU Transformer
//! MLP chaining, and HTP context binary caching — live in the parent
//! `Magnetar` repository under `integration-tests/qnn-hardware`.

use std::collections::BTreeMap;

use magnetar_core::{
    ComputeDType, DTypeDescriptor, DeviceBinding, FallbackClass, LayoutDescriptor, ProviderBinding,
    ProviderHealth, ResourceAffinity, ScheduledOperationId, ShapeDescriptor, TensorDescriptor,
    TensorResourceDescriptor, TensorResourceId,
    operator::{OperatorFamily, OperatorId, shared_initial_operator_catalog},
};
use magnetar_kernel::kernel::{
    KernelError, KernelInvocation, KernelInvocationId, KernelMemoryClass, KernelResource,
    KernelResultStatus,
};
use magnetar_provider_api::{
    ExecutionPlanId, HostTensor, Provider, ProviderCancellationOutcome, ProviderExecutionApi,
    ProviderExecutionHandle,
};
use magnetar_provider_qnn::{
    QNN_PROVIDER_NAME, QnnEngine, QnnProvider, qnn_device_id, qnn_kernel_advertisements,
};

fn enabled() -> bool {
    let on = std::env::var("MAGNETAR_QNN_HARDWARE").is_ok_and(|v| v == "1");
    if !on {
        eprintln!("SKIPPED: MAGNETAR_QNN_HARDWARE=1 not set");
    }
    on
}

fn affinity_for(engine: QnnEngine) -> ResourceAffinity {
    ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new(QNN_PROVIDER_NAME))
        .with_device(DeviceBinding::new(qnn_device_id(engine, 0)))
}

fn f32_resource(id: &str, shape: &[u64], affinity: &ResourceAffinity) -> KernelResource {
    let desc = TensorDescriptor::new(
        ShapeDescriptor::new(shape.to_vec()),
        DTypeDescriptor::Portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    );
    KernelResource::new(
        TensorResourceDescriptor::new(TensorResourceId::new(id), desc, affinity.clone()),
        KernelMemoryClass::Device,
    )
}

#[test]
#[ignore = "requires a Qualcomm target with the QAIRT runtime installed"]
fn a_real_qnn_backend_is_discovered() {
    if !enabled() {
        return;
    }
    let provider = QnnProvider::new();
    for status in provider.backends() {
        eprintln!("backend status: {status:?}");
    }
    for diagnostic in provider.diagnostics() {
        eprintln!(
            "diagnostic {:?}: {} - {}",
            diagnostic.engine, diagnostic.code, diagnostic.message
        );
    }
    for dev in provider.devices() {
        let meta = dev.metadata();
        let caps: Vec<&str> = meta
            .execution_capabilities
            .iter()
            .map(|c| c.as_str())
            .collect();
        eprintln!(
            "device {} | arch={} | units={} | caps={:?}",
            dev.id(),
            meta.architecture,
            meta.compute_units,
            caps
        );
    }
    let ads = provider.kernel_advertisements();
    eprintln!(
        "health={:?} | executable={} | advertised_kernels={}",
        provider.health(),
        provider.is_executable(),
        ads.len()
    );

    assert!(provider.is_available(), "no QNN backend discovered");
    assert!(
        provider.is_executable(),
        "no QNN backend initialized for execution"
    );
    assert_eq!(provider.health(), ProviderHealth::Available);
    assert!(!provider.devices().is_empty());
    assert!(ads.len() >= 13);
    assert!(provider.execution_api().is_some());
}

#[test]
#[ignore = "requires a Qualcomm target with the QAIRT runtime installed"]
fn strict_routing_and_cancellation_behave_explicitly() {
    if !enabled() {
        return;
    }
    let provider = QnnProvider::new();
    let executor = provider
        .executor()
        .expect("QnnProvider should expose an executable QnnExecutor");

    let htp_ads = qnn_kernel_advertisements(QnnEngine::Htp, QNN_PROVIDER_NAME);
    let htp_add = htp_ads
        .iter()
        .find(|adv| adv.id.name == "htp-add")
        .expect("htp-add advertisement");
    let add_spec = shared_initial_operator_catalog()
        .get(&htp_add.implemented_operator)
        .expect("add operator spec");

    let a_id = TensorResourceId::new("smoke_a");
    let b_id = TensorResourceId::new("smoke_b");
    let out_id = TensorResourceId::new("smoke_out");
    executor.write_tensor(a_id.clone(), HostTensor::new([2, 4], vec![1.0; 8]).unwrap());
    executor.write_tensor(b_id.clone(), HostTensor::new([2, 4], vec![2.0; 8]).unwrap());

    // Wrong device targeting (HTP kernel invoked with GPU device) must fail explicitly.
    let gpu_affinity = affinity_for(QnnEngine::Gpu);
    let mut wrong_device_inv = KernelInvocation::new(
        KernelInvocationId::new("inv_wrong_dev"),
        htp_add.implemented_operator.clone(),
        htp_add.id.clone(),
        ProviderBinding::new(QNN_PROVIDER_NAME),
        gpu_affinity.clone(),
    )
    .with_input(f32_resource(a_id.as_str(), &[2, 4], &gpu_affinity))
    .with_input(f32_resource(b_id.as_str(), &[2, 4], &gpu_affinity))
    .with_output(f32_resource(out_id.as_str(), &[2, 4], &gpu_affinity));
    wrong_device_inv.device = Some(DeviceBinding::new(qnn_device_id(QnnEngine::Gpu, 0)));

    let res_wrong_dev = executor.execute_invocation(htp_add, add_spec, &wrong_device_inv);
    assert_eq!(res_wrong_dev.status, KernelResultStatus::Failed);
    assert!(
        matches!(
            res_wrong_dev.error,
            Some(KernelError::KernelDeviceUnsupported { .. })
        ),
        "expected KernelDeviceUnsupported, got {:?}",
        res_wrong_dev.error
    );

    // Unknown operator must fail explicitly.
    let unknown_op = OperatorId::magnetar("nonexistent-op", 1, OperatorFamily::Tensor);
    let htp_affinity = affinity_for(QnnEngine::Htp);
    let mut bad_op_inv = KernelInvocation::new(
        KernelInvocationId::new("inv_bad_op"),
        unknown_op,
        htp_add.id.clone(),
        ProviderBinding::new(QNN_PROVIDER_NAME),
        htp_affinity.clone(),
    )
    .with_input(f32_resource(a_id.as_str(), &[2, 4], &htp_affinity))
    .with_input(f32_resource(b_id.as_str(), &[2, 4], &htp_affinity))
    .with_output(f32_resource(out_id.as_str(), &[2, 4], &htp_affinity));
    bad_op_inv.device = Some(DeviceBinding::new(qnn_device_id(QnnEngine::Htp, 0)));
    bad_op_inv.attributes = BTreeMap::new();
    let res_bad_op = executor.execute_invocation(htp_add, add_spec, &bad_op_inv);
    assert_eq!(res_bad_op.status, KernelResultStatus::Failed);

    let handle = ProviderExecutionHandle::new(
        ScheduledOperationId::new(1),
        ExecutionPlanId::new("smoke-plan"),
        ProviderBinding::new(QNN_PROVIDER_NAME),
        Some(DeviceBinding::new(qnn_device_id(QnnEngine::Htp, 0))),
    );
    assert_eq!(
        ProviderExecutionApi::cancel(&*executor, &handle).unwrap(),
        ProviderCancellationOutcome::Unsupported
    );
    assert!(executor.read_tensor(&out_id).is_none());
}
