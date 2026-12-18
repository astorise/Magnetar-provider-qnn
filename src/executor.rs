//! `QnnExecutor`: this Provider's [`ProviderExecutionApi`] implementation.
//!
//! Routes each [`KernelInvocation`] strictly to the `QnnBackendSession`
//! matching its target QNN Device (`qnn:htp:0`, `qnn:gpu:0`, `qnn:cpu:0`).
//! Never falls back across engines or to host Rust code.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use magnetar_core::{
    ComputeDType, DTypeDescriptor, DeviceBinding, ProviderBinding, ProviderExecutionError,
    ProviderExecutionErrorCode, ProviderExecutionPhase, ScheduledOperationId, TensorDescriptor,
    TensorResourceDescriptor, TensorResourceId,
    operator::{ConcatAxis, OperatorAttributeValue, OperatorSpec, concat_axis},
};
use magnetar_graph::memory::{
    MemoryAllocationClass, MemoryAllocationId, MemoryAllocationOwner, MemoryAllocationRequest,
    MemoryError, MemoryManager, MemoryPlacement, TensorResidency,
};
use magnetar_kernel::kernel::{
    KernelAdvertisement, KernelError, KernelInvocation, KernelObservation, KernelObservationKind,
    KernelResult, KernelResultStatus,
};
use magnetar_provider_api::{
    ExecutionPlanId, HostTensor, ProviderCancellationOutcome, ProviderExecutionApi,
    ProviderExecutionHandle, ProviderExecutionId, ProviderExecutionRequest,
    ProviderExecutionResult, ProviderExecutionStatus, SchedulingState, TensorValue,
    TensorValueAdmissionError,
};

use crate::{
    device::qnn_device_id,
    engine::QnnEngine,
    runtime::{ExportedContextBinary, QnnBackendSession, QnnGraphSpec, QnnInputData, QnnOpKind},
};

pub const KERNEL_OBSERVATION_LOG_CAPACITY: usize = 4096;

pub struct QnnExecutor {
    provider_name: String,
    sessions: BTreeMap<QnnEngine, Arc<QnnBackendSession>>,
    storage: Mutex<BTreeMap<TensorResourceId, HostTensor>>,
    observations: Mutex<Vec<KernelObservation>>,
    submitted: Mutex<BTreeMap<ProviderExecutionId, ProviderExecutionRequest>>,
    kernel_executions: Mutex<BTreeMap<ProviderExecutionId, KernelResult>>,
    resource_allocations: Mutex<BTreeMap<TensorResourceId, MemoryAllocationId>>,
    next_execution_ordinal: AtomicU64,
}

impl QnnExecutor {
    pub(crate) fn new(
        provider_name: impl Into<String>,
        sessions: BTreeMap<QnnEngine, Arc<QnnBackendSession>>,
    ) -> Self {
        Self {
            provider_name: provider_name.into(),
            sessions,
            storage: Mutex::new(BTreeMap::new()),
            observations: Mutex::new(Vec::new()),
            submitted: Mutex::new(BTreeMap::new()),
            kernel_executions: Mutex::new(BTreeMap::new()),
            resource_allocations: Mutex::new(BTreeMap::new()),
            next_execution_ordinal: AtomicU64::new(0),
        }
    }

    pub fn session(&self, engine: QnnEngine) -> Option<&Arc<QnnBackendSession>> {
        self.sessions.get(&engine)
    }

    /// Compiles and exports a QNN context binary for `spec` on `engine`.
    pub fn compile_context_binary(
        &self,
        engine: QnnEngine,
        spec: &QnnGraphSpec,
    ) -> Result<ExportedContextBinary, crate::runtime::QnnRuntimeError> {
        let session =
            self.sessions
                .get(&engine)
                .ok_or(crate::runtime::QnnRuntimeError::Unsupported(
                    "requested QNN engine session is not initialized",
                ))?;
        session.compile_and_export_context_binary(spec)
    }

    /// Executes a previously exported QNN context binary on `engine`.
    pub fn execute_context_binary(
        &self,
        engine: QnnEngine,
        exported: &ExportedContextBinary,
        inputs: &[QnnInputData<'_>],
    ) -> Result<Vec<f32>, crate::runtime::QnnRuntimeError> {
        let session =
            self.sessions
                .get(&engine)
                .ok_or(crate::runtime::QnnRuntimeError::Unsupported(
                    "requested QNN engine session is not initialized",
                ))?;
        session.execute_from_context_binary(exported, inputs)
    }

    fn provider_binding(&self) -> ProviderBinding {
        ProviderBinding::new(self.provider_name.as_str())
    }

    fn default_device_binding(&self) -> Option<DeviceBinding> {
        self.sessions
            .keys()
            .next()
            .map(|engine| DeviceBinding::new(qnn_device_id(*engine, 0)))
    }

    fn observe(&self, observation: KernelObservation) {
        let mut log = self.observations.lock().unwrap();
        if log.len() >= KERNEL_OBSERVATION_LOG_CAPACITY {
            log.remove(0);
        }
        log.push(observation);
    }

    pub fn observations(&self) -> Vec<KernelObservation> {
        self.observations.lock().unwrap().clone()
    }

    pub fn write_tensor(&self, id: TensorResourceId, tensor: HostTensor) {
        self.storage.lock().unwrap().insert(id, tensor);
    }

    pub fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        self.storage.lock().unwrap().get(id).cloned()
    }

    pub fn release_tensor(&self, id: &TensorResourceId) -> bool {
        self.storage.lock().unwrap().remove(id).is_some()
    }

    pub fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.storage
            .lock()
            .unwrap()
            .get(id)
            .map(|t| t.shape.clone())
    }

    pub fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> bool {
        if let Some(allocation) = self.resource_allocations.lock().unwrap().remove(id) {
            let _ = memory.release(allocation);
        }
        self.storage.lock().unwrap().remove(id).is_some()
    }

    pub fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        let byte_size = std::mem::size_of_val(tensor.data.as_slice()) as u64;
        let allocation = memory.allocate(MemoryAllocationRequest::new(
            class,
            byte_size,
            MemoryPlacement::ProviderOwnedOpaque(self.provider_binding()),
            owner,
        ))?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(id.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.storage.lock().unwrap().insert(id, tensor);
        Ok(())
    }

    fn resolve_engine(
        &self,
        advertisement: &KernelAdvertisement,
        invocation: &KernelInvocation,
    ) -> Result<QnnEngine, KernelError> {
        let parse_device_id = |id: &str| -> Option<QnnEngine> {
            match id {
                "qnn:htp:0" => Some(QnnEngine::Htp),
                "qnn:gpu:0" => Some(QnnEngine::Gpu),
                "qnn:cpu:0" => Some(QnnEngine::Cpu),
                _ => None,
            }
        };
        let from_kernel = if invocation.kernel.name.starts_with("htp-") {
            Some(QnnEngine::Htp)
        } else if invocation.kernel.name.starts_with("gpu-") {
            Some(QnnEngine::Gpu)
        } else if invocation.kernel.name.starts_with("cpu-") {
            Some(QnnEngine::Cpu)
        } else {
            None
        };

        let engine = if let Some(dev) = invocation.device.as_ref() {
            let dev_engine = parse_device_id(dev.id().as_str()).ok_or_else(|| {
                KernelError::KernelDeviceUnsupported {
                    device: dev.to_string(),
                }
            })?;
            if let Some(k_engine) = from_kernel
                && k_engine != dev_engine
            {
                return Err(KernelError::KernelDeviceUnsupported {
                    device: dev.to_string(),
                });
            }
            dev_engine
        } else if advertisement.devices.len() == 1 {
            let dev = advertisement.devices.iter().next().unwrap();
            parse_device_id(dev.id().as_str()).ok_or_else(|| {
                KernelError::KernelDeviceUnsupported {
                    device: dev.to_string(),
                }
            })?
        } else {
            from_kernel.ok_or_else(|| KernelError::KernelNotFound {
                kernel: invocation.kernel.name.clone(),
            })?
        };

        if !self.sessions.contains_key(&engine) {
            return Err(KernelError::KernelDeviceUnsupported {
                device: qnn_device_id(engine, 0).to_string(),
            });
        }
        Ok(engine)
    }

    pub fn execute_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
    ) -> KernelResult {
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelDispatchStarted)
                .with_kernel(&invocation.kernel)
                .with_invocation(invocation.id.clone()),
        );
        if invocation.deadline_millis == Some(0) {
            let error = KernelError::KernelTimeout;
            self.observe(
                KernelObservation::new(KernelObservationKind::KernelTimeout)
                    .with_kernel(&invocation.kernel)
                    .with_invocation(invocation.id.clone()),
            );
            return KernelResult::failure(invocation.id.clone(), error);
        }
        match advertisement
            .validate_invocation(operator, invocation)
            .and_then(|()| self.run_invocation(advertisement, invocation))
        {
            Ok(result) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchCompleted)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                );
                result
            }
            Err(error) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchFailed)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone())
                        .with_redacted_metadata("error", error.id()),
                );
                KernelResult::failure(invocation.id.clone(), error)
            }
        }
    }

    fn run_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        invocation: &KernelInvocation,
    ) -> Result<KernelResult, KernelError> {
        let engine = self.resolve_engine(advertisement, invocation)?;
        let session =
            self.sessions
                .get(&engine)
                .ok_or_else(|| KernelError::KernelDeviceUnsupported {
                    device: qnn_device_id(engine, 0).to_string(),
                })?;

        let op_name = invocation.operator.name();
        let inputs_host: Vec<HostTensor> = {
            let storage = self.storage.lock().unwrap();
            invocation
                .inputs
                .iter()
                .map(|r| {
                    let id = &r.resource.id;
                    storage
                        .get(id)
                        .cloned()
                        .ok_or_else(|| KernelError::KernelExecutionFailed {
                            reason: format!("missing input tensor '{id}'"),
                        })
                })
                .collect::<Result<Vec<_>, _>>()?
        };

        let out_resource =
            invocation
                .outputs
                .first()
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: "invocation missing output resource".into(),
                })?;
        let out_shape_u64 = out_resource.resource.descriptor.shape.dimensions.clone();
        let out_shape_u32 = to_u32_shape(&out_shape_u64)?;

        let input_shapes_u32: Vec<Vec<u32>> = inputs_host
            .iter()
            .map(|t| to_u32_shape(&t.shape))
            .collect::<Result<Vec<_>, _>>()?;

        let output_data: Vec<f32> = match op_name {
            "add" | "residual-add" => {
                require_inputs(&inputs_host, 2, op_name)?;
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Add,
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "mul" => {
                require_inputs(&inputs_host, 2, op_name)?;
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Mul,
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "matmul" => {
                require_inputs(&inputs_host, 2, op_name)?;
                require_f32_accumulation(&invocation.attributes)?;
                let transpose_a = attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b = attribute_bool(&invocation.attributes, "transpose_b", false);
                let spec = QnnGraphSpec {
                    op: QnnOpKind::MatMul {
                        transpose_a,
                        transpose_b,
                    },
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "matmul-bias" => {
                require_inputs(&inputs_host, 3, op_name)?;
                require_f32_accumulation(&invocation.attributes)?;
                let transpose_a = attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b = attribute_bool(&invocation.attributes, "transpose_b", false);
                let spec = QnnGraphSpec {
                    op: QnnOpKind::MatMulBias {
                        transpose_a,
                        transpose_b,
                    },
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                            QnnInputData::F32(&inputs_host[2].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "matmul-residual" => {
                require_inputs(&inputs_host, 3, op_name)?;
                require_f32_accumulation(&invocation.attributes)?;
                let transpose_a = attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b = attribute_bool(&invocation.attributes, "transpose_b", false);
                let spec = QnnGraphSpec {
                    op: QnnOpKind::MatMulResidual {
                        transpose_a,
                        transpose_b,
                    },
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                            QnnInputData::F32(&inputs_host[2].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "rmsnorm" => {
                if inputs_host.is_empty() {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "rmsnorm requires at least 1 input".into(),
                    });
                }
                let with_weight = inputs_host.len() >= 2;
                if let Some(OperatorAttributeValue::Boolean(with_scale)) =
                    invocation.attributes.get("with_scale")
                    && *with_scale != with_weight
                {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!(
                            "rmsnorm with_scale {with_scale} contradicts its {} input(s)",
                            inputs_host.len()
                        ),
                    });
                }
                if invocation.attributes.contains_key("head_count")
                    || invocation.attributes.contains_key("head_dimension")
                {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: "rmsnorm per-head attributes are not implemented on QNN".into(),
                    });
                }
                let epsilon = attribute_float(&invocation.attributes, "epsilon", 1e-6);
                if epsilon <= 0.0 || !epsilon.is_finite() {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: "rmsnorm epsilon must be positive and finite".into(),
                    });
                }
                let weight_offset_bits = match invocation.attributes.get("weight_offset") {
                    None => None,
                    Some(OperatorAttributeValue::Float(offset))
                        if offset.is_finite() && with_weight =>
                    {
                        Some((*offset as f32).to_bits())
                    }
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("rmsnorm weight_offset {other:?}"),
                        });
                    }
                };
                let spec = QnnGraphSpec {
                    op: QnnOpKind::RmsNorm {
                        epsilon_bits: epsilon.to_bits(),
                        with_weight,
                        weight_offset_bits,
                    },
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                let qnn_inputs = if with_weight {
                    vec![
                        QnnInputData::F32(&inputs_host[0].data),
                        QnnInputData::F32(&inputs_host[1].data),
                    ]
                } else {
                    vec![QnnInputData::F32(&inputs_host[0].data)]
                };
                session
                    .execute(&spec, &qnn_inputs)
                    .map_err(runtime_err_to_kernel)?
            }
            "softmax" => {
                require_inputs(&inputs_host, 1, op_name)?;
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Softmax,
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(&spec, &[QnnInputData::F32(&inputs_host[0].data)])
                    .map_err(runtime_err_to_kernel)?
            }
            "silu" => {
                require_inputs(&inputs_host, 1, op_name)?;
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Silu,
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(&spec, &[QnnInputData::F32(&inputs_host[0].data)])
                    .map_err(runtime_err_to_kernel)?
            }
            "silu-mul" => {
                require_inputs(&inputs_host, 2, op_name)?;
                let spec = QnnGraphSpec {
                    op: QnnOpKind::SiluMul,
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "gelu" => {
                require_inputs(&inputs_host, 1, op_name)?;
                match invocation.attributes.get("approximate") {
                    None => {}
                    Some(OperatorAttributeValue::String(v)) if v == "tanh" => {}
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("gelu approximate {other:?}"),
                        });
                    }
                }
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Gelu,
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(&spec, &[QnnInputData::F32(&inputs_host[0].data)])
                    .map_err(runtime_err_to_kernel)?
            }
            "concat" => {
                require_inputs(&inputs_host, 2, op_name)?;
                match concat_axis(&invocation.attributes) {
                    Some(ConcatAxis::Rows) | None => {
                        if invocation.attributes.contains_key("axis")
                            && concat_axis(&invocation.attributes) != Some(ConcatAxis::Rows)
                        {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "concat axis must be 'rows'".into(),
                            });
                        }
                    }
                    Some(ConcatAxis::Heads) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "concat axis='heads' is not implemented on QNN".into(),
                        });
                    }
                }
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Concat { axis: 0 },
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::F32(&inputs_host[1].data),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            "embedding" => {
                require_inputs(&inputs_host, 2, op_name)?;
                let vocab = inputs_host[0].shape.first().copied().unwrap_or(0);
                let mut ids_i32 = Vec::with_capacity(inputs_host[1].data.len());
                for &val in &inputs_host[1].data {
                    if !val.is_finite() || val < 0.0 || val != val.floor() || (val as u64) >= vocab
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: "embedding lookup id is out of vocabulary bounds".into(),
                        });
                    }
                    ids_i32.push(val as i32);
                }
                let scale_bits = match invocation.attributes.get("scale") {
                    None => None,
                    Some(OperatorAttributeValue::Float(v)) if v.is_finite() => {
                        Some((*v as f32).to_bits())
                    }
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("embedding scale {other:?}"),
                        });
                    }
                };
                let spec = QnnGraphSpec {
                    op: QnnOpKind::Embedding { scale_bits },
                    input_shapes: input_shapes_u32,
                    output_shape: out_shape_u32,
                };
                session
                    .execute(
                        &spec,
                        &[
                            QnnInputData::F32(&inputs_host[0].data),
                            QnnInputData::I32(&ids_i32),
                        ],
                    )
                    .map_err(runtime_err_to_kernel)?
            }
            other => {
                return Err(KernelError::KernelNotFound {
                    kernel: other.into(),
                });
            }
        };

        let out_tensor = HostTensor::new(out_shape_u64, output_data).map_err(|err| {
            KernelError::KernelExecutionFailed {
                reason: err.to_string(),
            }
        })?;
        self.storage
            .lock()
            .unwrap()
            .insert(out_resource.resource.id.clone(), out_tensor);

        let mut result = KernelResult::success(invocation.id.clone());
        result
            .output_readiness
            .insert(out_resource.resource.id.to_string(), true);
        result.updated_resources.push(out_resource.resource.clone());
        Ok(result)
    }

    pub fn execute_invocation_with_memory_manager(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> KernelResult {
        let provider = self.provider_binding();
        let target_device = invocation
            .device
            .clone()
            .or_else(|| advertisement.devices.iter().next().cloned())
            .or_else(|| self.default_device_binding());
        let mut admitted: Vec<(TensorResourceId, MemoryAllocationId)> =
            Vec::with_capacity(invocation.outputs.len());
        let mut preadmitted: BTreeSet<TensorResourceId> = BTreeSet::new();
        for output in &invocation.outputs {
            let resource = &output.resource;
            let tracked = self
                .resource_allocations
                .lock()
                .unwrap()
                .get(&resource.id)
                .copied();
            let resident = memory
                .tensor_residency(&resource.id)
                .and_then(|residency| residency.allocation);
            if memory.tensor_residency(&resource.id).is_some() && resident != tracked {
                if let Some(stale) = self
                    .resource_allocations
                    .lock()
                    .unwrap()
                    .remove(&resource.id)
                {
                    let _ = memory.release(stale);
                }
                preadmitted.insert(resource.id.clone());
                continue;
            }
            let byte_size = match resource.descriptor.byte_size() {
                Ok(byte_size) => byte_size,
                Err(error) => {
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "cannot admit output {}: invalid tensor descriptor ({error:?})",
                                resource.id
                            ),
                        },
                    );
                }
            };
            let placement = match target_device.clone() {
                Some(dev) => MemoryPlacement::Device(dev),
                None => MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
            };
            let request = MemoryAllocationRequest::new(
                MemoryAllocationClass::Tensor,
                byte_size,
                placement,
                MemoryAllocationOwner::Provider(provider.clone()),
            )
            .with_affinity(resource.affinity.clone());
            match memory.allocate(request) {
                Ok(allocation) => admitted.push((resource.id.clone(), allocation.id)),
                Err(error) => {
                    self.observe(
                        KernelObservation::new(
                            KernelObservationKind::KernelMemoryFeasibilityFailed,
                        )
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                    );
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "memory admission denied for output {}: {error:?}",
                                resource.id
                            ),
                        },
                    );
                }
            }
        }

        let result = self.execute_invocation(advertisement, operator, invocation);
        if result.status != KernelResultStatus::Succeeded {
            for (_, allocation_id) in &admitted {
                let _ = memory.release(*allocation_id);
            }
            return result;
        }
        for resource in &result.updated_resources {
            if preadmitted.contains(&resource.id) {
                continue;
            }
            let Some((_, allocation_id)) = admitted
                .iter()
                .find(|(resource_id, _)| *resource_id == resource.id)
                .map(|(resource_id, allocation_id)| (resource_id.clone(), *allocation_id))
            else {
                continue;
            };
            let placement = match target_device.clone() {
                Some(dev) => MemoryPlacement::Device(dev),
                None => MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
            };
            let _ = memory.record_tensor_residency(
                TensorResidency::new(resource.id.clone(), placement, resource.affinity.clone())
                    .with_allocation(allocation_id),
            );
            let previous = self
                .resource_allocations
                .lock()
                .unwrap()
                .insert(resource.id.clone(), allocation_id);
            if let Some(previous) = previous {
                let _ = memory.release(previous);
            }
        }
        result
    }

    pub fn submit_kernel_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> ProviderExecutionHandle {
        let ordinal = self.next_execution_ordinal.fetch_add(1, Ordering::Relaxed);
        let provider = self.provider_binding();
        let device = invocation
            .device
            .clone()
            .or_else(|| advertisement.devices.iter().next().cloned())
            .or_else(|| self.default_device_binding());
        let handle = ProviderExecutionHandle {
            id: ProviderExecutionId::new(format!(
                "qnn-kernel:{ordinal}:{}:{}",
                invocation.id, provider
            )),
            operation: ScheduledOperationId::new(ordinal),
            plan: ExecutionPlanId::new(invocation.id.as_str().to_string()),
            provider,
            device,
        };
        let result = self.execute_invocation_with_memory_manager(
            advertisement,
            operator,
            invocation,
            memory,
        );
        self.kernel_executions
            .lock()
            .unwrap()
            .insert(handle.id.clone(), result);
        handle
    }

    pub fn complete_kernel_invocation(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.kernel_executions
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no QNN kernel execution is associated with this handle",
                )
            })
    }
}

impl ProviderExecutionApi for QnnExecutor {
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let handle = ProviderExecutionHandle::new(
            request.operation,
            request.plan.id.clone(),
            request.provider.clone(),
            request.device.clone(),
        );
        self.submitted
            .lock()
            .unwrap()
            .insert(handle.id.clone(), request);
        Ok(handle)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        if !self.submitted.lock().unwrap().contains_key(&handle.id) {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Observe,
                handle.provider.clone(),
                handle.device.clone(),
                "no submission is associated with this handle",
            ));
        }
        Ok(ProviderExecutionStatus::new(
            handle.clone(),
            SchedulingState::Completed,
        ))
    }

    fn cancel(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        Ok(ProviderCancellationOutcome::Unsupported)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.submitted
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no submission is associated with this handle",
                )
            })?;
        Ok(ProviderExecutionResult::completed(
            handle.clone(),
            Vec::new(),
        ))
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.submitted.lock().unwrap().remove(&handle.id);
        Ok(())
    }

    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        Ok(self.submit_kernel_invocation(advertisement, operator, invocation, memory))
    }

    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.complete_kernel_invocation(handle)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        QnnExecutor::write_tensor(self, id, tensor);
        Ok(())
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        QnnExecutor::read_tensor(self, id)
    }

    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        Ok(QnnExecutor::release_tensor(self, id))
    }

    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(QnnExecutor::release_admitted_tensor(self, memory, id))
    }

    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        QnnExecutor::write_tensor_admitted(self, memory, resource_id, tensor, class, owner)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        QnnExecutor::read_tensor(self, id).map(TensorValue::Host)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        QnnExecutor::resident_shape(self, id)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        match value {
            TensorValue::Host(tensor) => {
                QnnExecutor::write_tensor(self, id, tensor);
                Ok(())
            }
            TensorValue::Opaque => {
                if self.storage.lock().unwrap().contains_key(&id) {
                    Ok(())
                } else {
                    Err(ProviderExecutionError::new(
                        ProviderExecutionErrorCode::MaterializationFailed,
                        ProviderExecutionPhase::Submit,
                        self.provider_binding(),
                        self.default_device_binding(),
                        format!("no existing QNN tensor resource for opaque '{id}'"),
                    ))
                }
            }
        }
    }

    fn write_zeroed_tensor(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
    ) -> Result<bool, ProviderExecutionError> {
        let len = shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
            })
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::MaterializationFailed,
                    ProviderExecutionPhase::Submit,
                    self.provider_binding(),
                    self.default_device_binding(),
                    "zeroed tensor shape overflow",
                )
            })?;
        let tensor = HostTensor::new(shape.to_vec(), vec![0.0_f32; len]).map_err(|err| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::MaterializationFailed,
                ProviderExecutionPhase::Submit,
                self.provider_binding(),
                self.default_device_binding(),
                err.to_string(),
            )
        })?;
        QnnExecutor::write_tensor(self, id.clone(), tensor);
        Ok(true)
    }

    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        match value {
            TensorValue::Host(tensor) => {
                QnnExecutor::write_tensor_admitted(self, memory, resource_id, tensor, class, owner)
                    .map_err(TensorValueAdmissionError::Memory)
            }
            TensorValue::Opaque => {
                if self.storage.lock().unwrap().contains_key(&resource_id) {
                    Ok(())
                } else {
                    Err(TensorValueAdmissionError::Provider(
                        ProviderExecutionError::new(
                            ProviderExecutionErrorCode::MaterializationFailed,
                            ProviderExecutionPhase::Submit,
                            self.provider_binding(),
                            self.default_device_binding(),
                            format!("no existing QNN tensor resource for opaque '{resource_id}'"),
                        ),
                    ))
                }
            }
        }
    }

    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        let cloned = self
            .storage
            .lock()
            .unwrap()
            .get(from)
            .cloned()
            .ok_or_else(|| {
                TensorValueAdmissionError::Provider(ProviderExecutionError::new(
                    ProviderExecutionErrorCode::MaterializationFailed,
                    ProviderExecutionPhase::Submit,
                    self.provider_binding(),
                    self.default_device_binding(),
                    format!("copy_tensor_admitted: missing source '{from}'"),
                ))
            })?;
        let byte_size = std::mem::size_of_val(cloned.data.as_slice()) as u64;
        let allocation = memory
            .allocate(MemoryAllocationRequest::new(
                class,
                byte_size,
                MemoryPlacement::ProviderOwnedOpaque(self.provider_binding()),
                owner,
            ))
            .map_err(TensorValueAdmissionError::Memory)?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(to.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.storage.lock().unwrap().insert(to, cloned);
        Ok(allocation.id)
    }

    fn observations(&self) -> Vec<KernelObservation> {
        QnnExecutor::observations(self)
    }
}

fn to_u32_shape(shape: &[u64]) -> Result<Vec<u32>, KernelError> {
    shape
        .iter()
        .map(|&d| {
            u32::try_from(d).map_err(|_| KernelError::KernelShapeUnsupported {
                reason: format!("dimension {d} exceeds u32"),
            })
        })
        .collect()
}

fn require_inputs(inputs: &[HostTensor], expected: usize, op: &str) -> Result<(), KernelError> {
    if inputs.len() < expected {
        return Err(KernelError::KernelExecutionFailed {
            reason: format!("{op} requires {expected} inputs, got {}", inputs.len()),
        });
    }
    Ok(())
}

fn require_f32_accumulation(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), KernelError> {
    if let Some(OperatorAttributeValue::DType(dtype)) = attributes.get("accumulation_dtype")
        && *dtype != ComputeDType::Float32
    {
        return Err(KernelError::KernelDTypeUnsupported {
            dtype: format!("the QNN Provider accumulates in f32/fp16; requested {dtype:?}"),
        });
    }
    Ok(())
}

fn attribute_bool(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
    key: &str,
    default: bool,
) -> bool {
    match attributes.get(key) {
        Some(OperatorAttributeValue::Boolean(value)) => *value,
        _ => default,
    }
}

fn attribute_float(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
    key: &str,
    default: f32,
) -> f32 {
    match attributes.get(key) {
        Some(OperatorAttributeValue::Float(value)) => *value as f32,
        _ => default,
    }
}

fn runtime_err_to_kernel(err: crate::runtime::QnnRuntimeError) -> KernelError {
    KernelError::KernelExecutionFailed {
        reason: err.to_string(),
    }
}

/// Helper for inspecting whether a [`TensorResourceDescriptor`] is f32.
#[allow(dead_code)]
fn _is_f32(desc: &TensorDescriptor) -> bool {
    matches!(desc.dtype, DTypeDescriptor::Portable(ComputeDType::Float32))
}

#[allow(dead_code)]
fn _unused_desc(_d: &TensorResourceDescriptor) {}
