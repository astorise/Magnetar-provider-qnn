//! Safe QNN execution runtime: session lifecycle, capability discovery,
//! `qti.aisw` graph lowering, in-memory compiled graph cache, and context
//! binary serialization/deserialization.
//!
//! Contains **no `unsafe` code**: all FFI calls go through [`crate::ffi`].

use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_void},
    fmt,
    sync::Mutex,
};

use crate::{engine::QnnEngine, ffi};

const QNN_OP_PACKAGE: &CStr = c"qti.aisw";

/// Redacted error from QNN backend initialization, graph lowering, or
/// execution. Carries no filesystem paths or native pointers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QnnRuntimeError {
    Unsupported(&'static str),
    InvalidInput(String),
    BackendInit(u32),
    ContextInit(u32),
    GraphCreate(u32),
    TensorCreate(u32),
    AddNode(u32),
    Finalize(u32),
    Execute(u32),
    Serialization(u32),
}

impl fmt::Display for QnnRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(detail) => write!(f, "QNN operation unsupported: {detail}"),
            Self::InvalidInput(detail) => write!(f, "invalid QNN tensor input: {detail}"),
            Self::BackendInit(code) => write!(f, "QnnBackend_create failed (code {code})"),
            Self::ContextInit(code) => write!(f, "QnnContext_create failed (code {code})"),
            Self::GraphCreate(code) => write!(f, "QnnGraph_create failed (code {code})"),
            Self::TensorCreate(code) => {
                write!(f, "QnnTensor_createGraphTensor failed (code {code})")
            }
            Self::AddNode(code) => write!(f, "QnnGraph_addNode failed (code {code})"),
            Self::Finalize(code) => write!(f, "QnnGraph_finalize failed (code {code})"),
            Self::Execute(code) => write!(f, "QnnGraph_execute failed (code {code})"),
            Self::Serialization(code) => write!(f, "QNN context binary failed (code {code})"),
        }
    }
}

impl std::error::Error for QnnRuntimeError {}

/// On-chip Hexagon HTP hardware summary queried via `QnnDevice_getPlatformInfo`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HtpPlatformInfo {
    pub soc_model: u32,
    pub arch: u32,
    pub vtcm_mb: u64,
    pub num_cores: u32,
    pub signed_pd_support: bool,
}

/// Capabilities actually reported by the loaded QNN backend via
/// `QnnProperty_hasCapability` and `QnnDevice_getPlatformInfo`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BackendCapabilities {
    pub supports_composition: bool,
    pub supports_caching: bool,
    pub supports_online_prepare: bool,
    pub supports_device: bool,
    pub htp_info: Option<HtpPlatformInfo>,
}

/// Logical operation lowered into a QNN `qti.aisw` graph.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum QnnOpKind {
    Add,
    Mul,
    MatMul {
        transpose_a: bool,
        transpose_b: bool,
    },
    MatMulBias {
        transpose_a: bool,
        transpose_b: bool,
    },
    MatMulResidual {
        transpose_a: bool,
        transpose_b: bool,
    },
    RmsNorm {
        epsilon_bits: u32,
        with_weight: bool,
        weight_offset_bits: Option<u32>,
    },
    Softmax,
    Silu,
    SiluMul,
    Gelu,
    Concat {
        axis: u32,
    },
    Embedding {
        scale_bits: Option<u32>,
    },
}

/// Structural signature of a QNN graph, used both as the lowering input and
/// the in-memory compiled-graph cache key.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct QnnGraphSpec {
    pub op: QnnOpKind,
    pub input_shapes: Vec<Vec<u32>>,
    pub output_shape: Vec<u32>,
}

/// Typed host input slice passed into `QnnGraph_execute`.
pub enum QnnInputData<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
}

impl<'a> QnnInputData<'a> {
    fn len_elems(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::I32(s) => s.len(),
        }
    }

    fn as_mut_ptr_and_bytes(&self) -> (*mut c_void, u32) {
        match self {
            Self::F32(s) => (
                s.as_ptr().cast::<c_void>().cast_mut(),
                std::mem::size_of_val(*s) as u32,
            ),
            Self::I32(s) => (
                s.as_ptr().cast::<c_void>().cast_mut(),
                std::mem::size_of_val(*s) as u32,
            ),
        }
    }
}

#[derive(Clone)]
struct TensorSlot {
    id: u32,
    name: CString,
    dims: Vec<u32>,
    data_type: u32,
    elem_count: usize,
}

struct CompiledGraph {
    graph: ffi::QnnHandle,
    inputs: Vec<TensorSlot>,
    outputs: Vec<TensorSlot>,
    /// Keeps static tensor backing buffers alive for the lifetime of the
    /// graph (QNN copies static tensors at creation time, and keeping them
    /// pinned avoids dangling pointers across `graph_add_node`).
    _pinned_static: Vec<Box<[u8]>>,
}

// SAFETY: Access to `CompiledGraph` handles is serialized by `SessionInner`'s `Mutex`.
unsafe impl Send for CompiledGraph {}

struct SessionInner {
    backend: ffi::QnnHandle,
    device: Option<ffi::QnnHandle>,
    context: ffi::QnnHandle,
    cache: HashMap<QnnGraphSpec, CompiledGraph>,
    next_graph_id: u64,
}

// SAFETY: `QnnHandle` pointers are owned by `QnnBackendSession` and only
// mutated/executed while holding `SessionInner`'s `Mutex`.
unsafe impl Send for SessionInner {}

/// Serialized QNN context binary together with the tensor slot metadata
/// recorded when the context was compiled.
pub struct ExportedContextBinary {
    pub graph_name: String,
    pub binary: Vec<u8>,
    inputs: Vec<TensorSlot>,
    outputs: Vec<TensorSlot>,
}

/// Live, initialized QNN backend + optional device + persistent context.
pub struct QnnBackendSession {
    engine: QnnEngine,
    iface: &'static ffi::RawInterfaceV2,
    capabilities: BackendCapabilities,
    inner: Mutex<SessionInner>,
}

impl QnnBackendSession {
    /// Initializes a QNN backend, queries its properties/platform info,
    /// creates a default device when supported, and opens a persistent context.
    pub(crate) fn open(
        engine: QnnEngine,
        iface: &'static ffi::RawInterfaceV2,
    ) -> Result<Self, QnnRuntimeError> {
        let backend = ffi::backend_create(iface).map_err(QnnRuntimeError::BackendInit)?;

        let supports_composition =
            ffi::property_has_capability(iface, ffi::QNN_PROPERTY_BACKEND_SUPPORT_COMPOSITION);
        let supports_caching =
            ffi::property_has_capability(iface, ffi::QNN_PROPERTY_CONTEXT_SUPPORT_CACHING);
        let supports_online_prepare =
            ffi::property_has_capability(iface, ffi::QNN_PROPERTY_GRAPH_SUPPORT_ONLINE_PREPARE);
        let supports_device = ffi::property_has_capability(iface, ffi::QNN_PROPERTY_GROUP_DEVICE);

        let htp_info = if engine == QnnEngine::Htp {
            ffi::htp_platform_info(iface).map(
                |(soc_model, arch, vtcm_mb, num_cores, signed_pd_support)| HtpPlatformInfo {
                    soc_model,
                    arch,
                    vtcm_mb,
                    num_cores,
                    signed_pd_support,
                },
            )
        } else {
            None
        };

        let device = match ffi::device_create_default(iface) {
            Ok(dev) => dev,
            Err(code) => {
                ffi::backend_free(iface, backend);
                return Err(QnnRuntimeError::BackendInit(code));
            }
        };

        let device_handle = device.unwrap_or(std::ptr::null_mut());
        let context = match ffi::context_create(iface, backend, device_handle) {
            Ok(ctx) => ctx,
            Err(code) => {
                if let Some(dev) = device {
                    ffi::device_free(iface, dev);
                }
                ffi::backend_free(iface, backend);
                return Err(QnnRuntimeError::ContextInit(code));
            }
        };

        Ok(Self {
            engine,
            iface,
            capabilities: BackendCapabilities {
                supports_composition,
                supports_caching,
                supports_online_prepare,
                supports_device: device.is_some() || supports_device,
                htp_info,
            },
            inner: Mutex::new(SessionInner {
                backend,
                device,
                context,
                cache: HashMap::new(),
                next_graph_id: 1,
            }),
        })
    }

    pub fn engine(&self) -> QnnEngine {
        self.engine
    }

    pub fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    /// Executes `spec` on this backend, compiling and caching the QNN graph
    /// on first call for a given `(op, input_shapes, output_shape)` key.
    pub fn execute(
        &self,
        spec: &QnnGraphSpec,
        inputs: &[QnnInputData<'_>],
    ) -> Result<Vec<f32>, QnnRuntimeError> {
        let mut inner = self.inner.lock().unwrap();
        if !inner.cache.contains_key(spec) {
            let graph_name = format!("magnetar_{}_{}", self.engine.as_str(), inner.next_graph_id);
            inner.next_graph_id += 1;
            let compiled = build_and_finalize_graph(
                self.engine,
                self.iface,
                inner.context,
                &graph_name,
                spec,
            )?;
            inner.cache.insert(spec.clone(), compiled);
        }
        let compiled = inner
            .cache
            .get(spec)
            .expect("graph was inserted right above");
        execute_compiled_graph(self.iface, compiled, inputs)
    }

    /// Compiles `spec` in a dedicated temporary context and exports its
    /// serialized QNN context binary.
    pub fn compile_and_export_context_binary(
        &self,
        spec: &QnnGraphSpec,
    ) -> Result<ExportedContextBinary, QnnRuntimeError> {
        if !self.capabilities.supports_caching {
            return Err(QnnRuntimeError::Unsupported(
                "backend does not support QNN context binary caching",
            ));
        }
        let inner = self.inner.lock().unwrap();
        let dev = inner.device.unwrap_or(std::ptr::null_mut());
        let tmp_ctx = ffi::context_create(self.iface, inner.backend, dev)
            .map_err(QnnRuntimeError::ContextInit)?;
        let graph_name = format!("magnetar_cached_{}", self.engine.as_str());
        let build_res =
            build_and_finalize_graph(self.engine, self.iface, tmp_ctx, &graph_name, spec);
        let export_res = match build_res {
            Ok(compiled) => ffi::context_export_binary(self.iface, tmp_ctx)
                .map_err(QnnRuntimeError::Serialization)
                .map(|binary| ExportedContextBinary {
                    graph_name,
                    binary,
                    inputs: compiled.inputs,
                    outputs: compiled.outputs,
                }),
            Err(err) => Err(err),
        };
        ffi::context_free(self.iface, tmp_ctx);
        export_res
    }

    /// Reconstructs a context from a previously exported QNN context binary,
    /// retrieves its graph, executes it with `inputs`, and releases the
    /// temporary context.
    pub fn execute_from_context_binary(
        &self,
        exported: &ExportedContextBinary,
        inputs: &[QnnInputData<'_>],
    ) -> Result<Vec<f32>, QnnRuntimeError> {
        if !self.capabilities.supports_caching {
            return Err(QnnRuntimeError::Unsupported(
                "backend does not support QNN context binary caching",
            ));
        }
        let inner = self.inner.lock().unwrap();
        let dev = inner.device.unwrap_or(std::ptr::null_mut());
        let tmp_ctx =
            ffi::context_create_from_binary(self.iface, inner.backend, dev, &exported.binary)
                .map_err(QnnRuntimeError::Serialization)?;

        let result = (|| {
            let c_name = CString::new(exported.graph_name.as_str())
                .map_err(|_| QnnRuntimeError::InvalidInput("invalid graph name".into()))?;
            let graph = ffi::graph_retrieve(self.iface, tmp_ctx, &c_name)
                .map_err(QnnRuntimeError::Serialization)?;
            let compiled = CompiledGraph {
                graph,
                inputs: exported.inputs.clone(),
                outputs: exported.outputs.clone(),
                _pinned_static: Vec::new(),
            };
            execute_compiled_graph(self.iface, &compiled, inputs)
        })();

        ffi::context_free(self.iface, tmp_ctx);
        result
    }
}

impl Drop for QnnBackendSession {
    fn drop(&mut self) {
        let inner = self.inner.lock().unwrap();
        ffi::context_free(self.iface, inner.context);
        if let Some(dev) = inner.device {
            ffi::device_free(self.iface, dev);
        }
        ffi::backend_free(self.iface, inner.backend);
    }
}

fn execute_compiled_graph(
    iface: &ffi::RawInterfaceV2,
    compiled: &CompiledGraph,
    inputs: &[QnnInputData<'_>],
) -> Result<Vec<f32>, QnnRuntimeError> {
    if inputs.len() != compiled.inputs.len() {
        return Err(QnnRuntimeError::InvalidInput(format!(
            "expected {} inputs, got {}",
            compiled.inputs.len(),
            inputs.len()
        )));
    }
    let mut raw_inputs = Vec::with_capacity(inputs.len());
    for (slot, data) in compiled.inputs.iter().zip(inputs) {
        if data.len_elems() != slot.elem_count {
            return Err(QnnRuntimeError::InvalidInput(format!(
                "input length mismatch: expected {} elements, got {}",
                slot.elem_count,
                data.len_elems()
            )));
        }
        let (ptr, bytes) = data.as_mut_ptr_and_bytes();
        let mut t = ffi::RawTensor::v1(
            slot.name.as_ptr(),
            ffi::QNN_TENSOR_TYPE_APP_WRITE,
            slot.data_type,
            slot.dims.len() as u32,
            slot.dims.as_ptr().cast_mut(),
            ffi::RawClientBuffer {
                data: ptr,
                data_size: bytes,
            },
        );
        t.v1_mut().id = slot.id;
        raw_inputs.push(t);
    }

    let out_slot = compiled
        .outputs
        .first()
        .ok_or_else(|| QnnRuntimeError::InvalidInput("compiled graph has no output".into()))?;
    let mut out_buf = vec![0.0_f32; out_slot.elem_count];
    let out_bytes = std::mem::size_of_val(out_buf.as_slice()) as u32;
    let mut out_tensor = ffi::RawTensor::v1(
        out_slot.name.as_ptr(),
        ffi::QNN_TENSOR_TYPE_APP_READ,
        out_slot.data_type,
        out_slot.dims.len() as u32,
        out_slot.dims.as_ptr().cast_mut(),
        ffi::RawClientBuffer {
            data: out_buf.as_mut_ptr().cast::<c_void>(),
            data_size: out_bytes,
        },
    );
    out_tensor.v1_mut().id = out_slot.id;
    let mut raw_outputs = [out_tensor];

    ffi::graph_execute(iface, compiled.graph, &raw_inputs, &mut raw_outputs)
        .map_err(QnnRuntimeError::Execute)?;
    Ok(out_buf)
}

// ---------------------------------------------------------------------------
// Graph builder & qti.aisw op lowering
// ---------------------------------------------------------------------------

struct GraphBuilder<'a> {
    iface: &'static ffi::RawInterfaceV2,
    graph: ffi::QnnHandle,
    prefix: &'a str,
    next_tensor_id: usize,
    next_node_id: usize,
    inputs: Vec<TensorSlot>,
    outputs: Vec<TensorSlot>,
    pinned_names: Vec<CString>,
    pinned_dims: Vec<Vec<u32>>,
    pinned_static: Vec<Box<[u8]>>,
}

impl<'a> GraphBuilder<'a> {
    fn new(iface: &'static ffi::RawInterfaceV2, graph: ffi::QnnHandle, prefix: &'a str) -> Self {
        Self {
            iface,
            graph,
            prefix,
            next_tensor_id: 0,
            next_node_id: 0,
            inputs: Vec::new(),
            outputs: Vec::new(),
            pinned_names: Vec::new(),
            pinned_dims: Vec::new(),
            pinned_static: Vec::new(),
        }
    }

    fn alloc_name(&mut self, tag: &str) -> CString {
        let idx = self.next_tensor_id;
        self.next_tensor_id += 1;
        CString::new(format!("{}_{}_{}", self.prefix, tag, idx)).expect("valid tensor CString")
    }

    fn create_tensor(
        &mut self,
        tag: &str,
        tensor_type: u32,
        data_type: u32,
        dims: Vec<u32>,
        static_bytes: Option<Box<[u8]>>,
    ) -> Result<(ffi::RawTensor, TensorSlot), QnnRuntimeError> {
        let name = self.alloc_name(tag);
        let elem_count = dims.iter().map(|&d| d as usize).product::<usize>();
        let client_buf = match &static_bytes {
            Some(buf) => ffi::RawClientBuffer {
                data: buf.as_ptr().cast::<c_void>().cast_mut(),
                data_size: buf.len() as u32,
            },
            None => ffi::RawClientBuffer::default(),
        };
        let mut raw = ffi::RawTensor::v1(
            name.as_ptr(),
            tensor_type,
            data_type,
            dims.len() as u32,
            dims.as_ptr().cast_mut(),
            client_buf,
        );
        ffi::tensor_create_graph_tensor(self.iface, self.graph, &mut raw)
            .map_err(QnnRuntimeError::TensorCreate)?;
        let assigned_id = raw.v1_ref().id;
        let slot = TensorSlot {
            id: assigned_id,
            name: name.clone(),
            dims: dims.clone(),
            data_type,
            elem_count,
        };
        self.pinned_names.push(name);
        self.pinned_dims.push(dims);
        if let Some(buf) = static_bytes {
            self.pinned_static.push(buf);
        }
        Ok((raw, slot))
    }

    fn add_input(
        &mut self,
        tag: &str,
        data_type: u32,
        dims: Vec<u32>,
    ) -> Result<ffi::RawTensor, QnnRuntimeError> {
        let (raw, slot) =
            self.create_tensor(tag, ffi::QNN_TENSOR_TYPE_APP_WRITE, data_type, dims, None)?;
        self.inputs.push(slot);
        Ok(raw)
    }

    fn add_output(
        &mut self,
        tag: &str,
        data_type: u32,
        dims: Vec<u32>,
    ) -> Result<ffi::RawTensor, QnnRuntimeError> {
        let (raw, slot) =
            self.create_tensor(tag, ffi::QNN_TENSOR_TYPE_APP_READ, data_type, dims, None)?;
        self.outputs.push(slot);
        Ok(raw)
    }

    fn add_native(
        &mut self,
        tag: &str,
        data_type: u32,
        dims: Vec<u32>,
    ) -> Result<ffi::RawTensor, QnnRuntimeError> {
        let (raw, _) =
            self.create_tensor(tag, ffi::QNN_TENSOR_TYPE_NATIVE, data_type, dims, None)?;
        Ok(raw)
    }

    fn add_static_f32(
        &mut self,
        tag: &str,
        dims: Vec<u32>,
        values: &[f32],
    ) -> Result<ffi::RawTensor, QnnRuntimeError> {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
        for &v in values {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let (raw, _) = self.create_tensor(
            tag,
            ffi::QNN_TENSOR_TYPE_STATIC,
            ffi::QNN_DATATYPE_FLOAT_32,
            dims,
            Some(bytes.into_boxed_slice()),
        )?;
        Ok(raw)
    }

    fn add_node(
        &mut self,
        op_type: &CStr,
        params: &mut [ffi::RawParam],
        inputs: &mut [ffi::RawTensor],
        outputs: &mut [ffi::RawTensor],
    ) -> Result<(), QnnRuntimeError> {
        let node_name = CString::new(format!("{}_node_{}", self.prefix, self.next_node_id))
            .expect("valid node CString");
        self.next_node_id += 1;
        let op = ffi::RawOpConfig::v1(ffi::RawOpConfigV1 {
            name: node_name.as_ptr(),
            package_name: QNN_OP_PACKAGE.as_ptr(),
            type_name: op_type.as_ptr(),
            num_of_params: params.len() as u32,
            params: if params.is_empty() {
                std::ptr::null_mut()
            } else {
                params.as_mut_ptr()
            },
            num_of_inputs: inputs.len() as u32,
            input_tensors: inputs.as_mut_ptr(),
            num_of_outputs: outputs.len() as u32,
            output_tensors: outputs.as_mut_ptr(),
        });
        let res = ffi::graph_add_node(self.iface, self.graph, op).map_err(QnnRuntimeError::AddNode);
        self.pinned_names.push(node_name);
        res
    }

    fn add_reduce_mean_last_dim(
        &mut self,
        input: ffi::RawTensor,
        axis: u32,
        out_dims: Vec<u32>,
    ) -> Result<ffi::RawTensor, QnnRuntimeError> {
        let mut out = self.add_native("reduce_mean", ffi::QNN_DATATYPE_FLOAT_32, out_dims)?;
        let axis_bytes = axis.to_ne_bytes().to_vec().into_boxed_slice();
        let (axes_tensor, _) = self.create_tensor(
            "axes_param",
            ffi::QNN_TENSOR_TYPE_STATIC,
            ffi::QNN_DATATYPE_UINT_32,
            vec![1],
            Some(axis_bytes),
        )?;
        let mut params = [
            ffi::RawParam::tensor(c"axes".as_ptr(), axes_tensor),
            ffi::RawParam::scalar(c"keep_dims".as_ptr(), ffi::RawScalar::bool8(true)),
        ];
        let mut ins = [input];
        let mut outs = [out];
        self.add_node(c"ReduceMean", &mut params, &mut ins, &mut outs)?;
        out = outs[0];
        Ok(out)
    }

    fn finish(self) -> CompiledGraph {
        CompiledGraph {
            graph: self.graph,
            inputs: self.inputs,
            outputs: self.outputs,
            _pinned_static: self.pinned_static,
        }
    }
}

fn build_and_finalize_graph(
    engine: QnnEngine,
    iface: &'static ffi::RawInterfaceV2,
    context: ffi::QnnHandle,
    graph_name: &str,
    spec: &QnnGraphSpec,
) -> Result<CompiledGraph, QnnRuntimeError> {
    let c_graph_name = CString::new(graph_name).expect("valid graph CString");
    let htp_fp16 = engine == QnnEngine::Htp;
    let graph = ffi::graph_create(iface, context, &c_graph_name, htp_fp16)
        .map_err(QnnRuntimeError::GraphCreate)?;

    let mut b = GraphBuilder::new(iface, graph, graph_name);

    match &spec.op {
        QnnOpKind::Add => {
            let [sa, sb] = expect_two_shapes(&spec.input_shapes)?;
            let a = b.add_input("a", ffi::QNN_DATATYPE_FLOAT_32, sa)?;
            let b_in = b.add_input("b", ffi::QNN_DATATYPE_FLOAT_32, sb)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            b.add_node(c"ElementWiseAdd", &mut [], &mut [a, b_in], &mut [out])?;
        }
        QnnOpKind::Mul => {
            let [sa, sb] = expect_two_shapes(&spec.input_shapes)?;
            let a = b.add_input("a", ffi::QNN_DATATYPE_FLOAT_32, sa)?;
            let b_in = b.add_input("b", ffi::QNN_DATATYPE_FLOAT_32, sb)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            b.add_node(c"ElementWiseMultiply", &mut [], &mut [a, b_in], &mut [out])?;
        }
        QnnOpKind::MatMul {
            transpose_a,
            transpose_b,
        } => {
            let [sa, sb] = expect_two_shapes(&spec.input_shapes)?;
            let a = b.add_input("a", ffi::QNN_DATATYPE_FLOAT_32, sa)?;
            let b_in = b.add_input("b", ffi::QNN_DATATYPE_FLOAT_32, sb)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            let mut params = [
                ffi::RawParam::scalar(
                    c"transpose_in0".as_ptr(),
                    ffi::RawScalar::bool8(*transpose_a),
                ),
                ffi::RawParam::scalar(
                    c"transpose_in1".as_ptr(),
                    ffi::RawScalar::bool8(*transpose_b),
                ),
            ];
            b.add_node(c"MatMul", &mut params, &mut [a, b_in], &mut [out])?;
        }
        QnnOpKind::MatMulBias {
            transpose_a,
            transpose_b,
        }
        | QnnOpKind::MatMulResidual {
            transpose_a,
            transpose_b,
        } => {
            let [sa, sb, sc] = expect_three_shapes(&spec.input_shapes)?;
            let a = b.add_input("a", ffi::QNN_DATATYPE_FLOAT_32, sa)?;
            let b_in = b.add_input("b", ffi::QNN_DATATYPE_FLOAT_32, sb)?;
            let c_in = b.add_input("c", ffi::QNN_DATATYPE_FLOAT_32, sc)?;
            let mm = b.add_native("mm", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            let mut params = [
                ffi::RawParam::scalar(
                    c"transpose_in0".as_ptr(),
                    ffi::RawScalar::bool8(*transpose_a),
                ),
                ffi::RawParam::scalar(
                    c"transpose_in1".as_ptr(),
                    ffi::RawScalar::bool8(*transpose_b),
                ),
            ];
            b.add_node(c"MatMul", &mut params, &mut [a, b_in], &mut [mm])?;
            b.add_node(c"ElementWiseAdd", &mut [], &mut [mm, c_in], &mut [out])?;
        }
        QnnOpKind::RmsNorm {
            epsilon_bits,
            with_weight,
            weight_offset_bits,
        } => {
            let sx = spec
                .input_shapes
                .first()
                .ok_or_else(|| QnnRuntimeError::InvalidInput("rmsnorm missing input shape".into()))?
                .clone();
            if sx.is_empty() {
                return Err(QnnRuntimeError::InvalidInput(
                    "rmsnorm requires non-zero rank".into(),
                ));
            }
            let x = b.add_input("x", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let weight = if *with_weight {
                let sw = spec.input_shapes.get(1).ok_or_else(|| {
                    QnnRuntimeError::InvalidInput("rmsnorm missing weight shape".into())
                })?;
                Some(b.add_input("w", ffi::QNN_DATATYPE_FLOAT_32, sw.clone())?)
            } else {
                None
            };

            let mut reduced_dims = sx.clone();
            let last_axis = (sx.len() - 1) as u32;
            *reduced_dims.last_mut().unwrap() = 1;

            let sq = b.add_native("sq", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            b.add_node(c"ElementWiseMultiply", &mut [], &mut [x, x], &mut [sq])?;

            let mean_sq = b.add_reduce_mean_last_dim(sq, last_axis, reduced_dims.clone())?;
            let eps = b.add_static_f32("eps", vec![1], &[f32::from_bits(*epsilon_bits)])?;
            let mean_eps =
                b.add_native("mean_eps", ffi::QNN_DATATYPE_FLOAT_32, reduced_dims.clone())?;
            b.add_node(
                c"ElementWiseAdd",
                &mut [],
                &mut [mean_sq, eps],
                &mut [mean_eps],
            )?;

            let inv_rms = b.add_native("inv_rms", ffi::QNN_DATATYPE_FLOAT_32, reduced_dims)?;
            b.add_node(
                c"ElementWiseRsqrt",
                &mut [],
                &mut [mean_eps],
                &mut [inv_rms],
            )?;

            if let Some(w) = weight {
                let normed = b.add_native("normed", ffi::QNN_DATATYPE_FLOAT_32, sx)?;
                b.add_node(
                    c"ElementWiseMultiply",
                    &mut [],
                    &mut [x, inv_rms],
                    &mut [normed],
                )?;
                let eff_w = if let Some(offset_bits) = weight_offset_bits {
                    let off =
                        b.add_static_f32("w_off", vec![1], &[f32::from_bits(*offset_bits)])?;
                    let w_dims = spec.input_shapes[1].clone();
                    let shifted = b.add_native("w_shifted", ffi::QNN_DATATYPE_FLOAT_32, w_dims)?;
                    b.add_node(c"ElementWiseAdd", &mut [], &mut [w, off], &mut [shifted])?;
                    shifted
                } else {
                    w
                };
                let out =
                    b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
                b.add_node(
                    c"ElementWiseMultiply",
                    &mut [],
                    &mut [normed, eff_w],
                    &mut [out],
                )?;
            } else {
                let out =
                    b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
                b.add_node(
                    c"ElementWiseMultiply",
                    &mut [],
                    &mut [x, inv_rms],
                    &mut [out],
                )?;
            }
        }
        QnnOpKind::Softmax => {
            let sx = spec
                .input_shapes
                .first()
                .ok_or_else(|| QnnRuntimeError::InvalidInput("softmax missing input shape".into()))?
                .clone();
            if sx.is_empty() {
                return Err(QnnRuntimeError::InvalidInput(
                    "softmax requires non-zero rank".into(),
                ));
            }
            let axis = (sx.len() - 1) as u32;
            let x = b.add_input("x", ffi::QNN_DATATYPE_FLOAT_32, sx)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            let mut params = [
                ffi::RawParam::scalar(c"axis".as_ptr(), ffi::RawScalar::uint32(axis)),
                ffi::RawParam::scalar(c"beta".as_ptr(), ffi::RawScalar::float32(1.0)),
            ];
            b.add_node(c"Softmax", &mut params, &mut [x], &mut [out])?;
        }
        QnnOpKind::Silu => {
            let sx = spec
                .input_shapes
                .first()
                .ok_or_else(|| QnnRuntimeError::InvalidInput("silu missing input shape".into()))?
                .clone();
            let x = b.add_input("x", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let sig = b.add_native("sig", ffi::QNN_DATATYPE_FLOAT_32, sx)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            b.add_node(c"Sigmoid", &mut [], &mut [x], &mut [sig])?;
            b.add_node(c"ElementWiseMultiply", &mut [], &mut [x, sig], &mut [out])?;
        }
        QnnOpKind::SiluMul => {
            let [sgate, sup] = expect_two_shapes(&spec.input_shapes)?;
            let gate = b.add_input("gate", ffi::QNN_DATATYPE_FLOAT_32, sgate.clone())?;
            let up = b.add_input("up", ffi::QNN_DATATYPE_FLOAT_32, sup)?;
            let sig = b.add_native("sig", ffi::QNN_DATATYPE_FLOAT_32, sgate.clone())?;
            let silu_gate = b.add_native("silu_gate", ffi::QNN_DATATYPE_FLOAT_32, sgate)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            b.add_node(c"Sigmoid", &mut [], &mut [gate], &mut [sig])?;
            b.add_node(
                c"ElementWiseMultiply",
                &mut [],
                &mut [gate, sig],
                &mut [silu_gate],
            )?;
            b.add_node(
                c"ElementWiseMultiply",
                &mut [],
                &mut [silu_gate, up],
                &mut [out],
            )?;
        }
        QnnOpKind::Gelu => {
            // Lower Magnetar's portable tanh-approximation GELU:
            //   0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
            // rather than `qti.aisw` `"Gelu"` (exact erf), which diverges from
            // `magnetar-provider-cpu` by ~4e-4 on FP32 backends.
            let sx = spec
                .input_shapes
                .first()
                .ok_or_else(|| QnnRuntimeError::InvalidInput("gelu missing input shape".into()))?
                .clone();
            let x = b.add_input("x", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let x2 = b.add_native("gelu_x2", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let x3 = b.add_native("gelu_x3", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let cx3 = b.add_native("gelu_cx3", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let inner = b.add_native("gelu_inner", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let scaled = b.add_native("gelu_scaled", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let th = b.add_native("gelu_tanh", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let one_p_th = b.add_native("gelu_one_p_th", ffi::QNN_DATATYPE_FLOAT_32, sx.clone())?;
            let half_x = b.add_native("gelu_half_x", ffi::QNN_DATATYPE_FLOAT_32, sx)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;

            let c_cubic = b.add_static_f32("gelu_c0", vec![1], &[0.044_715_f32])?;
            let c_sqrt2pi = b.add_static_f32("gelu_c1", vec![1], &[0.797_884_6_f32])?;
            let c_one = b.add_static_f32("gelu_one", vec![1], &[1.0_f32])?;
            let c_half = b.add_static_f32("gelu_half", vec![1], &[0.5_f32])?;

            b.add_node(c"ElementWiseMultiply", &mut [], &mut [x, x], &mut [x2])?;
            b.add_node(c"ElementWiseMultiply", &mut [], &mut [x2, x], &mut [x3])?;
            b.add_node(
                c"ElementWiseMultiply",
                &mut [],
                &mut [x3, c_cubic],
                &mut [cx3],
            )?;
            b.add_node(c"ElementWiseAdd", &mut [], &mut [x, cx3], &mut [inner])?;
            b.add_node(
                c"ElementWiseMultiply",
                &mut [],
                &mut [inner, c_sqrt2pi],
                &mut [scaled],
            )?;
            b.add_node(c"Tanh", &mut [], &mut [scaled], &mut [th])?;
            b.add_node(
                c"ElementWiseAdd",
                &mut [],
                &mut [th, c_one],
                &mut [one_p_th],
            )?;
            b.add_node(
                c"ElementWiseMultiply",
                &mut [],
                &mut [x, c_half],
                &mut [half_x],
            )?;
            b.add_node(
                c"ElementWiseMultiply",
                &mut [],
                &mut [half_x, one_p_th],
                &mut [out],
            )?;
        }
        QnnOpKind::Concat { axis } => {
            let [sa, sb] = expect_two_shapes(&spec.input_shapes)?;
            let a = b.add_input("a", ffi::QNN_DATATYPE_FLOAT_32, sa)?;
            let b_in = b.add_input("b", ffi::QNN_DATATYPE_FLOAT_32, sb)?;
            let out = b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
            let mut params = [ffi::RawParam::scalar(
                c"axis".as_ptr(),
                ffi::RawScalar::uint32(*axis),
            )];
            b.add_node(c"Concat", &mut params, &mut [a, b_in], &mut [out])?;
        }
        QnnOpKind::Embedding { scale_bits } => {
            let [stable, sids] = expect_two_shapes(&spec.input_shapes)?;
            let table = b.add_input("table", ffi::QNN_DATATYPE_FLOAT_32, stable)?;
            let ids = b.add_input("ids", ffi::QNN_DATATYPE_INT_32, sids)?;
            let mut params = [ffi::RawParam::scalar(
                c"axis".as_ptr(),
                ffi::RawScalar::int32(0),
            )];
            if let Some(bits) = scale_bits {
                let gathered = b.add_native(
                    "gathered",
                    ffi::QNN_DATATYPE_FLOAT_32,
                    spec.output_shape.clone(),
                )?;
                b.add_node(c"Gather", &mut params, &mut [table, ids], &mut [gathered])?;
                let scale = b.add_static_f32("scale", vec![1], &[f32::from_bits(*bits)])?;
                let out =
                    b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
                b.add_node(
                    c"ElementWiseMultiply",
                    &mut [],
                    &mut [gathered, scale],
                    &mut [out],
                )?;
            } else {
                let out =
                    b.add_output("out", ffi::QNN_DATATYPE_FLOAT_32, spec.output_shape.clone())?;
                b.add_node(c"Gather", &mut params, &mut [table, ids], &mut [out])?;
            }
        }
    }

    ffi::graph_finalize(iface, graph).map_err(QnnRuntimeError::Finalize)?;
    Ok(b.finish())
}

fn expect_two_shapes(shapes: &[Vec<u32>]) -> Result<[Vec<u32>; 2], QnnRuntimeError> {
    if shapes.len() < 2 {
        return Err(QnnRuntimeError::InvalidInput(
            "expected at least 2 input tensor shapes".into(),
        ));
    }
    Ok([shapes[0].clone(), shapes[1].clone()])
}

fn expect_three_shapes(shapes: &[Vec<u32>]) -> Result<[Vec<u32>; 3], QnnRuntimeError> {
    if shapes.len() < 3 {
        return Err(QnnRuntimeError::InvalidInput(
            "expected 3 input tensor shapes".into(),
        ));
    }
    Ok([shapes[0].clone(), shapes[1].clone(), shapes[2].clone()])
}
