//! The only `unsafe` QNN C ABI surface in this crate (outside `libloading`
//! in `sdk.rs`).
//!
//! # Verification status
//!
//! Struct layouts, field offsets, enum values, and function-table slots were
//! verified against Qualcomm AI Runtime (QAIRT) `v2.53.0.261127142438` headers
//! (`QnnCommon.h`, `QnnTypes.h`, `QnnInterface.h`, `QnnBackend.h`,
//! `QnnContext.h`, `QnnDevice.h`, `QnnGraph.h`, `QnnTensor.h`, `QnnProperty.h`,
//! `QnnError.h`, `QnnOpDef.h`, `HTP/QnnHtpCommon.h`, `HTP/QnnHtpDevice.h`,
//! `HTP/QnnHtpDeviceConfigShared.h`, `HTP/QnnHtpGraph.h`) using Android NDK
//! `aarch64-linux-android34-clang++`, and are guarded on 64-bit targets by
//! compile/unit layout assertions below. No Qualcomm headers or binaries are
//! shipped in this repository.

use std::ffi::{CStr, c_char, c_void};

// ---------------------------------------------------------------------------
// Primitive QNN types and constants
// ---------------------------------------------------------------------------

pub type QnnErrorHandle = u64;
pub type QnnHandle = *mut c_void;

pub const QNN_SUCCESS: u64 = 0;

pub const QNN_COMMON_ERROR_NOT_SUPPORTED: u32 = 1000;

/// Extracts the 16-bit QNN error code from a 64-bit `Qnn_ErrorHandle_t`
/// (`QNN_GET_ERROR_CODE` in `QnnCommon.h`).
pub const fn qnn_error_code(handle: QnnErrorHandle) -> u32 {
    (handle & 0xFFFF) as u32
}

// `Qnn_DataType_t` (`QnnTypes.h`)
pub const QNN_DATATYPE_INT_32: u32 = 0x0032;
pub const QNN_DATATYPE_UINT_32: u32 = 0x0132;
pub const QNN_DATATYPE_FLOAT_32: u32 = 0x0232;
pub const QNN_DATATYPE_BOOL_8: u32 = 0x0508;
#[allow(dead_code)]
pub const QNN_DATATYPE_UNDEFINED: u32 = 0x7FFF_FFFF;

// `Qnn_Precision_t` (`QnnTypes.h`)
pub const QNN_PRECISION_FLOAT16: u32 = 1;

// `Qnn_TensorType_t` (`QnnTypes.h`)
pub const QNN_TENSOR_TYPE_APP_WRITE: u32 = 0;
pub const QNN_TENSOR_TYPE_APP_READ: u32 = 1;
pub const QNN_TENSOR_TYPE_NATIVE: u32 = 3;
pub const QNN_TENSOR_TYPE_STATIC: u32 = 4;

// `Qnn_ParamType_t` (`QnnTypes.h`)
pub const QNN_PARAMTYPE_SCALAR: u32 = 0;
pub const QNN_PARAMTYPE_TENSOR: u32 = 1;

// `Qnn_Definition_t` (`QnnTypes.h`)
#[allow(dead_code)]
pub const QNN_DEFINITION_IMPL_GENERATED: u32 = 0;
#[allow(dead_code)]
pub const QNN_DEFINITION_DEFINED: u32 = 1;
pub const QNN_DEFINITION_UNDEFINED: u32 = 0x7FFF_FFFF;

// `Qnn_QuantizationEncoding_t` (`QnnTypes.h`)
pub const QNN_QUANTIZATION_ENCODING_UNDEFINED: u32 = 0x7FFF_FFFF;

// `Qnn_TensorDataFormat_t` (`QnnTypes.h`)
pub const QNN_TENSOR_DATA_FORMAT_DENSE: u32 = 0;

// `Qnn_TensorMemType_t` (`QnnTypes.h`)
pub const QNN_TENSORMEMTYPE_RAW: u32 = 0;

// `Qnn_TensorVersion_t` / `Qnn_OpConfigVersion_t` (`QnnTypes.h`)
pub const QNN_TENSOR_VERSION_1: u32 = 1;
pub const QNN_OPCONFIG_VERSION_1: u32 = 1;
pub const QNN_SPARSE_LAYOUT_UNDEFINED: u32 = 0x7FFF_FFFF;

// `QnnGraph_ConfigOption_t` (`QnnGraph.h`)
pub const QNN_GRAPH_CONFIG_OPTION_CUSTOM: u32 = 0;
#[allow(dead_code)]
pub const QNN_GRAPH_CONFIG_OPTION_UNDEFINED: u32 = 0x7FFF_FFFF;

// `QnnHtpGraph_ConfigOption_t` (`HTP/QnnHtpGraph.h`)
pub const QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION: u32 = 2;

// `QnnHtpDevice_DeviceType_t` (`HTP/QnnHtpDevice.h`)
pub const QNN_HTP_DEVICE_TYPE_ON_CHIP: u32 = 0;

// `QnnProperty_Key_t` (`QnnProperty.h`)
pub const QNN_PROPERTY_GROUP_CORE: u32 = 1;
pub const QNN_PROPERTY_GROUP_BACKEND: u32 = QNN_PROPERTY_GROUP_CORE + 100;
pub const QNN_PROPERTY_BACKEND_SUPPORT_COMPOSITION: u32 = QNN_PROPERTY_GROUP_BACKEND + 6;
pub const QNN_PROPERTY_GROUP_CONTEXT: u32 = QNN_PROPERTY_GROUP_CORE + 200;
pub const QNN_PROPERTY_CONTEXT_SUPPORT_CACHING: u32 = QNN_PROPERTY_GROUP_CONTEXT + 1;
pub const QNN_PROPERTY_GROUP_GRAPH: u32 = QNN_PROPERTY_GROUP_CORE + 300;
pub const QNN_PROPERTY_GRAPH_SUPPORT_ONLINE_PREPARE: u32 = QNN_PROPERTY_GROUP_GRAPH + 21;
pub const QNN_PROPERTY_GROUP_DEVICE: u32 = QNN_PROPERTY_GROUP_CORE + 1500;

// ---------------------------------------------------------------------------
// Version & Interface structs (`QnnTypes.h`, `QnnInterface.h`)
// ---------------------------------------------------------------------------

/// `Qnn_Version_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

/// `Qnn_ApiVersion_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawApiVersion {
    pub core_api_version: RawVersion,
    pub backend_api_version: RawVersion,
}

/// Prefix of `QnnInterface_t`, up to (excluding) the implementation union.
#[repr(C)]
pub struct RawInterfaceHeader {
    pub backend_id: u32,
    pub provider_name: *const c_char,
    pub api_version: RawApiVersion,
}

// Component function pointer types from `QnnInterface.h` (lines 101-570).
pub type PropertyHasCapabilityFn = unsafe extern "C" fn(key: u32) -> QnnErrorHandle;
pub type BackendCreateFn = unsafe extern "C" fn(
    logger: QnnHandle,
    config: *const *const c_void,
    backend: *mut QnnHandle,
) -> QnnErrorHandle;
pub type BackendFreeFn = unsafe extern "C" fn(backend: QnnHandle) -> QnnErrorHandle;
pub type BackendValidateOpConfigFn =
    unsafe extern "C" fn(backend: QnnHandle, op_config: RawOpConfig) -> QnnErrorHandle;
pub type ContextCreateFn = unsafe extern "C" fn(
    backend: QnnHandle,
    device: QnnHandle,
    config: *const *const c_void,
    context: *mut QnnHandle,
) -> QnnErrorHandle;
pub type ContextGetBinarySizeFn =
    unsafe extern "C" fn(context: QnnHandle, binary_buffer_size: *mut u64) -> QnnErrorHandle;
pub type ContextGetBinaryFn = unsafe extern "C" fn(
    context: QnnHandle,
    binary_buffer: *mut c_void,
    binary_buffer_size: u64,
    written_buffer_size: *mut u64,
) -> QnnErrorHandle;
pub type ContextCreateFromBinaryFn = unsafe extern "C" fn(
    backend: QnnHandle,
    device: QnnHandle,
    config: *const *const c_void,
    binary_buffer: *const c_void,
    binary_buffer_size: u64,
    context: *mut QnnHandle,
    profile: QnnHandle,
) -> QnnErrorHandle;
pub type ContextFreeFn =
    unsafe extern "C" fn(context: QnnHandle, profile: QnnHandle) -> QnnErrorHandle;
pub type GraphCreateFn = unsafe extern "C" fn(
    context: QnnHandle,
    graph_name: *const c_char,
    config: *const *const RawGraphConfig,
    graph: *mut QnnHandle,
) -> QnnErrorHandle;
pub type GraphAddNodeFn =
    unsafe extern "C" fn(graph: QnnHandle, op_config: RawOpConfig) -> QnnErrorHandle;
pub type GraphFinalizeFn =
    unsafe extern "C" fn(graph: QnnHandle, profile: QnnHandle, signal: QnnHandle) -> QnnErrorHandle;
pub type GraphRetrieveFn = unsafe extern "C" fn(
    context: QnnHandle,
    graph_name: *const c_char,
    graph: *mut QnnHandle,
) -> QnnErrorHandle;
pub type GraphExecuteFn = unsafe extern "C" fn(
    graph: QnnHandle,
    inputs: *const RawTensor,
    num_inputs: u32,
    outputs: *mut RawTensor,
    num_outputs: u32,
    profile: QnnHandle,
    signal: QnnHandle,
) -> QnnErrorHandle;
pub type TensorCreateGraphTensorFn =
    unsafe extern "C" fn(graph: QnnHandle, tensor: *mut RawTensor) -> QnnErrorHandle;
pub type DeviceGetPlatformInfoFn = unsafe extern "C" fn(
    logger: QnnHandle,
    platform_info: *mut *const RawDevicePlatformInfo,
) -> QnnErrorHandle;
pub type DeviceFreePlatformInfoFn = unsafe extern "C" fn(
    logger: QnnHandle,
    platform_info: *const RawDevicePlatformInfo,
) -> QnnErrorHandle;
pub type DeviceCreateFn = unsafe extern "C" fn(
    logger: QnnHandle,
    config: *const *const c_void,
    device: *mut QnnHandle,
) -> QnnErrorHandle;
pub type DeviceFreeFn = unsafe extern "C" fn(device: QnnHandle) -> QnnErrorHandle;
pub type ErrorGetMessageFn = unsafe extern "C" fn(
    error_handle: QnnErrorHandle,
    error_message: *mut *const c_char,
) -> QnnErrorHandle;

/// First 51 function pointer slots of `QNN_INTERFACE_VER_TYPE` (`QnnInterface.h`
/// lines 578-640: `propertyHasCapability` through `errorFreeVerboseMessage`).
///
/// Total size: 51 * 8 = 408 bytes, fitting within `tests/fake_sdk.rs`'s
/// 512-byte zeroed `impl` table.
#[repr(C)]
pub struct RawInterfaceV2 {
    pub property_has_capability: Option<PropertyHasCapabilityFn>,
    pub backend_create: Option<BackendCreateFn>,
    pub backend_set_config: *const c_void,
    pub backend_get_api_version: *const c_void,
    pub backend_get_build_id: *const c_void,
    pub backend_register_op_package: *const c_void,
    pub backend_get_supported_operations: *const c_void,
    pub backend_validate_op_config: Option<BackendValidateOpConfigFn>,
    pub backend_free: Option<BackendFreeFn>,

    pub context_create: Option<ContextCreateFn>,
    pub context_set_config: *const c_void,
    pub context_get_binary_size: Option<ContextGetBinarySizeFn>,
    pub context_get_binary: Option<ContextGetBinaryFn>,
    pub context_create_from_binary: Option<ContextCreateFromBinaryFn>,
    pub context_free: Option<ContextFreeFn>,

    pub graph_create: Option<GraphCreateFn>,
    pub graph_create_subgraph: *const c_void,
    pub graph_set_config: *const c_void,
    pub graph_add_node: Option<GraphAddNodeFn>,
    pub graph_finalize: Option<GraphFinalizeFn>,
    pub graph_retrieve: Option<GraphRetrieveFn>,
    pub graph_execute: Option<GraphExecuteFn>,
    pub graph_execute_async: *const c_void,

    pub tensor_create_context_tensor: *const c_void,
    pub tensor_create_graph_tensor: Option<TensorCreateGraphTensorFn>,

    pub log_create: *const c_void,
    pub log_set_log_level: *const c_void,
    pub log_free: *const c_void,

    pub profile_create: *const c_void,
    pub profile_set_config: *const c_void,
    pub profile_get_events: *const c_void,
    pub profile_get_sub_events: *const c_void,
    pub profile_get_event_data: *const c_void,
    pub profile_get_extended_event_data: *const c_void,
    pub profile_free: *const c_void,

    pub mem_register: *const c_void,
    pub mem_de_register: *const c_void,

    pub device_get_platform_info: Option<DeviceGetPlatformInfoFn>,
    pub device_free_platform_info: Option<DeviceFreePlatformInfoFn>,
    pub device_get_infrastructure: *const c_void,
    pub device_create: Option<DeviceCreateFn>,
    pub device_set_config: *const c_void,
    pub device_get_info: *const c_void,
    pub device_free: Option<DeviceFreeFn>,

    pub signal_create: *const c_void,
    pub signal_set_config: *const c_void,
    pub signal_trigger: *const c_void,
    pub signal_free: *const c_void,

    pub error_get_message: Option<ErrorGetMessageFn>,
    pub error_get_verbose_message: *const c_void,
    pub error_free_verbose_message: *const c_void,
}

// SAFETY: `RawInterfaceV2` is a static table of C function pointers owned by
// a loaded, never-unloaded QNN backend library. QNN backend interfaces are
// designed to be shared across threads (`QnnBackend_create` is documented
// thread-safe).
unsafe impl Send for RawInterfaceV2 {}
unsafe impl Sync for RawInterfaceV2 {}

impl RawInterfaceV2 {
    /// Whether the loaded backend exports all core execution entry points
    /// required to create a backend, compose a graph, finalize it, and execute
    /// it. A fake discovery-only library (`tests/fake_sdk.rs`) leaves these
    /// slots `NULL` and returns `false`.
    pub fn has_execution_surface(&self) -> bool {
        self.backend_create.is_some()
            && self.backend_free.is_some()
            && self.context_create.is_some()
            && self.context_free.is_some()
            && self.graph_create.is_some()
            && self.graph_add_node.is_some()
            && self.graph_finalize.is_some()
            && self.graph_execute.is_some()
            && self.tensor_create_graph_tensor.is_some()
    }
}

/// Prefix of `QnnInterface_t` including the first 51 function slots.
#[repr(C)]
pub struct RawInterface {
    pub header: RawInterfaceHeader,
    pub v2: RawInterfaceV2,
}

// ---------------------------------------------------------------------------
// Tensor, Param, OpConfig, GraphConfig, and DevicePlatformInfo structs
// ---------------------------------------------------------------------------

/// `Qnn_Scalar_t` (`QnnTypes.h`, 16 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub union RawScalarValue {
    pub float_value: f32,
    pub double_value: f64,
    pub uint64_value: u64,
    pub int64_value: i64,
    pub uint32_value: u32,
    pub int32_value: i32,
    pub uint16_value: u16,
    pub int16_value: i16,
    pub uint8_value: u8,
    pub int8_value: i8,
    pub bool8_value: u8,
    pub string_value: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawScalar {
    pub data_type: u32,
    pub value: RawScalarValue,
}

impl RawScalar {
    pub fn float32(v: f32) -> Self {
        Self {
            data_type: QNN_DATATYPE_FLOAT_32,
            value: RawScalarValue { float_value: v },
        }
    }

    pub fn uint32(v: u32) -> Self {
        Self {
            data_type: QNN_DATATYPE_UINT_32,
            value: RawScalarValue { uint32_value: v },
        }
    }

    pub fn int32(v: i32) -> Self {
        Self {
            data_type: QNN_DATATYPE_INT_32,
            value: RawScalarValue { int32_value: v },
        }
    }

    pub fn bool8(v: bool) -> Self {
        Self {
            data_type: QNN_DATATYPE_BOOL_8,
            value: RawScalarValue {
                bool8_value: u8::from(v),
            },
        }
    }
}

/// `Qnn_QuantizeParams_t` (`QnnTypes.h`, 40 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawQuantizeParams {
    pub encoding_definition: u32,
    pub quantization_encoding: u32,
    pub payload: [u64; 4],
}

impl Default for RawQuantizeParams {
    fn default() -> Self {
        Self {
            encoding_definition: QNN_DEFINITION_UNDEFINED,
            quantization_encoding: QNN_QUANTIZATION_ENCODING_UNDEFINED,
            payload: [0; 4],
        }
    }
}

/// `Qnn_ClientBuffer_t` (`QnnTypes.h`, 16 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawClientBuffer {
    pub data: *mut c_void,
    pub data_size: u32,
}

impl Default for RawClientBuffer {
    fn default() -> Self {
        Self {
            data: std::ptr::null_mut(),
            data_size: 0,
        }
    }
}

/// `Qnn_SparseParams_t` (`QnnTypes.h`, 12 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawSparseParams {
    pub layout_type: u32,
    pub num_specified_elements: u32,
    pub num_sparse_dimensions: u32,
}

impl Default for RawSparseParams {
    fn default() -> Self {
        Self {
            layout_type: QNN_SPARSE_LAYOUT_UNDEFINED,
            num_specified_elements: 0,
            num_sparse_dimensions: 0,
        }
    }
}

/// `Qnn_TensorV1_t` (`QnnTypes.h`, 112 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawTensorV1 {
    pub id: u32,
    pub name: *const c_char,
    pub tensor_type: u32,
    pub data_format: u32,
    pub data_type: u32,
    pub quantize_params: RawQuantizeParams,
    pub rank: u32,
    pub dimensions: *mut u32,
    pub mem_type: u32,
    pub client_buf: RawClientBuffer,
}

/// `Qnn_TensorV2_t` (`QnnTypes.h`, 136 bytes on 64-bit). Kept in `RawTensor`'s
/// union so `size_of::<RawTensor>() == 144` matches C arrays of `Qnn_Tensor_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawTensorV2 {
    pub v1_prefix: RawTensorV1,
    pub is_dynamic_dimensions: *mut u8,
    pub sparse_params: RawSparseParams,
    pub is_produced: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RawTensorPayload {
    pub v1: RawTensorV1,
    pub v2: RawTensorV2,
}

/// `Qnn_Tensor_t` (`QnnTypes.h`, 144 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawTensor {
    pub version: u32,
    pub payload: RawTensorPayload,
}

impl RawTensor {
    pub fn v1(
        name: *const c_char,
        tensor_type: u32,
        data_type: u32,
        rank: u32,
        dimensions: *mut u32,
        client_buf: RawClientBuffer,
    ) -> Self {
        Self {
            version: QNN_TENSOR_VERSION_1,
            payload: RawTensorPayload {
                v1: RawTensorV1 {
                    id: 0,
                    name,
                    tensor_type,
                    data_format: QNN_TENSOR_DATA_FORMAT_DENSE,
                    data_type,
                    quantize_params: RawQuantizeParams::default(),
                    rank,
                    dimensions,
                    mem_type: QNN_TENSORMEMTYPE_RAW,
                    client_buf,
                },
            },
        }
    }

    pub fn v1_ref(&self) -> &RawTensorV1 {
        // SAFETY: we only construct `QNN_TENSOR_VERSION_1` tensors.
        unsafe { &self.payload.v1 }
    }

    pub fn v1_mut(&mut self) -> &mut RawTensorV1 {
        // SAFETY: we only construct `QNN_TENSOR_VERSION_1` tensors.
        unsafe { &mut self.payload.v1 }
    }
}

/// `Qnn_Param_t` (`QnnTypes.h`, 160 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub union RawParamPayload {
    pub scalar_param: RawScalar,
    pub tensor_param: RawTensor,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawParam {
    pub param_type: u32,
    pub name: *const c_char,
    pub payload: RawParamPayload,
}

impl RawParam {
    pub fn scalar(name: *const c_char, scalar: RawScalar) -> Self {
        Self {
            param_type: QNN_PARAMTYPE_SCALAR,
            name,
            payload: RawParamPayload {
                scalar_param: scalar,
            },
        }
    }

    pub fn tensor(name: *const c_char, tensor: RawTensor) -> Self {
        Self {
            param_type: QNN_PARAMTYPE_TENSOR,
            name,
            payload: RawParamPayload {
                tensor_param: tensor,
            },
        }
    }
}

/// `Qnn_OpConfigV1_t` (`QnnTypes.h`, 72 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawOpConfigV1 {
    pub name: *const c_char,
    pub package_name: *const c_char,
    pub type_name: *const c_char,
    pub num_of_params: u32,
    pub params: *mut RawParam,
    pub num_of_inputs: u32,
    pub input_tensors: *mut RawTensor,
    pub num_of_outputs: u32,
    pub output_tensors: *mut RawTensor,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RawOpConfigPayload {
    pub v1: RawOpConfigV1,
}

/// `Qnn_OpConfig_t` (`QnnTypes.h`, 80 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawOpConfig {
    pub version: u32,
    pub payload: RawOpConfigPayload,
}

impl RawOpConfig {
    pub fn v1(v1: RawOpConfigV1) -> Self {
        Self {
            version: QNN_OPCONFIG_VERSION_1,
            payload: RawOpConfigPayload { v1 },
        }
    }
}

/// `QnnGraph_Config_t` (`QnnGraph.h`, 16 bytes on 64-bit).
#[repr(C)]
pub struct RawGraphConfig {
    pub option: u32,
    pub custom_config: *mut c_void,
}

/// `QnnHtpGraph_CustomConfig_t` (`HTP/QnnHtpGraph.h`, 56 bytes on 64-bit).
#[repr(C)]
pub struct RawHtpGraphCustomConfig {
    pub option: u32,
    pub payload: [u64; 6],
}

impl RawHtpGraphCustomConfig {
    pub fn precision(precision: u32) -> Self {
        let mut payload = [0u64; 6];
        payload[0] = u64::from(precision);
        Self {
            option: QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION,
            payload,
        }
    }
}

/// `QnnHtpDevice_OnChipDeviceInfoExtension_t` (`HTP/QnnHtpDevice.h`, 24 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawHtpOnChipDeviceInfo {
    pub vtcm_size: usize,
    pub soc_model: u32,
    pub signed_pd_support: bool,
    pub dlbc_support: bool,
    pub arch: u32,
}

/// `QnnHtpDevice_DeviceInfoExtension_t` (`HTP/QnnHtpDevice.h`, 32 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawHtpDeviceInfoExtension {
    pub dev_type: u32,
    pub on_chip_device: RawHtpOnChipDeviceInfo,
}

/// `QnnDevice_HardwareDeviceInfoV1_t` + `QnnDevice_HardwareDeviceInfo_t` (`QnnDevice.h`, 40 bytes on 64-bit).
#[repr(C)]
pub struct RawHardwareDeviceInfoV1 {
    pub device_id: u32,
    pub device_type: u32,
    pub num_cores: u32,
    pub cores: *const c_void,
    pub device_info_extension: *const RawHtpDeviceInfoExtension,
}

#[repr(C)]
pub struct RawHardwareDeviceInfo {
    pub version: u32,
    pub v1: RawHardwareDeviceInfoV1,
}

/// `QnnDevice_PlatformInfoV1_t` + `QnnDevice_PlatformInfo_t` (`QnnDevice.h`, 24 bytes on 64-bit).
#[repr(C)]
pub struct RawDevicePlatformInfoV1 {
    pub num_hw_devices: u32,
    pub hw_devices: *const RawHardwareDeviceInfo,
}

#[repr(C)]
pub struct RawDevicePlatformInfo {
    pub version: u32,
    pub v1: RawDevicePlatformInfoV1,
}

// ---------------------------------------------------------------------------
// Interface discovery
// ---------------------------------------------------------------------------

/// `Qnn_ErrorHandle_t QnnInterface_getProviders(const QnnInterface_t*** providerList,
/// uint32_t* numProviders)`; `0` is `QNN_SUCCESS`.
pub type GetProvidersFn = unsafe extern "C" fn(*mut *const *const RawInterface, *mut u32) -> u64;

pub const GET_PROVIDERS_SYMBOL: &[u8] = b"QnnInterface_getProviders\0";

/// Upper bound on providers read from one library; a larger count is
/// treated as a malformed answer.
const MAX_PROVIDERS: u32 = 64;
const MAX_NAME_LEN: usize = 64;

/// A plain-data copy of what a backend library reported.
pub struct RawProvider {
    pub backend_id: u32,
    pub provider_name: String,
    pub api_version: RawApiVersion,
}

pub enum QueryError {
    /// The library returned a non-zero `Qnn_ErrorHandle_t`.
    Failed(u64),
    NoProviders,
    Malformed,
}

/// Calls `QnnInterface_getProviders` and returns both the plain-data metadata
/// and a `'static` reference to the backend's implementation vtable.
///
/// # Safety
///
/// `get_providers` must be the `QnnInterface_getProviders` entry point of a
/// loaded QNN backend library that is never unloaded (`NeverUnload`) and keeps
/// its static `QnnInterface_t` table valid for the lifetime of the process.
pub unsafe fn query_first_interface(
    get_providers: GetProvidersFn,
) -> Result<(RawProvider, &'static RawInterfaceV2), QueryError> {
    let mut list: *const *const RawInterface = std::ptr::null();
    let mut count: u32 = 0;
    // SAFETY: both out-pointers are valid for writes; the callee contract is
    // the one documented on this function.
    let status = unsafe { get_providers(&mut list, &mut count) };
    if status != QNN_SUCCESS {
        return Err(QueryError::Failed(status));
    }
    if count == 0 {
        return Err(QueryError::NoProviders);
    }
    if list.is_null() || count > MAX_PROVIDERS {
        return Err(QueryError::Malformed);
    }
    // SAFETY: `list` is non-null and the backend reports `count` entries
    // (bounded above); the array is static backend-owned memory.
    let first = unsafe { *list };
    if first.is_null() {
        return Err(QueryError::Malformed);
    }
    // SAFETY: `first` is a non-null `QnnInterface_t*` in static backend-owned
    // memory of a `NeverUnload` library.
    let iface = unsafe { &*first };
    let header = &iface.header;
    let provider_name = if header.provider_name.is_null() {
        String::new()
    } else {
        // SAFETY: a non-null `providerName` is a NUL-terminated C string.
        sanitize(unsafe { CStr::from_ptr(header.provider_name) }.to_bytes())
    };
    Ok((
        RawProvider {
            backend_id: header.backend_id,
            provider_name,
            api_version: header.api_version,
        },
        &iface.v2,
    ))
}

/// Keeps printable ASCII only and bounds the length, so a backend string can
/// never inject control characters or unbounded text into logs and Device
/// metadata.
fn sanitize(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take(MAX_NAME_LEN)
        .map(|&b| {
            if (0x20..0x7f).contains(&b) {
                b as char
            } else {
                '?'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Safe-to-call wrappers over `RawInterfaceV2` for `runtime.rs`
// ---------------------------------------------------------------------------

pub(crate) fn property_has_capability(iface: &RawInterfaceV2, key: u32) -> bool {
    let Some(f) = iface.property_has_capability else {
        return false;
    };
    // SAFETY: `iface` is valid and `QnnProperty_hasCapability` takes a value key.
    unsafe { f(key) == QNN_SUCCESS }
}

pub(crate) fn backend_create(iface: &RawInterfaceV2) -> Result<QnnHandle, u32> {
    let f = iface.backend_create.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut handle: QnnHandle = std::ptr::null_mut();
    // SAFETY: `logger = null`, `config = null`, `handle` is valid out-pointer.
    let status = unsafe { f(std::ptr::null_mut(), std::ptr::null(), &mut handle) };
    if status == QNN_SUCCESS && !handle.is_null() {
        Ok(handle)
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn backend_free(iface: &RawInterfaceV2, backend: QnnHandle) {
    if !backend.is_null()
        && let Some(f) = iface.backend_free
    {
        // SAFETY: `backend` was created by `backend_create` on this `iface`.
        let _ = unsafe { f(backend) };
    }
}

pub(crate) fn htp_platform_info(iface: &RawInterfaceV2) -> Option<(u32, u32, u64, u32, bool)> {
    let get = iface.device_get_platform_info?;
    let free = iface.device_free_platform_info?;
    let mut info_ptr: *const RawDevicePlatformInfo = std::ptr::null();
    // SAFETY: `logger = null`, `info_ptr` is valid out-pointer.
    if unsafe { get(std::ptr::null_mut(), &mut info_ptr) } != QNN_SUCCESS || info_ptr.is_null() {
        return None;
    }
    // SAFETY: `info_ptr` was populated by `QnnDevice_getPlatformInfo` and is
    // freed with `QnnDevice_freePlatformInfo` before returning.
    let parsed = unsafe {
        let info = &*info_ptr;
        if info.version == 1 && info.v1.num_hw_devices > 0 && !info.v1.hw_devices.is_null() {
            let hw = &*info.v1.hw_devices;
            let mut out = (0u32, 0u32, 0u64, hw.v1.num_cores, false);
            if !hw.v1.device_info_extension.is_null() {
                let ext = &*hw.v1.device_info_extension;
                if ext.dev_type == QNN_HTP_DEVICE_TYPE_ON_CHIP {
                    out = (
                        ext.on_chip_device.soc_model,
                        ext.on_chip_device.arch,
                        ext.on_chip_device.vtcm_size as u64,
                        hw.v1.num_cores,
                        ext.on_chip_device.signed_pd_support,
                    );
                }
            }
            Some(out)
        } else {
            None
        }
    };
    // SAFETY: `info_ptr` came from `QnnDevice_getPlatformInfo`.
    let _ = unsafe { free(std::ptr::null_mut(), info_ptr) };
    parsed
}

pub(crate) fn device_create_default(iface: &RawInterfaceV2) -> Result<Option<QnnHandle>, u32> {
    let Some(f) = iface.device_create else {
        return Ok(None);
    };
    let mut device: QnnHandle = std::ptr::null_mut();
    // SAFETY: `logger = null`, `config = null`, `device` is valid out-pointer.
    let status = unsafe { f(std::ptr::null_mut(), std::ptr::null(), &mut device) };
    if status == QNN_SUCCESS {
        return Ok((!device.is_null()).then_some(device));
    }
    let code = qnn_error_code(status);
    if code == QNN_COMMON_ERROR_NOT_SUPPORTED {
        Ok(None)
    } else {
        Err(code)
    }
}

pub(crate) fn device_free(iface: &RawInterfaceV2, device: QnnHandle) {
    if !device.is_null()
        && let Some(f) = iface.device_free
    {
        // SAFETY: `device` was created by `device_create_default`.
        let _ = unsafe { f(device) };
    }
}

pub(crate) fn context_create(
    iface: &RawInterfaceV2,
    backend: QnnHandle,
    device: QnnHandle,
) -> Result<QnnHandle, u32> {
    let f = iface.context_create.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut context: QnnHandle = std::ptr::null_mut();
    // SAFETY: `backend` (and optional `device`) are valid handles on `iface`.
    let status = unsafe { f(backend, device, std::ptr::null(), &mut context) };
    if status == QNN_SUCCESS && !context.is_null() {
        Ok(context)
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn context_free(iface: &RawInterfaceV2, context: QnnHandle) {
    if !context.is_null()
        && let Some(f) = iface.context_free
    {
        // SAFETY: `context` was created by `context_create` or `context_create_from_binary`.
        let _ = unsafe { f(context, std::ptr::null_mut()) };
    }
}

pub(crate) fn context_export_binary(
    iface: &RawInterfaceV2,
    context: QnnHandle,
) -> Result<Vec<u8>, u32> {
    let get_size = iface
        .context_get_binary_size
        .ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let get_binary = iface
        .context_get_binary
        .ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut size: u64 = 0;
    // SAFETY: `context` is valid and finalized; `size` is a valid out-pointer.
    let status = unsafe { get_size(context, &mut size) };
    if status != QNN_SUCCESS {
        return Err(qnn_error_code(status));
    }
    let byte_len = usize::try_from(size).map_err(|_| QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut buf = vec![0u8; byte_len];
    let mut written: u64 = 0;
    // SAFETY: `buf` has capacity `byte_len` and `written` is a valid out-pointer.
    let status = unsafe {
        get_binary(
            context,
            buf.as_mut_ptr().cast::<c_void>(),
            size,
            &mut written,
        )
    };
    if status != QNN_SUCCESS {
        return Err(qnn_error_code(status));
    }
    let actual = usize::try_from(written).unwrap_or(byte_len).min(buf.len());
    buf.truncate(actual);
    Ok(buf)
}

pub(crate) fn context_create_from_binary(
    iface: &RawInterfaceV2,
    backend: QnnHandle,
    device: QnnHandle,
    binary: &[u8],
) -> Result<QnnHandle, u32> {
    let f = iface
        .context_create_from_binary
        .ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut context: QnnHandle = std::ptr::null_mut();
    // SAFETY: `binary` is valid for `binary.len()` bytes during the synchronous call.
    let status = unsafe {
        f(
            backend,
            device,
            std::ptr::null(),
            binary.as_ptr().cast::<c_void>(),
            binary.len() as u64,
            &mut context,
            std::ptr::null_mut(),
        )
    };
    if status == QNN_SUCCESS && !context.is_null() {
        Ok(context)
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn graph_create(
    iface: &RawInterfaceV2,
    context: QnnHandle,
    name: &CStr,
    htp_fp16: bool,
) -> Result<QnnHandle, u32> {
    let f = iface.graph_create.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut graph: QnnHandle = std::ptr::null_mut();
    let status = if htp_fp16 {
        let mut htp_cfg = RawHtpGraphCustomConfig::precision(QNN_PRECISION_FLOAT16);
        let graph_cfg = RawGraphConfig {
            option: QNN_GRAPH_CONFIG_OPTION_CUSTOM,
            custom_config: (&raw mut htp_cfg).cast::<c_void>(),
        };
        let cfg_list: [*const RawGraphConfig; 2] = [&raw const graph_cfg, std::ptr::null()];
        // SAFETY: `cfg_list` and its pointed structs outlive `QnnGraph_create`.
        unsafe { f(context, name.as_ptr(), cfg_list.as_ptr(), &mut graph) }
    } else {
        // SAFETY: `context` and `name` are valid; `config` is NULL.
        unsafe { f(context, name.as_ptr(), std::ptr::null(), &mut graph) }
    };
    if status == QNN_SUCCESS && !graph.is_null() {
        Ok(graph)
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn graph_retrieve(
    iface: &RawInterfaceV2,
    context: QnnHandle,
    name: &CStr,
) -> Result<QnnHandle, u32> {
    let f = iface.graph_retrieve.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let mut graph: QnnHandle = std::ptr::null_mut();
    // SAFETY: `context` and `name` are valid; `graph` is valid out-pointer.
    let status = unsafe { f(context, name.as_ptr(), &mut graph) };
    if status == QNN_SUCCESS && !graph.is_null() {
        Ok(graph)
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn tensor_create_graph_tensor(
    iface: &RawInterfaceV2,
    graph: QnnHandle,
    tensor: &mut RawTensor,
) -> Result<(), u32> {
    let f = iface
        .tensor_create_graph_tensor
        .ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    // SAFETY: caller guarantees `tensor` fields (name, dims, static data) outlive this call.
    let status = unsafe { f(graph, tensor as *mut RawTensor) };
    if status == QNN_SUCCESS {
        Ok(())
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn graph_add_node(
    iface: &RawInterfaceV2,
    graph: QnnHandle,
    op_config: RawOpConfig,
) -> Result<(), u32> {
    let f = iface.graph_add_node.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    // SAFETY: caller guarantees all strings, params, and tensors inside `op_config`
    // remain alive for the duration of this call.
    let status = unsafe { f(graph, op_config) };
    if status == QNN_SUCCESS {
        Ok(())
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn graph_finalize(iface: &RawInterfaceV2, graph: QnnHandle) -> Result<(), u32> {
    let f = iface.graph_finalize.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    // SAFETY: `graph` is a valid composed graph handle.
    let status = unsafe { f(graph, std::ptr::null_mut(), std::ptr::null_mut()) };
    if status == QNN_SUCCESS {
        Ok(())
    } else {
        Err(qnn_error_code(status))
    }
}

pub(crate) fn graph_execute(
    iface: &RawInterfaceV2,
    graph: QnnHandle,
    inputs: &[RawTensor],
    outputs: &mut [RawTensor],
) -> Result<(), u32> {
    let f = iface.graph_execute.ok_or(QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let num_inputs = u32::try_from(inputs.len()).map_err(|_| QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let num_outputs = u32::try_from(outputs.len()).map_err(|_| QNN_COMMON_ERROR_NOT_SUPPORTED)?;
    let in_ptr = if inputs.is_empty() {
        std::ptr::null()
    } else {
        inputs.as_ptr()
    };
    let out_ptr = if outputs.is_empty() {
        std::ptr::null_mut()
    } else {
        outputs.as_mut_ptr()
    };
    // SAFETY: `inputs` and `outputs` slices have valid lengths and clientBuf pointers
    // spanning this synchronous execution call.
    let status = unsafe {
        f(
            graph,
            in_ptr,
            num_inputs,
            out_ptr,
            num_outputs,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if status == QNN_SUCCESS {
        Ok(())
    } else {
        Err(qnn_error_code(status))
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn abi_sizes_and_offsets_match_qairt_headers() {
        assert_eq!(size_of::<RawVersion>(), 12);
        assert_eq!(size_of::<RawApiVersion>(), 24);
        assert_eq!(offset_of!(RawInterface, header), 0);
        assert_eq!(offset_of!(RawInterfaceHeader, backend_id), 0);
        assert_eq!(offset_of!(RawInterfaceHeader, provider_name), 8);
        assert_eq!(offset_of!(RawInterfaceHeader, api_version), 16);
        assert_eq!(offset_of!(RawInterface, v2), 40);
        assert_eq!(size_of::<RawInterfaceV2>(), 51 * 8);

        assert_eq!(size_of::<RawScalar>(), 16);
        assert_eq!(size_of::<RawQuantizeParams>(), 40);
        assert_eq!(size_of::<RawClientBuffer>(), 16);
        assert_eq!(size_of::<RawSparseParams>(), 12);
        assert_eq!(size_of::<RawTensorV1>(), 112);
        assert_eq!(offset_of!(RawTensorV1, quantize_params), 32);
        assert_eq!(offset_of!(RawTensorV1, rank), 72);
        assert_eq!(offset_of!(RawTensorV1, dimensions), 80);
        assert_eq!(offset_of!(RawTensorV1, mem_type), 88);
        assert_eq!(offset_of!(RawTensorV1, client_buf), 96);
        assert_eq!(size_of::<RawTensorV2>(), 136);
        assert_eq!(size_of::<RawTensor>(), 144);
        assert_eq!(offset_of!(RawTensor, payload), 8);

        assert_eq!(size_of::<RawParam>(), 160);
        assert_eq!(offset_of!(RawParam, name), 8);
        assert_eq!(offset_of!(RawParam, payload), 16);
        assert_eq!(size_of::<RawOpConfigV1>(), 72);
        assert_eq!(size_of::<RawOpConfig>(), 80);
        assert_eq!(offset_of!(RawOpConfig, payload), 8);

        assert_eq!(size_of::<RawGraphConfig>(), 16);
        assert_eq!(size_of::<RawHtpGraphCustomConfig>(), 56);
        assert_eq!(offset_of!(RawHtpGraphCustomConfig, payload), 8);
        assert_eq!(size_of::<RawDevicePlatformInfo>(), 24);
        assert_eq!(size_of::<RawHardwareDeviceInfo>(), 40);
        assert_eq!(size_of::<RawHtpOnChipDeviceInfo>(), 24);
        assert_eq!(size_of::<RawHtpDeviceInfoExtension>(), 32);
    }
}
