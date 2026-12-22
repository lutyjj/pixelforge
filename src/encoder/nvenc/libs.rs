//! Runtime loading of `libcuda.so.1` and `libnvidia-encode.so.1`, error
//! formatting, and CUDA context guards.
//!
//! Loaded once, the first time an NVENC encoder is made. A machine without
//! them gets [`PixelForgeError::NoSuitableDevice`], so `EncoderBackend::Auto`
//! falls back to Vulkan Video.

use std::sync::{Arc, OnceLock};

#[cfg(unix)]
use libloading::Library;

use super::consts::{
    NV_ENCODE_API_FUNCTION_LIST_VER, NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION,
};
use super::{cuda, sys};
use crate::error::{PixelForgeError, Result};

/// An NVENC entry point; `Libs::load` checked that each required one is present.
macro_rules! nv {
    ($libs:expr, $name:ident) => {
        $libs
            .nvenc
            .$name
            .expect(concat!(stringify!($name), " is loaded"))
    };
}

/// A CUDA driver entry point; `Libs::load` checked that each required one is present.
macro_rules! cu {
    ($libs:expr, $name:ident) => {
        $libs
            .cuda
            .$name
            .expect(concat!(stringify!($name), " is loaded"))
    };
}

pub(super) use {cu, nv};

/// The CUDA driver calls NVENC's input and external-sync paths use.
pub(super) struct Cuda {
    pub init: cuda::tcuInit,
    pub device_get_count: cuda::tcuDeviceGetCount,
    pub device_get: cuda::tcuDeviceGet,
    pub device_get_uuid: cuda::tcuDeviceGetUuid_v2,
    pub primary_ctx_retain: cuda::tcuDevicePrimaryCtxRetain,
    pub primary_ctx_release: cuda::tcuDevicePrimaryCtxRelease,
    pub ctx_push: cuda::tcuCtxPushCurrent_v2,
    pub ctx_pop: cuda::tcuCtxPopCurrent_v2,
    pub stream_create: cuda::tcuStreamCreate,
    pub stream_destroy: cuda::tcuStreamDestroy_v2,
    pub import_external_memory: cuda::tcuImportExternalMemory,
    pub external_memory_get_mapped_buffer: cuda::tcuExternalMemoryGetMappedBuffer,
    pub destroy_external_memory: cuda::tcuDestroyExternalMemory,
    pub import_external_semaphore: cuda::tcuImportExternalSemaphore,
    pub wait_external_semaphores: cuda::tcuWaitExternalSemaphoresAsync,
    pub destroy_external_semaphore: cuda::tcuDestroyExternalSemaphore,
    pub mem_free: cuda::tcuMemFree_v2,
    pub get_error_name: cuda::tcuGetErrorName,
}

pub(super) struct Libs {
    pub cuda: Cuda,
    /// NVENC's entry points; every required one is checked at load.
    pub nvenc: sys::NV_ENCODE_API_FUNCTION_LIST,
    #[cfg(unix)]
    _cuda: Library,
    #[cfg(unix)]
    _nvenc: Library,
}

// The function pointers are plain C entry points, callable from any thread.
unsafe impl Send for Libs {}
unsafe impl Sync for Libs {}

static LIBS: OnceLock<std::result::Result<Arc<Libs>, String>> = OnceLock::new();

impl Libs {
    pub(super) fn get() -> Result<Arc<Libs>> {
        LIBS.get_or_init(|| Self::load().map(Arc::new))
            .clone()
            .map_err(PixelForgeError::NoSuitableDevice)
    }

    #[cfg(not(unix))]
    fn load() -> std::result::Result<Self, String> {
        Err("NVENC OPAQUE_FD interop requires Unix".to_string())
    }

    #[cfg(unix)]
    fn load() -> std::result::Result<Self, String> {
        // SAFETY: the driver's libraries, whose initialisers run no
        // application code.
        let cuda_lib =
            unsafe { Library::new("libcuda.so.1") }.map_err(|e| format!("NVENC: {e}"))?;
        let nvenc_lib =
            unsafe { Library::new("libnvidia-encode.so.1") }.map_err(|e| format!("NVENC: {e}"))?;

        // SAFETY: each symbol has the type the header declares for it.
        unsafe fn symbol<T: Copy>(lib: &Library, name: &str) -> std::result::Result<T, String> {
            let bytes = format!("{name}\0");
            unsafe { lib.get::<T>(bytes.as_bytes()) }
                .map(|s| *s)
                .map_err(|e| format!("NVENC: {name}: {e}"))
        }
        macro_rules! load_cu {
            ($ty:ident, $name:literal) => {{
                let f: cuda::$ty = unsafe { symbol(&cuda_lib, $name)? };
                if f.is_none() {
                    return Err(format!("NVENC: {} is null", $name));
                }
                f
            }};
        }
        let cuda = Cuda {
            init: load_cu!(tcuInit, "cuInit"),
            device_get_count: load_cu!(tcuDeviceGetCount, "cuDeviceGetCount"),
            device_get: load_cu!(tcuDeviceGet, "cuDeviceGet"),
            device_get_uuid: load_cu!(tcuDeviceGetUuid_v2, "cuDeviceGetUuid_v2"),
            primary_ctx_retain: load_cu!(tcuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"),
            primary_ctx_release: load_cu!(tcuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease"),
            ctx_push: load_cu!(tcuCtxPushCurrent_v2, "cuCtxPushCurrent_v2"),
            ctx_pop: load_cu!(tcuCtxPopCurrent_v2, "cuCtxPopCurrent_v2"),
            stream_create: load_cu!(tcuStreamCreate, "cuStreamCreate"),
            stream_destroy: load_cu!(tcuStreamDestroy_v2, "cuStreamDestroy_v2"),
            import_external_memory: load_cu!(tcuImportExternalMemory, "cuImportExternalMemory"),
            external_memory_get_mapped_buffer: load_cu!(
                tcuExternalMemoryGetMappedBuffer,
                "cuExternalMemoryGetMappedBuffer"
            ),
            destroy_external_memory: load_cu!(tcuDestroyExternalMemory, "cuDestroyExternalMemory"),
            // Optional for drivers that predate external semaphores; falls back to CPU wait.
            import_external_semaphore: unsafe {
                symbol::<cuda::tcuImportExternalSemaphore>(&cuda_lib, "cuImportExternalSemaphore")
                    .ok()
                    .flatten()
            },
            wait_external_semaphores: unsafe {
                symbol::<cuda::tcuWaitExternalSemaphoresAsync>(
                    &cuda_lib,
                    "cuWaitExternalSemaphoresAsync",
                )
                .ok()
                .flatten()
            },
            destroy_external_semaphore: unsafe {
                symbol::<cuda::tcuDestroyExternalSemaphore>(&cuda_lib, "cuDestroyExternalSemaphore")
                    .ok()
                    .flatten()
            },
            mem_free: load_cu!(tcuMemFree_v2, "cuMemFree_v2"),
            get_error_name: load_cu!(tcuGetErrorName, "cuGetErrorName"),
        };

        type GetMaxVersion = unsafe extern "C" fn(*mut u32) -> sys::NVENCSTATUS;
        type CreateInstance =
            unsafe extern "C" fn(*mut sys::NV_ENCODE_API_FUNCTION_LIST) -> sys::NVENCSTATUS;
        let get_max: GetMaxVersion =
            unsafe { symbol(&nvenc_lib, "NvEncodeAPIGetMaxSupportedVersion")? };
        let create: CreateInstance = unsafe { symbol(&nvenc_lib, "NvEncodeAPICreateInstance")? };
        let mut max = 0;
        let status = unsafe { get_max(&mut max) };
        if status != sys::NV_ENC_SUCCESS {
            return Err(format!(
                "NVENC: NvEncodeAPIGetMaxSupportedVersion returned {} ({status})",
                status_name(status)
            ));
        }
        let wanted = (NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION;
        if max < wanted {
            return Err(format!(
                "NVENC: the driver has API {}.{}, older than {NVENCAPI_MAJOR_VERSION}.{NVENCAPI_MINOR_VERSION}",
                max >> 4,
                max & 0xf
            ));
        }
        // SAFETY: zero is a valid value for every field: integers and
        // optional function pointers.
        let mut nvenc: sys::NV_ENCODE_API_FUNCTION_LIST = unsafe { std::mem::zeroed() };
        nvenc.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        let status = unsafe { create(&mut nvenc) };
        if status != sys::NV_ENC_SUCCESS {
            return Err(format!(
                "NVENC: NvEncodeAPICreateInstance returned {} ({status})",
                status_name(status)
            ));
        }
        let required = [
            nvenc.nvEncOpenEncodeSessionEx.is_some(),
            nvenc.nvEncGetEncodeGUIDCount.is_some(),
            nvenc.nvEncGetEncodeGUIDs.is_some(),
            nvenc.nvEncGetEncodeCaps.is_some(),
            nvenc.nvEncGetEncodePresetConfigEx.is_some(),
            nvenc.nvEncInitializeEncoder.is_some(),
            nvenc.nvEncReconfigureEncoder.is_some(),
            nvenc.nvEncRegisterResource.is_some(),
            nvenc.nvEncUnregisterResource.is_some(),
            nvenc.nvEncMapInputResource.is_some(),
            nvenc.nvEncUnmapInputResource.is_some(),
            nvenc.nvEncCreateBitstreamBuffer.is_some(),
            nvenc.nvEncDestroyBitstreamBuffer.is_some(),
            nvenc.nvEncEncodePicture.is_some(),
            nvenc.nvEncLockBitstream.is_some(),
            nvenc.nvEncUnlockBitstream.is_some(),
            nvenc.nvEncDestroyEncoder.is_some(),
            nvenc.nvEncInvalidateRefFrames.is_some(),
        ];
        if required.contains(&false) {
            return Err("NVENC: the driver's function list misses a required function".to_string());
        }
        Ok(Self {
            cuda,
            nvenc,
            _cuda: cuda_lib,
            _nvenc: nvenc_lib,
        })
    }

    /// Whether CUDA external semaphore functions and `nvEncSetIOCudaStreams`
    /// are all present for GPU-side synchronization.
    pub(super) fn supports_external_semaphores(&self) -> bool {
        self.cuda.import_external_semaphore.is_some()
            && self.cuda.wait_external_semaphores.is_some()
            && self.cuda.destroy_external_semaphore.is_some()
            && self.nvenc.nvEncSetIOCudaStreams.is_some()
    }
}

/// The name `nvEncodeAPI.h` gives an NVENC status.
pub(super) fn status_name(status: sys::NVENCSTATUS) -> &'static str {
    match status {
        sys::NV_ENC_SUCCESS => "NV_ENC_SUCCESS",
        sys::NV_ENC_ERR_NO_ENCODE_DEVICE => "NV_ENC_ERR_NO_ENCODE_DEVICE",
        sys::NV_ENC_ERR_UNSUPPORTED_DEVICE => "NV_ENC_ERR_UNSUPPORTED_DEVICE",
        sys::NV_ENC_ERR_INVALID_ENCODERDEVICE => "NV_ENC_ERR_INVALID_ENCODERDEVICE",
        sys::NV_ENC_ERR_INVALID_DEVICE => "NV_ENC_ERR_INVALID_DEVICE",
        sys::NV_ENC_ERR_DEVICE_NOT_EXIST => "NV_ENC_ERR_DEVICE_NOT_EXIST",
        sys::NV_ENC_ERR_INVALID_PTR => "NV_ENC_ERR_INVALID_PTR",
        sys::NV_ENC_ERR_INVALID_EVENT => "NV_ENC_ERR_INVALID_EVENT",
        sys::NV_ENC_ERR_INVALID_PARAM => "NV_ENC_ERR_INVALID_PARAM",
        sys::NV_ENC_ERR_INVALID_CALL => "NV_ENC_ERR_INVALID_CALL",
        sys::NV_ENC_ERR_OUT_OF_MEMORY => "NV_ENC_ERR_OUT_OF_MEMORY",
        sys::NV_ENC_ERR_ENCODER_NOT_INITIALIZED => "NV_ENC_ERR_ENCODER_NOT_INITIALIZED",
        sys::NV_ENC_ERR_UNSUPPORTED_PARAM => "NV_ENC_ERR_UNSUPPORTED_PARAM",
        sys::NV_ENC_ERR_LOCK_BUSY => "NV_ENC_ERR_LOCK_BUSY",
        sys::NV_ENC_ERR_NOT_ENOUGH_BUFFER => "NV_ENC_ERR_NOT_ENOUGH_BUFFER",
        sys::NV_ENC_ERR_INVALID_VERSION => "NV_ENC_ERR_INVALID_VERSION",
        sys::NV_ENC_ERR_MAP_FAILED => "NV_ENC_ERR_MAP_FAILED",
        sys::NV_ENC_ERR_NEED_MORE_INPUT => "NV_ENC_ERR_NEED_MORE_INPUT",
        sys::NV_ENC_ERR_ENCODER_BUSY => "NV_ENC_ERR_ENCODER_BUSY",
        sys::NV_ENC_ERR_GENERIC => "NV_ENC_ERR_GENERIC",
        sys::NV_ENC_ERR_UNIMPLEMENTED => "NV_ENC_ERR_UNIMPLEMENTED",
        sys::NV_ENC_ERR_RESOURCE_REGISTER_FAILED => "NV_ENC_ERR_RESOURCE_REGISTER_FAILED",
        sys::NV_ENC_ERR_RESOURCE_NOT_REGISTERED => "NV_ENC_ERR_RESOURCE_NOT_REGISTERED",
        sys::NV_ENC_ERR_RESOURCE_NOT_MAPPED => "NV_ENC_ERR_RESOURCE_NOT_MAPPED",
        sys::NV_ENC_ERR_EVENT_NOT_REGISTERD => "NV_ENC_ERR_EVENT_NOT_REGISTERD",
        sys::NV_ENC_ERR_NEED_MORE_OUTPUT => "NV_ENC_ERR_NEED_MORE_OUTPUT",
        sys::NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY => "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY",
        _ => "an unknown NVENC status",
    }
}

/// Convert an NVENC status during runtime operation.
pub(super) fn nv_check(status: sys::NVENCSTATUS, call: &str) -> Result<()> {
    if status == sys::NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(PixelForgeError::Driver(format!(
            "{call} returned {} ({status})",
            status_name(status)
        )))
    }
}

/// Convert an NVENC status during encoder creation, classifying device or
/// capability unavailability as [`PixelForgeError::NoSuitableDevice`] so
/// `EncoderBackend::Auto` falls back to Vulkan Video.
pub(super) fn nv_check_init(status: sys::NVENCSTATUS, call: &str) -> Result<()> {
    if status == sys::NV_ENC_SUCCESS {
        return Ok(());
    }
    let msg = format!("NVENC: {call} returned {} ({status})", status_name(status));
    match status {
        sys::NV_ENC_ERR_NO_ENCODE_DEVICE
        | sys::NV_ENC_ERR_UNSUPPORTED_DEVICE
        | sys::NV_ENC_ERR_INVALID_ENCODERDEVICE
        | sys::NV_ENC_ERR_DEVICE_NOT_EXIST
        | sys::NV_ENC_ERR_UNSUPPORTED_PARAM
        | sys::NV_ENC_ERR_INVALID_VERSION
        | sys::NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY
        | sys::NV_ENC_ERR_OUT_OF_MEMORY
        | sys::NV_ENC_ERR_UNIMPLEMENTED => Err(PixelForgeError::NoSuitableDevice(msg)),
        _ => Err(PixelForgeError::Driver(msg)),
    }
}

/// Format a CUDA error result with the driver's own error name.
pub(super) fn cu_error_string(libs: &Libs, result: cuda::CUresult, call: &str) -> String {
    let mut name: *const std::ffi::c_char = std::ptr::null();
    let named = unsafe { cu!(libs, get_error_name)(result, &mut name) } == cuda::CUDA_SUCCESS
        && !name.is_null();
    let name = if named {
        unsafe { std::ffi::CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    } else {
        "an unknown CUDA result".to_string()
    };
    format!("{call} returned {name} ({result})")
}

/// Convert a CUDA result during runtime operation.
pub(super) fn cu_check(libs: &Libs, result: cuda::CUresult, call: &str) -> Result<()> {
    if result == cuda::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(PixelForgeError::Driver(cu_error_string(libs, result, call)))
    }
}

/// Convert a CUDA result during encoder creation, returning
/// [`PixelForgeError::NoSuitableDevice`] so `EncoderBackend::Auto` falls back.
pub(super) fn cu_check_init(libs: &Libs, result: cuda::CUresult, call: &str) -> Result<()> {
    if result == cuda::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(PixelForgeError::NoSuitableDevice(format!(
            "NVENC: {}",
            cu_error_string(libs, result, call)
        )))
    }
}

/// A CUDA context made current on this thread until dropped.
pub(super) struct Current<'a> {
    libs: &'a Libs,
}

impl<'a> Current<'a> {
    pub(super) fn push(libs: &'a Libs, context: cuda::CUcontext) -> Result<Self> {
        cu_check(
            libs,
            unsafe { cu!(libs, ctx_push)(context) },
            "cuCtxPushCurrent",
        )?;
        Ok(Self { libs })
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut popped = std::ptr::null_mut();
        unsafe { cu!(self.libs, ctx_pop)(&mut popped) };
    }
}
