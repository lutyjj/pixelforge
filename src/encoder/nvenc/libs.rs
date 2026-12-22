//! `libcuda.so.1` and `libnvidia-encode.so.1`, loaded once, the first time
//! an NVENC encoder is made. A machine without them gets an error, so
//! `EncoderBackend::Auto` can take Vulkan Video instead.

use std::sync::{Arc, OnceLock};

use libloading::Library;

use super::consts::{
    NV_ENCODE_API_FUNCTION_LIST_VER, NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION,
};
use super::{cuda, sys};
use crate::error::{PixelForgeError, Result};

/// The CUDA driver calls NVENC's input needs: the device a Vulkan device is,
/// its primary context, and Vulkan memory mapped into it.
pub(super) struct Cuda {
    pub init: cuda::tcuInit,
    pub device_get_count: cuda::tcuDeviceGetCount,
    pub device_get: cuda::tcuDeviceGet,
    pub device_get_uuid: cuda::tcuDeviceGetUuid_v2,
    pub primary_ctx_retain: cuda::tcuDevicePrimaryCtxRetain,
    pub primary_ctx_release: cuda::tcuDevicePrimaryCtxRelease,
    pub ctx_push: cuda::tcuCtxPushCurrent_v2,
    pub ctx_pop: cuda::tcuCtxPopCurrent_v2,
    pub import_external_memory: cuda::tcuImportExternalMemory,
    pub external_memory_get_mapped_buffer: cuda::tcuExternalMemoryGetMappedBuffer,
    pub destroy_external_memory: cuda::tcuDestroyExternalMemory,
    pub mem_free: cuda::tcuMemFree_v2,
    pub get_error_name: cuda::tcuGetErrorName,
}

pub(super) struct Libs {
    pub cuda: Cuda,
    /// NVENC's entry points; every one the encoder calls is checked at load.
    pub nvenc: sys::NV_ENCODE_API_FUNCTION_LIST,
    _cuda: Library,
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
        macro_rules! cu {
            ($ty:ident, $name:literal) => {{
                let f: cuda::$ty = unsafe { symbol(&cuda_lib, $name)? };
                if f.is_none() {
                    return Err(format!("NVENC: {} is null", $name));
                }
                f
            }};
        }
        let cuda = Cuda {
            init: cu!(tcuInit, "cuInit"),
            device_get_count: cu!(tcuDeviceGetCount, "cuDeviceGetCount"),
            device_get: cu!(tcuDeviceGet, "cuDeviceGet"),
            device_get_uuid: cu!(tcuDeviceGetUuid_v2, "cuDeviceGetUuid_v2"),
            primary_ctx_retain: cu!(tcuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"),
            primary_ctx_release: cu!(tcuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease"),
            ctx_push: cu!(tcuCtxPushCurrent_v2, "cuCtxPushCurrent_v2"),
            ctx_pop: cu!(tcuCtxPopCurrent_v2, "cuCtxPopCurrent_v2"),
            import_external_memory: cu!(tcuImportExternalMemory, "cuImportExternalMemory"),
            external_memory_get_mapped_buffer: cu!(
                tcuExternalMemoryGetMappedBuffer,
                "cuExternalMemoryGetMappedBuffer"
            ),
            destroy_external_memory: cu!(tcuDestroyExternalMemory, "cuDestroyExternalMemory"),
            mem_free: cu!(tcuMemFree_v2, "cuMemFree_v2"),
            get_error_name: cu!(tcuGetErrorName, "cuGetErrorName"),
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
                "NVENC: NvEncodeAPIGetMaxSupportedVersion returned {status}"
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
                "NVENC: NvEncodeAPICreateInstance returned {status}"
            ));
        }
        let used = [
            nvenc.nvEncOpenEncodeSessionEx.is_some(),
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
            nvenc.nvEncGetEncodeGUIDCount.is_some(),
            nvenc.nvEncGetEncodeGUIDs.is_some(),
            nvenc.nvEncInvalidateRefFrames.is_some(),
        ];
        if used.contains(&false) {
            return Err("NVENC: the driver's function list misses a function".to_string());
        }
        Ok(Self {
            cuda,
            nvenc,
            _cuda: cuda_lib,
            _nvenc: nvenc_lib,
        })
    }
}
