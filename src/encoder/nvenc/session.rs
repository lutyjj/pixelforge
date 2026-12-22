//! NVENC session lifecycle, Vulkan/CUDA buffer and semaphore interop, and
//! safe RAII wrappers for per-frame map/lock calls.

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use ash::vk;
use ash::vk::TaggedStructure as _;

use super::config::{
    Caps, ValidatedConfig, apply_config, check_caps, gop_length, guids_equal, preset_guid,
    profile_guid, tuning_info,
};
use super::consts::*;
use super::libs::{Current, Libs, cu, cu_check, cu_check_init, nv, nv_check, nv_check_init};
use super::{cuda, sys};
use crate::encoder::{EncodeConfig, EncodedPacket, EncodedPacketStats, FrameType};
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::vulkan::VideoContext;

/// Frames in flight: one converted while the one before it encodes, matching
/// the Vulkan Video pipeline.
pub(super) const SLOTS: usize = 2;

/// One frame encode request executed by the FIFO worker.
pub(super) struct EncodeJob {
    pub slot: usize,
    pub gpu_wait_value: Option<u64>,
    pub cpu_waits: Vec<TimelinePoint>,
    pub flags: u32,
    pub recovery: bool,
    pub pts: u64,
    pub queued: Instant,
}

/// One pipeline slot: an exportable Vulkan buffer mapped into CUDA and
/// registered with NVENC, plus its NVENC bitstream buffer.
pub(super) struct Slot {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    cuda_memory: cuda::CUexternalMemory,
    cuda_pointer: cuda::CUdeviceptr,
    registered: sys::NV_ENC_REGISTERED_PTR,
    bitstream: sys::NV_ENC_OUTPUT_PTR,
}

/// Optional Vulkan-to-CUDA external timeline semaphore bound to a dedicated
/// CUDA stream, avoiding a CPU wait between colour conversion and NVENC.
struct ExternalSync {
    vk_semaphore: vk::Semaphore,
    cuda_semaphore: cuda::CUexternalSemaphore,
    stream: cuda::CUstream,
}

/// Parameters the NVENC session was initialized with, kept boxed so
/// `init.encodeConfig` points to a stable address until refreshed.
struct Params {
    init: Box<sys::NV_ENC_INITIALIZE_PARAMS>,
    config: Box<sys::NV_ENC_CONFIG>,
}

/// The NVENC session and its Vulkan/CUDA resources, shared with the worker.
pub(super) struct Session {
    libs: Arc<Libs>,
    pub vulkan: VideoContext,
    device: cuda::CUdevice,
    context: cuda::CUcontext,
    encoder: *mut c_void,
    width: u32,
    height: u32,
    pitch: u32,
    format: sys::NV_ENC_BUFFER_FORMAT,
    pub slots: Vec<Slot>,
    external_sync: Option<ExternalSync>,
    pub caps: Caps,
    /// Number of queued encodes still referencing each slot.
    busy: Mutex<[u32; SLOTS]>,
    idle: Condvar,
    /// Parameters currently active on the NVENC session (owned by the worker).
    params: Mutex<Params>,
}

// Raw handles are accessed only on the single NVENC worker thread (or during
// setup/drop), while `busy` hands each slot to one writer at a time.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Session {
    pub(super) fn create_with_sync(
        vulkan: VideoContext,
        config: &EncodeConfig,
        validated: &ValidatedConfig,
        enable_external_sync: bool,
    ) -> Result<Self> {
        let libs = Libs::get()?;
        let device = cuda_device(&libs, &vulkan)?;
        let mut cu_context = std::ptr::null_mut();
        cu_check_init(
            &libs,
            unsafe { cu!(libs, primary_ctx_retain)(&mut cu_context, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        let mut session = Self {
            libs,
            vulkan,
            device,
            context: cu_context,
            encoder: std::ptr::null_mut(),
            width: validated.width,
            height: validated.height,
            pitch: validated.pitch,
            format: validated.buffer_format,
            slots: Vec::with_capacity(SLOTS),
            external_sync: None,
            caps: Caps {
                supports_ref_invalidation: false,
            },
            busy: Mutex::new([0; SLOTS]),
            idle: Condvar::new(),
            params: Mutex::new(Params {
                init: Box::new(unsafe { std::mem::zeroed() }),
                config: Box::new(unsafe { std::mem::zeroed() }),
            }),
        };
        // From here any failure drops `session`, freeing what was already made.
        session.open(validated.codec_guid, validated.split_mode, config)?;
        if enable_external_sync {
            session.external_sync = session.try_create_external_sync();
        }
        for _ in 0..SLOTS {
            let slot = session.make_slot(validated.buffer_size)?;
            session.slots.push(slot);
        }
        Ok(session)
    }

    /// Return the external Vulkan timeline semaphore when GPU-side sync is active.
    pub(super) fn external_semaphore(&self) -> Option<vk::Semaphore> {
        self.external_sync.as_ref().map(|s| s.vk_semaphore)
    }

    fn open(&mut self, codec: sys::GUID, split_mode: u32, config: &EncodeConfig) -> Result<()> {
        let libs = self.libs.clone();
        let _current = Current::push(&libs, self.context)?;

        let mut open: sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS = unsafe { std::mem::zeroed() };
        open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        open.deviceType = sys::NV_ENC_DEVICE_TYPE_CUDA;
        open.device = self.context as *mut c_void;
        open.apiVersion = NVENCAPI_VERSION;
        nv_check_init(
            unsafe { nv!(libs, nvEncOpenEncodeSessionEx)(&mut open, &mut self.encoder) },
            "nvEncOpenEncodeSessionEx",
        )?;

        let mut count = 0;
        nv_check_init(
            unsafe { nv!(libs, nvEncGetEncodeGUIDCount)(self.encoder, &mut count) },
            "nvEncGetEncodeGUIDCount",
        )?;
        let mut guids = vec![
            sys::GUID {
                Data1: 0,
                Data2: 0,
                Data3: 0,
                Data4: [0; 8],
            };
            count as usize
        ];
        let mut listed = 0;
        nv_check_init(
            unsafe {
                nv!(libs, nvEncGetEncodeGUIDs)(self.encoder, guids.as_mut_ptr(), count, &mut listed)
            },
            "nvEncGetEncodeGUIDs",
        )?;
        if !guids[..listed as usize]
            .iter()
            .any(|guid| guids_equal(guid, &codec))
        {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "NVENC: this GPU does not encode {:?}",
                config.codec
            )));
        }

        self.caps = check_caps(&libs, self.encoder, codec, config)?;

        let preset_guid = preset_guid(config.quality_level);
        let tuning = tuning_info(config.encoder_tuning_mode);
        let mut preset: sys::NV_ENC_PRESET_CONFIG = unsafe { std::mem::zeroed() };
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        nv_check_init(
            unsafe {
                nv!(libs, nvEncGetEncodePresetConfigEx)(
                    self.encoder,
                    codec,
                    preset_guid,
                    tuning,
                    &mut preset,
                )
            },
            "nvEncGetEncodePresetConfigEx",
        )?;

        let encoder = self.encoder;
        let (width, height) = (self.width, self.height);
        let params = self.params.get_mut().expect("params lock");
        *params.config = preset.presetCfg;
        let nv_cfg = &mut *params.config;
        nv_cfg.profileGUID = profile_guid(config.codec, config.bit_depth);
        nv_cfg.gopLength = gop_length(config);
        nv_cfg.frameIntervalP = 1;
        apply_config(nv_cfg, config);

        let config_pointer: *mut sys::NV_ENC_CONFIG = &mut *params.config;
        let init = &mut *params.init;
        init.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = codec;
        init.presetGUID = preset_guid;
        init.encodeWidth = width;
        init.encodeHeight = height;
        init.darWidth = width;
        init.darHeight = height;
        init.maxEncodeWidth = width;
        init.maxEncodeHeight = height;
        init.frameRateNum = config.frame_rate.numerator;
        init.frameRateDen = config.frame_rate.denominator;
        init.enablePTD = 1;
        init.tuningInfo = tuning;
        init.encodeConfig = config_pointer;
        init.set_splitEncodeMode(split_mode);
        nv_check_init(
            unsafe { nv!(libs, nvEncInitializeEncoder)(encoder, init) },
            "nvEncInitializeEncoder",
        )
    }

    /// Try to set up a Vulkan exportable timeline semaphore imported into CUDA
    /// and bound to a non-blocking CUDA stream via `nvEncSetIOCudaStreams`.
    /// Returns `None` if unavailable, falling back cleanly to CPU `wait_point`.
    fn try_create_external_sync(&self) -> Option<ExternalSync> {
        if !self.vulkan.external().sync_file || !self.libs.supports_external_semaphores() {
            return None;
        }
        // Verify the Vulkan driver actually supports exporting timeline OPAQUE_FD
        // semaphores before creating one (VUID-VkExportSemaphoreCreateInfo-handleTypes-01124).
        let mut sem_type =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let ext_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
            .push(&mut sem_type);
        let mut ext_props = vk::ExternalSemaphoreProperties::default();
        unsafe {
            self.vulkan
                .instance()
                .get_physical_device_external_semaphore_properties(
                    self.vulkan.physical_device(),
                    &ext_info,
                    &mut ext_props,
                );
        }
        if !ext_props
            .external_semaphore_features
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
        {
            return None;
        }
        match self.create_external_sync() {
            Ok(sync) => {
                tracing::debug!("NVENC: GPU-side Vulkan-to-CUDA external timeline sync enabled");
                Some(sync)
            }
            Err(e) => {
                tracing::debug!(
                    "NVENC: external timeline sync unavailable ({e}); using CPU semaphore wait"
                );
                None
            }
        }
    }

    fn create_external_sync(&self) -> Result<ExternalSync> {
        let device = self.vulkan.device();
        let handle_type = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(handle_type);
        let mut timeline = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let vk_semaphore = unsafe {
            device.create_semaphore(
                &vk::SemaphoreCreateInfo::default()
                    .push(&mut export)
                    .push(&mut timeline),
                None,
            )
        }
        .map_err(PixelForgeError::vk("vkCreateSemaphore"))?;

        let sem_fd = ash::khr::external_semaphore_fd::Device::load(self.vulkan.instance(), device);
        let fd = match unsafe {
            sem_fd.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(vk_semaphore)
                    .handle_type(handle_type),
            )
        } {
            Ok(raw) => FdGuard(raw),
            Err(e) => {
                unsafe { device.destroy_semaphore(vk_semaphore, None) };
                return Err(PixelForgeError::vk("vkGetSemaphoreFdKHR")(e));
            }
        };

        let libs = &self.libs;
        let _current = match Current::push(libs, self.context) {
            Ok(c) => c,
            Err(e) => {
                drop(fd);
                unsafe { device.destroy_semaphore(vk_semaphore, None) };
                return Err(e);
            }
        };

        let mut desc: cuda::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC = unsafe { std::mem::zeroed() };
        desc.type_ = cuda::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD;
        desc.handle.fd = fd.raw();
        let mut cuda_semaphore = std::ptr::null_mut();
        let import_fn = libs
            .cuda
            .import_external_semaphore
            .expect("checked by supports_external_semaphores");
        let imported = unsafe { import_fn(&mut cuda_semaphore, &desc) };
        if imported != cuda::CUDA_SUCCESS {
            drop(fd);
            unsafe { device.destroy_semaphore(vk_semaphore, None) };
            return cu_check(libs, imported, "cuImportExternalSemaphore").map(|_| unreachable!());
        }
        // CUDA takes ownership of the fd only on success.
        fd.into_cuda();

        let mut stream = std::ptr::null_mut();
        if let Err(e) = cu_check(
            libs,
            unsafe { cu!(libs, stream_create)(&mut stream, cuda::CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        ) {
            unsafe {
                let destroy = libs
                    .cuda
                    .destroy_external_semaphore
                    .expect("checked by supports_external_semaphores");
                destroy(cuda_semaphore);
                device.destroy_semaphore(vk_semaphore, None);
            }
            return Err(e);
        }

        let set_streams = libs
            .nvenc
            .nvEncSetIOCudaStreams
            .expect("checked by supports_external_semaphores");
        let mut in_stream = stream;
        let mut out_stream = stream;
        if let Err(e) = nv_check(
            unsafe {
                set_streams(
                    self.encoder,
                    (&mut in_stream as *mut cuda::CUstream).cast::<c_void>(),
                    (&mut out_stream as *mut cuda::CUstream).cast::<c_void>(),
                )
            },
            "nvEncSetIOCudaStreams",
        ) {
            unsafe {
                cu!(libs, stream_destroy)(stream);
                let destroy = libs
                    .cuda
                    .destroy_external_semaphore
                    .expect("checked by supports_external_semaphores");
                destroy(cuda_semaphore);
                device.destroy_semaphore(vk_semaphore, None);
            }
            return Err(e);
        }

        Ok(ExternalSync {
            vk_semaphore,
            cuda_semaphore,
            stream,
        })
    }

    fn make_slot(&self, size: vk::DeviceSize) -> Result<Slot> {
        let device = self.vulkan.device();
        let handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push(&mut external);
        let buffer = unsafe { device.create_buffer(&info, None) }
            .map_err(PixelForgeError::vk("vkCreateBuffer"))?;
        let mut slot = Slot {
            buffer,
            memory: vk::DeviceMemory::null(),
            cuda_memory: std::ptr::null_mut(),
            cuda_pointer: 0,
            registered: std::ptr::null_mut(),
            bitstream: std::ptr::null_mut(),
        };
        match self.fill_slot(&mut slot, size) {
            Ok(()) => Ok(slot),
            Err(e) => {
                self.free_slot(&slot);
                Err(e)
            }
        }
    }

    fn fill_slot(&self, slot: &mut Slot, size: vk::DeviceSize) -> Result<()> {
        let device = self.vulkan.device();
        let handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
        let requirements = unsafe { device.get_buffer_memory_requirements(slot.buffer) };
        let memory_type = self
            .vulkan
            .find_memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or_else(|| {
                PixelForgeError::NoSuitableDevice("NVENC: no device-local memory".to_string())
            })?;
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(slot.buffer);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push(&mut export)
            .push(&mut dedicated);
        slot.memory = unsafe { device.allocate_memory(&allocate, None) }
            .map_err(PixelForgeError::vk("vkAllocateMemory"))?;
        unsafe { device.bind_buffer_memory(slot.buffer, slot.memory, 0) }
            .map_err(PixelForgeError::vk("vkBindBufferMemory"))?;

        let memory_fd = ash::khr::external_memory_fd::Device::load(self.vulkan.instance(), device);
        let fd = FdGuard(
            unsafe {
                memory_fd.get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default()
                        .memory(slot.memory)
                        .handle_type(handle_type),
                )
            }
            .map_err(PixelForgeError::vk("vkGetMemoryFdKHR"))?,
        );

        let libs = &self.libs;
        let _current = Current::push(libs, self.context)?;
        let mut handle: cuda::CUDA_EXTERNAL_MEMORY_HANDLE_DESC = unsafe { std::mem::zeroed() };
        handle.type_ = cuda::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
        handle.handle.fd = fd.raw();
        handle.size = requirements.size;
        handle.flags = cuda::CUDA_EXTERNAL_MEMORY_DEDICATED;
        let imported = unsafe { cu!(libs, import_external_memory)(&mut slot.cuda_memory, &handle) };
        if imported != cuda::CUDA_SUCCESS {
            return cu_check_init(libs, imported, "cuImportExternalMemory");
        }
        // CUDA takes ownership of the fd only on success.
        fd.into_cuda();
        let mut mapping: cuda::CUDA_EXTERNAL_MEMORY_BUFFER_DESC = unsafe { std::mem::zeroed() };
        mapping.size = size;
        cu_check_init(
            libs,
            unsafe {
                cu!(libs, external_memory_get_mapped_buffer)(
                    &mut slot.cuda_pointer,
                    slot.cuda_memory,
                    &mapping,
                )
            },
            "cuExternalMemoryGetMappedBuffer",
        )?;

        let mut register: sys::NV_ENC_REGISTER_RESOURCE = unsafe { std::mem::zeroed() };
        register.version = NV_ENC_REGISTER_RESOURCE_VER;
        register.resourceType = sys::NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        register.width = self.width;
        register.height = self.height;
        register.pitch = self.pitch;
        register.resourceToRegister = slot.cuda_pointer as *mut c_void;
        register.bufferFormat = self.format;
        register.bufferUsage = sys::NV_ENC_INPUT_IMAGE;
        nv_check_init(
            unsafe { nv!(libs, nvEncRegisterResource)(self.encoder, &mut register) },
            "nvEncRegisterResource",
        )?;
        slot.registered = register.registeredResource;

        let mut bitstream: sys::NV_ENC_CREATE_BITSTREAM_BUFFER = unsafe { std::mem::zeroed() };
        bitstream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        nv_check_init(
            unsafe { nv!(libs, nvEncCreateBitstreamBuffer)(self.encoder, &mut bitstream) },
            "nvEncCreateBitstreamBuffer",
        )?;
        slot.bitstream = bitstream.bitstreamBuffer;
        Ok(())
    }

    fn free_slot(&self, slot: &Slot) {
        let libs = &self.libs;
        match Current::push(libs, self.context) {
            Err(e) => tracing::warn!("NVENC: leaking a slot's CUDA and NVENC resources: {e}"),
            Ok(current) => {
                unsafe {
                    if !slot.bitstream.is_null() {
                        nv!(libs, nvEncDestroyBitstreamBuffer)(self.encoder, slot.bitstream);
                    }
                    if !slot.registered.is_null() {
                        nv!(libs, nvEncUnregisterResource)(self.encoder, slot.registered);
                    }
                    // CUDA interop guide: free the mapped buffer before destroying external memory.
                    if slot.cuda_pointer != 0 {
                        cu!(libs, mem_free)(slot.cuda_pointer);
                    }
                    if !slot.cuda_memory.is_null() {
                        cu!(libs, destroy_external_memory)(slot.cuda_memory);
                    }
                }
                drop(current);
            }
        }
        let device = self.vulkan.device();
        unsafe {
            device.destroy_buffer(slot.buffer, None);
            if slot.memory != vk::DeviceMemory::null() {
                device.free_memory(slot.memory, None);
            }
        }
    }

    pub(super) fn mark_busy(&self, slot: usize) {
        self.busy.lock().expect("busy lock")[slot] += 1;
    }

    pub(super) fn wait_free(&self, slot: usize) {
        let busy = self.busy.lock().expect("busy lock");
        let _free = self
            .idle
            .wait_while(busy, |busy| busy[slot] > 0)
            .expect("busy lock");
    }

    pub(super) fn release(&self, slot: usize) {
        self.busy.lock().expect("busy lock")[slot] -= 1;
        self.idle.notify_all();
    }

    /// Encode the frame described by `job`, waiting on `job.gpu_wait_value` on
    /// the CUDA stream when external timeline sync is active, or on CPU
    /// `job.cpu_waits` otherwise.
    pub(super) fn encode(&self, job: &EncodeJob) -> Result<EncodedPacket> {
        // When external timeline sync is not used for this job, wait on the
        // Vulkan timeline points on the CPU before touching the buffer.
        if job.gpu_wait_value.is_none() {
            for point in &job.cpu_waits {
                self.vulkan.wait_point(*point)?;
            }
        }

        let libs = &self.libs;
        let _params = self.params.lock().expect("params lock");
        let _current = Current::push(libs, self.context)?;

        if let (Some(wait_value), Some(sync)) = (job.gpu_wait_value, &self.external_sync) {
            let mut wait_params: cuda::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS =
                unsafe { std::mem::zeroed() };
            wait_params.params.fence.value = wait_value;
            let wait_fn = libs
                .cuda
                .wait_external_semaphores
                .expect("checked by supports_external_semaphores");
            cu_check(
                libs,
                unsafe { wait_fn(&sync.cuda_semaphore, &wait_params, 1, sync.stream) },
                "cuWaitExternalSemaphoresAsync",
            )?;
        }

        let slot = &self.slots[job.slot];
        let mapped = MappedInput::map(libs, self.encoder, slot.registered)?;
        let started = Instant::now();

        let mut picture: sys::NV_ENC_PIC_PARAMS = unsafe { std::mem::zeroed() };
        picture.version = NV_ENC_PIC_PARAMS_VER;
        picture.inputWidth = self.width;
        picture.inputHeight = self.height;
        picture.inputPitch = self.pitch;
        picture.encodePicFlags = job.flags;
        picture.inputTimeStamp = job.pts;
        picture.inputBuffer = mapped.resource;
        picture.outputBitstream = slot.bitstream;
        picture.bufferFmt = mapped.format;
        picture.pictureStruct = sys::NV_ENC_PIC_STRUCT_FRAME;
        nv_check(
            unsafe { nv!(libs, nvEncEncodePicture)(self.encoder, &mut picture) },
            "nvEncEncodePicture",
        )?;

        let locked = LockedBitstream::lock(libs, self.encoder, slot.bitstream)?;
        let data = locked.copy_bytes()?;
        let frame_type = locked.frame_type();
        locked.unlock()?;
        drop(mapped);

        let now = Instant::now();
        Ok(EncodedPacket {
            data,
            frame_type,
            is_recovery_frame: job.recovery && frame_type != FrameType::Idr,
            asks_acknowledgement: false,
            pts: job.pts,
            dts: job.pts as i64,
            stats: EncodedPacketStats {
                gpu_time_ns: None,
                frame_latency_ns: now.duration_since(job.queued).as_nanos() as u64,
                wall_latency_ns: now.duration_since(started).as_nanos() as u64,
            },
        })
    }

    pub(super) fn invalidate(&self, lost: std::ops::Range<u64>) -> Result<()> {
        let libs = &self.libs;
        let _params = self.params.lock().expect("params lock");
        let _current = Current::push(libs, self.context)?;
        for pts in lost {
            nv_check(
                unsafe { nv!(libs, nvEncInvalidateRefFrames)(self.encoder, pts) },
                "nvEncInvalidateRefFrames",
            )?;
        }
        Ok(())
    }

    /// Reconfigure the live NVENC session failure-atomically: clone `params`
    /// into temporary buffers before calling `nvEncReconfigureEncoder`, and
    /// commit the updated parameters only on `NV_ENC_SUCCESS`.
    pub(super) fn reconfigure(&self, config: &EncodeConfig, idr: bool) -> Result<()> {
        let libs = &self.libs;
        let mut params = self.params.lock().expect("params lock");

        let mut next_config = *params.config;
        apply_config(&mut next_config, config);
        let mut next_init = *params.init;
        next_init.frameRateNum = config.frame_rate.numerator;
        next_init.frameRateDen = config.frame_rate.denominator;
        next_init.encodeConfig = &mut next_config;

        let mut reconfigure: sys::NV_ENC_RECONFIGURE_PARAMS = unsafe { std::mem::zeroed() };
        reconfigure.version = NV_ENC_RECONFIGURE_PARAMS_VER;
        reconfigure.reInitEncodeParams = next_init;
        reconfigure.set_forceIDR(idr as u32);
        reconfigure.set_resetEncoder(idr as u32);

        let _current = Current::push(libs, self.context)?;
        nv_check(
            unsafe { nv!(libs, nvEncReconfigureEncoder)(self.encoder, &mut reconfigure) },
            "nvEncReconfigureEncoder",
        )?;

        // Commit only after NVENC accepted the new configuration.
        *params.config = next_config;
        *params.init = next_init;
        let config_ptr: *mut sys::NV_ENC_CONFIG = &mut *params.config;
        params.init.encodeConfig = config_ptr;
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        for slot in &self.slots {
            self.free_slot(slot);
        }
        let libs = self.libs.clone();
        if let Ok(current) = Current::push(&libs, self.context) {
            if !self.encoder.is_null() {
                unsafe { nv!(libs, nvEncDestroyEncoder)(self.encoder) };
            }
            if let Some(sync) = self.external_sync.take() {
                unsafe {
                    cu!(libs, stream_destroy)(sync.stream);
                    if let Some(destroy) = libs.cuda.destroy_external_semaphore {
                        destroy(sync.cuda_semaphore);
                    }
                }
                unsafe {
                    self.vulkan
                        .device()
                        .destroy_semaphore(sync.vk_semaphore, None)
                };
            }
            drop(current);
        } else if let Some(sync) = self.external_sync.take() {
            tracing::warn!("NVENC: leaking CUDA external sync resources on context push error");
            unsafe {
                self.vulkan
                    .device()
                    .destroy_semaphore(sync.vk_semaphore, None)
            };
        }
        if !self.context.is_null() {
            unsafe { cu!(libs, primary_ctx_release)(self.device) };
        }
    }
}

/// RAII guard for `nvEncMapInputResource` / `nvEncUnmapInputResource`.
struct MappedInput<'a> {
    libs: &'a Libs,
    encoder: *mut c_void,
    resource: sys::NV_ENC_INPUT_PTR,
    format: sys::NV_ENC_BUFFER_FORMAT,
}

impl<'a> MappedInput<'a> {
    fn map(
        libs: &'a Libs,
        encoder: *mut c_void,
        registered: sys::NV_ENC_REGISTERED_PTR,
    ) -> Result<Self> {
        let mut map: sys::NV_ENC_MAP_INPUT_RESOURCE = unsafe { std::mem::zeroed() };
        map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map.registeredResource = registered;
        nv_check(
            unsafe { nv!(libs, nvEncMapInputResource)(encoder, &mut map) },
            "nvEncMapInputResource",
        )?;
        Ok(Self {
            libs,
            encoder,
            resource: map.mappedResource,
            format: map.mappedBufferFmt,
        })
    }
}

impl Drop for MappedInput<'_> {
    fn drop(&mut self) {
        unsafe { nv!(self.libs, nvEncUnmapInputResource)(self.encoder, self.resource) };
    }
}

/// RAII guard for `nvEncLockBitstream` / `nvEncUnlockBitstream` that checks
/// pointer and byte length before forming a Rust slice.
struct LockedBitstream<'a> {
    libs: &'a Libs,
    encoder: *mut c_void,
    bitstream: sys::NV_ENC_OUTPUT_PTR,
    lock: sys::NV_ENC_LOCK_BITSTREAM,
    unlocked: bool,
}

impl<'a> LockedBitstream<'a> {
    fn lock(
        libs: &'a Libs,
        encoder: *mut c_void,
        bitstream: sys::NV_ENC_OUTPUT_PTR,
    ) -> Result<Self> {
        let mut lock: sys::NV_ENC_LOCK_BITSTREAM = unsafe { std::mem::zeroed() };
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = bitstream;
        nv_check(
            unsafe { nv!(libs, nvEncLockBitstream)(encoder, &mut lock) },
            "nvEncLockBitstream",
        )?;
        Ok(Self {
            libs,
            encoder,
            bitstream,
            lock,
            unlocked: false,
        })
    }

    fn copy_bytes(&self) -> Result<Vec<u8>> {
        let len = self.lock.bitstreamSizeInBytes as usize;
        if len == 0 || self.lock.bitstreamBufferPtr.is_null() {
            return Err(PixelForgeError::Driver("NVENC wrote no bytes".to_string()));
        }
        // SAFETY: `bitstreamBufferPtr` is non-null and valid for `len` bytes
        // while the bitstream buffer stays locked.
        let bytes =
            unsafe { std::slice::from_raw_parts(self.lock.bitstreamBufferPtr.cast::<u8>(), len) };
        Ok(bytes.to_vec())
    }

    fn frame_type(&self) -> FrameType {
        match self.lock.pictureType {
            sys::NV_ENC_PIC_TYPE_IDR => FrameType::Idr,
            sys::NV_ENC_PIC_TYPE_I => FrameType::I,
            sys::NV_ENC_PIC_TYPE_B => FrameType::B,
            _ => FrameType::P,
        }
    }

    fn unlock(mut self) -> Result<()> {
        self.unlocked = true;
        nv_check(
            unsafe { nv!(self.libs, nvEncUnlockBitstream)(self.encoder, self.bitstream) },
            "nvEncUnlockBitstream",
        )
    }
}

impl Drop for LockedBitstream<'_> {
    fn drop(&mut self) {
        if !self.unlocked {
            unsafe { nv!(self.libs, nvEncUnlockBitstream)(self.encoder, self.bitstream) };
        }
    }
}

/// Find the CUDA device matching `context`'s Vulkan device UUID.
fn cuda_device(libs: &Libs, context: &VideoContext) -> Result<cuda::CUdevice> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut id);
    unsafe {
        context
            .instance()
            .get_physical_device_properties2(context.physical_device(), &mut properties)
    };
    let uuid = id.device_uuid;
    cu_check_init(libs, unsafe { cu!(libs, init)(0) }, "cuInit")?;
    let mut count = 0;
    cu_check_init(
        libs,
        unsafe { cu!(libs, device_get_count)(&mut count) },
        "cuDeviceGetCount",
    )?;
    for ordinal in 0..count {
        let mut device = 0;
        cu_check_init(
            libs,
            unsafe { cu!(libs, device_get)(&mut device, ordinal) },
            "cuDeviceGet",
        )?;
        let mut cu_uuid = cuda::CUuuid { bytes: [0; 16] };
        cu_check_init(
            libs,
            unsafe { cu!(libs, device_get_uuid)(&mut cu_uuid, device) },
            "cuDeviceGetUuid",
        )?;
        if cu_uuid.bytes.iter().zip(uuid).all(|(&a, b)| a as u8 == b) {
            return Ok(device);
        }
    }
    Err(PixelForgeError::NoSuitableDevice(
        "NVENC: CUDA has no device with the Vulkan device's UUID".to_string(),
    ))
}

/// RAII guard for a Vulkan-exported file descriptor until CUDA takes ownership.
struct FdGuard(i32);

impl FdGuard {
    fn raw(&self) -> i32 {
        self.0
    }

    fn into_cuda(self) {
        std::mem::forget(self);
    }
}

impl Drop for FdGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::fd::{FromRawFd, OwnedFd};
            // SAFETY: `self.0` is an owned fd returned by Vulkan that was not
            // transferred to CUDA.
            drop(unsafe { OwnedFd::from_raw_fd(self.0) });
        }
    }
}
