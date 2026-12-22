//! NVENC: H.265 and AV1 encoded by NVIDIA's encoder, from the YUV the colour
//! converter writes into Vulkan memory that CUDA maps.
//!
//! Vulkan Video gives a session one of the GPU's encoders, however a frame is
//! cut into slices or tiles. NVENC's own API splits each frame across the
//! encoders where the GPU has more than one (split-frame encoding), which
//! takes about half the time per 4K frame on an RTX 4090.
//!
//! Each pipeline slot has a buffer of Vulkan memory that CUDA imports and
//! NVENC registers. The colour converter writes a frame into the next slot's
//! buffer; a worker thread waits for that conversion, encodes the buffer and
//! reads the bitstream back, in the order the frames came. The libraries are
//! loaded when the first encoder is made, as FFmpeg loads them, so a build
//! with the feature runs where they are missing: [`NvencEncoder::create`]
//! fails, and `EncoderBackend::Auto` takes Vulkan Video.

mod consts;
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code
)]
#[allow(clippy::all, unsafe_op_in_unsafe_fn)]
mod cuda;
mod libs;
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code
)]
#[allow(
    clippy::all,
    unsafe_op_in_unsafe_fn,
    unused_imports,
    unnecessary_transmutes
)]
mod sys;

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

use ash::vk;
use ash::vk::TaggedStructure as _;
use futures_channel::oneshot;

use super::api::{ConversionTarget, EncoderApi};
use super::input::{FrameInput, FrameSync};
use super::source::{Conversion, Plan, shader_output};
use super::{
    BitDepth, ChromaFormat, Codec, EncodeConfig, EncodeFuture, EncodedPacket, EncodedPacketStats,
    EncoderTuningMode, FrameRate, FrameType, RateControl, StreamColor,
};
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::vulkan::VideoContext;
use consts::*;
use libs::Libs;

/// Frames in flight: one converted while the one before it encodes, as in
/// the Vulkan Video pipeline.
const SLOTS: usize = 2;

/// NVIDIA's PCI vendor id.
const NVIDIA: u32 = 0x10de;

/// An NVENC entry point; `Libs::load` checked that each one is there.
macro_rules! nv {
    ($libs:expr, $name:ident) => {
        $libs
            .nvenc
            .$name
            .expect(concat!(stringify!($name), " is loaded"))
    };
}

/// A CUDA driver entry point; `Libs::load` checked that each one is there.
macro_rules! cu {
    ($libs:expr, $name:ident) => {
        $libs
            .cuda
            .$name
            .expect(concat!(stringify!($name), " is loaded"))
    };
}

/// The name nvEncodeAPI.h gives an NVENC status.
fn status_name(status: sys::NVENCSTATUS) -> &'static str {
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

/// The error for an NVENC call that did not return `NV_ENC_SUCCESS`.
fn nv_check(status: sys::NVENCSTATUS, call: &str) -> Result<()> {
    if status == sys::NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(PixelForgeError::Driver(format!(
            "{call} returned {} ({status})",
            status_name(status)
        )))
    }
}

/// The error for a CUDA call that did not return `CUDA_SUCCESS`, with the
/// name the driver gives the result.
fn cu_check(libs: &Libs, result: cuda::CUresult, call: &str) -> Result<()> {
    if result == cuda::CUDA_SUCCESS {
        return Ok(());
    }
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
    Err(PixelForgeError::Driver(format!(
        "{call} returned {name} ({result})"
    )))
}

/// A CUDA context made current on this thread until dropped.
struct Current<'a> {
    libs: &'a Libs,
}

impl<'a> Current<'a> {
    fn push(libs: &'a Libs, context: cuda::CUcontext) -> Result<Self> {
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

/// One pipeline slot: the buffer the converter writes a frame into, mapped
/// into CUDA and registered with NVENC, and the bitstream buffer its encode
/// writes.
struct Slot {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    cuda_memory: cuda::CUexternalMemory,
    cuda_pointer: cuda::CUdeviceptr,
    registered: sys::NV_ENC_REGISTERED_PTR,
    bitstream: sys::NV_ENC_OUTPUT_PTR,
}

/// The parameters the session was initialised with, which a reconfigure
/// hands back changed. Boxed, since the initialise parameters point at the
/// configuration.
struct Params {
    init: Box<sys::NV_ENC_INITIALIZE_PARAMS>,
    config: Box<sys::NV_ENC_CONFIG>,
}

/// The NVENC session and what it reads and writes, shared with the worker.
struct Session {
    libs: Arc<Libs>,
    vulkan: VideoContext,
    device: cuda::CUdevice,
    context: cuda::CUcontext,
    encoder: *mut c_void,
    width: u32,
    height: u32,
    pitch: u32,
    format: sys::NV_ENC_BUFFER_FORMAT,
    slots: Vec<Slot>,
    /// How many queued encodes read each slot. The converter writes a slot
    /// only once none does.
    busy: Mutex<[u32; SLOTS]>,
    idle: Condvar,
    /// Held for every call on the encoder: NVENC wants the calls on one
    /// session made one at a time.
    params: Mutex<Params>,
}

// The raw handles are used under `params`, or by the slot that owns them,
// which `busy` hands to one writer at a time.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

/// One frame for the worker to encode.
struct Job {
    slot: usize,
    /// The conversion into the slot, which the encode waits for.
    waits: Vec<TimelinePoint>,
    flags: u32,
    /// Whether this frame recovers from an invalidation.
    recovery: bool,
    pts: u64,
    queued: Instant,
    reply: oneshot::Sender<Result<EncodedPacket>>,
}

/// The [`EncoderApi`] on NVENC.
pub(crate) struct NvencEncoder {
    session: Arc<Session>,
    config: EncodeConfig,
    next: usize,
    submitted: u64,
    idr_pending: bool,
    /// The next frame is the first after an invalidation that left a
    /// reference: see `EncodedPacket::is_recovery_frame`.
    recovery_pending: bool,
    /// The frame the last key frame was, which no frame before it outlives
    /// as a reference.
    last_idr: u64,
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// A timeline that stays at 0: where a repeat's future is released,
    /// since a repeat reads no source.
    done: TimelinePoint,
}

impl NvencEncoder {
    /// An NVENC encoder for `config`, or why there cannot be one.
    pub(crate) fn create(context: VideoContext, config: EncodeConfig, plan: &Plan) -> Result<Self> {
        let unsupported =
            |why: &str| Err(PixelForgeError::NoSuitableDevice(format!("NVENC: {why}")));
        if context.device_properties().vendor_id != NVIDIA {
            return unsupported("not an NVIDIA device");
        }
        if plan.conversion != Conversion::Shader {
            return unsupported(
                "it encodes what the colour converter writes, so it needs an RGB source",
            );
        }
        let codec = match config.codec {
            Codec::H265 => NV_ENC_CODEC_HEVC_GUID,
            Codec::AV1 => NV_ENC_CODEC_AV1_GUID,
            // NVENC cannot split H.264 frames, which leaves it no faster.
            Codec::H264 => return unsupported("H.264 stays on Vulkan Video"),
        };
        if config.chroma_format != ChromaFormat::Yuv420 {
            return unsupported(
                "only 4:2:0: the converter writes 4:4:4 semi-planar, NVENC reads it planar",
            );
        }
        if config.b_frames > 0 {
            return unsupported("no B-frames");
        }
        if config.acknowledged_references {
            return unsupported("no acknowledged references");
        }
        if config.quality_level > 6 {
            return unsupported("7 quality levels, 0 to 6 (presets P1 to P7)");
        }
        if !context.external().dmabuf {
            return unsupported("the device has no VK_KHR_external_memory_fd");
        }
        let output = shader_output(config.chroma_format, config.bit_depth)
            .ok_or_else(|| PixelForgeError::InvalidInput("no converter output".to_string()))?;
        let (format, bytes_per_sample) = match config.bit_depth {
            BitDepth::Eight => (sys::NV_ENC_BUFFER_FORMAT_NV12, 1),
            BitDepth::Ten => (sys::NV_ENC_BUFFER_FORMAT_YUV420_10BIT, 2),
        };
        // The converter's rows are as wide as the frame, and NVENC wants a
        // pitch that is a multiple of 4 bytes and 4:2:0 planes of whole rows.
        let (width, height) = (config.dimensions.width, config.dimensions.height);
        if width % 2 != 0 || height % 2 != 0 || (width * bytes_per_sample) % 4 != 0 {
            return unsupported("a 4:2:0 frame of even size whose rows are a multiple of 4 bytes");
        }
        let libs = Libs::get()?;
        let buffer_size = output.output_size(width, height) as vk::DeviceSize;

        let device = cuda_device(&libs, &context)?;
        let mut cu_context = std::ptr::null_mut();
        cu_check(
            &libs,
            unsafe { cu!(libs, primary_ctx_retain)(&mut cu_context, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        let mut session = Session {
            libs: libs.clone(),
            vulkan: context.clone(),
            device,
            context: cu_context,
            encoder: std::ptr::null_mut(),
            width,
            height,
            pitch: width * bytes_per_sample,
            format,
            slots: Vec::new(),
            busy: Mutex::new([0; SLOTS]),
            idle: Condvar::new(),
            params: Mutex::new(Params {
                init: Box::new(unsafe { std::mem::zeroed() }),
                config: Box::new(unsafe { std::mem::zeroed() }),
            }),
        };
        // From here a failure drops the session, which frees what it holds.
        session.open(codec, &config)?;
        for _ in 0..SLOTS {
            let slot = session.make_slot(buffer_size)?;
            session.slots.push(slot);
        }
        let session = Arc::new(session);

        let (jobs, queue) = mpsc::channel();
        let worker_session = session.clone();
        let worker = std::thread::Builder::new()
            .name("pixelforge-nvenc".to_string())
            .spawn(move || run(worker_session, queue))
            .map_err(|source| PixelForgeError::Io {
                what: "spawning the NVENC thread",
                source,
            })?;

        let mut timeline = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let semaphore = unsafe {
            context.device().create_semaphore(
                &vk::SemaphoreCreateInfo::default().push(&mut timeline),
                None,
            )
        }
        .map_err(PixelForgeError::vk("vkCreateSemaphore"))?;
        let name = match config.codec {
            Codec::H265 => "H.265",
            _ => "AV1",
        };
        tracing::info!(
            "Creating {name} encoder: {width}x{height}, chroma_format={:?}, on NVENC (split mode {})",
            config.chroma_format,
            split_mode()
        );
        Ok(Self {
            session,
            config,
            next: 0,
            submitted: 0,
            idr_pending: true,
            recovery_pending: false,
            last_idr: 0,
            jobs: Some(jobs),
            worker: Some(worker),
            done: TimelinePoint::new(semaphore, 0),
        })
    }

    /// Queue an encode of `slot`, after `waits`.
    fn queue(&mut self, slot: usize, waits: Vec<TimelinePoint>) -> Result<EncodeFuture> {
        let idr = std::mem::take(&mut self.idr_pending);
        let flags = if idr {
            self.last_idr = self.submitted;
            self.recovery_pending = false;
            sys::NV_ENC_PIC_FLAG_FORCEIDR | sys::NV_ENC_PIC_FLAG_OUTPUT_SPSPPS
        } else {
            0
        };
        let recovery = std::mem::take(&mut self.recovery_pending);
        let (reply, rx) = oneshot::channel();
        self.session.busy.lock().expect("busy lock")[slot] += 1;
        let job = Job {
            slot,
            waits,
            flags,
            recovery,
            pts: self.submitted,
            queued: Instant::now(),
            reply,
        };
        let sent = self
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok());
        if !sent {
            self.session.release(slot);
            return Err(PixelForgeError::Cancelled);
        }
        self.submitted += 1;
        Ok(EncodeFuture::new(rx, self.done))
    }
}

impl Drop for NvencEncoder {
    fn drop(&mut self) {
        // The worker ends with the queue, after the frames already in it.
        drop(self.jobs.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        unsafe {
            self.session
                .vulkan
                .device()
                .destroy_semaphore(self.done.semaphore, None)
        };
    }
}

impl EncoderApi for NvencEncoder {
    fn config(&self) -> &EncodeConfig {
        &self.config
    }
    fn frames_submitted(&self) -> u64 {
        self.submitted
    }
    fn next_slot(&self) -> usize {
        self.next
    }
    fn slot_count(&self) -> usize {
        SLOTS
    }
    fn video_profile(&self) -> Option<vk::VideoProfileInfoKHR<'_>> {
        None
    }
    fn input_image(&self) -> vk::Image {
        vk::Image::null()
    }
    fn conversion_target(&mut self) -> ConversionTarget {
        self.session.wait_free(self.next);
        ConversionTarget::Buffer(self.session.slots[self.next].buffer)
    }
    fn encode_frame(&mut self, input: FrameInput, sync: FrameSync) -> Result<EncodeFuture> {
        if !matches!(input, FrameInput::InPlace) || !sync.release_signals.is_empty() {
            return Err(PixelForgeError::InvalidInput(
                "NVENC encodes only frames the colour converter wrote".to_string(),
            ));
        }
        let waits = sync
            .waits
            .iter()
            .map(|wait| TimelinePoint::new(wait.semaphore, wait.value))
            .collect();
        let slot = self.next;
        let future = self.queue(slot, waits)?;
        self.next = (slot + 1) % SLOTS;
        Ok(future)
    }
    fn repeat_frame(&mut self, last: usize) -> Result<EncodeFuture> {
        // The slot still holds the frame: nothing writes it until two
        // conversions later, and those wait for this encode too.
        self.queue(last, Vec::new())
    }
    fn flush(&mut self) -> Result<()> {
        for slot in 0..SLOTS {
            self.session.wait_free(slot);
        }
        Ok(())
    }
    fn request_idr(&mut self) {
        self.idr_pending = true;
    }
    fn invalidate_reference_frames(&mut self, first_lost_display_order: u64) -> bool {
        // NVENC drops the lost frame and every frame predicted from it, and
        // predicts the next one from an older reference in its DPB, which
        // holds the last `max_reference_frames` frames since the key frame.
        let window = u64::from(self.config.max_reference_frames.max(1));
        let oldest = self.last_idr.max(self.submitted.saturating_sub(window));
        let survives = first_lost_display_order > oldest
            && first_lost_display_order < self.submitted
            && self.session.invalidate(first_lost_display_order).is_ok();
        if survives {
            self.recovery_pending = true;
        } else {
            self.idr_pending = true;
        }
        survives
    }
    fn acknowledge_reference(&mut self, _display_order: u64) {}
    fn set_color(&mut self, color: StreamColor) -> Result<()> {
        self.config.color = color;
        self.session.reconfigure(&self.config, true)?;
        self.idr_pending = true;
        Ok(())
    }
    fn set_rate_control(&mut self, rate_control: RateControl) {
        self.config.rate_control = rate_control;
        if let Err(e) = self.session.reconfigure(&self.config, false) {
            tracing::warn!("NVENC: the new rate control did not take: {e}");
        }
    }
    fn set_frame_rate(&mut self, frame_rate: FrameRate, virtual_buffer_size_ms: u32) {
        self.config.frame_rate = frame_rate;
        self.config.virtual_buffer_size_ms = virtual_buffer_size_ms;
        if let Err(e) = self.session.reconfigure(&self.config, false) {
            tracing::warn!("NVENC: the new frame rate did not take: {e}");
        }
    }
}

/// The worker: encode each queued frame once its conversion is done, in
/// order, and answer its future.
fn run(session: Arc<Session>, jobs: mpsc::Receiver<Job>) {
    for job in jobs {
        let result = job
            .waits
            .iter()
            .try_for_each(|point| session.vulkan.wait_point(*point))
            .and_then(|()| session.encode(&job));
        // The packet first, so a flush that sees the slot free finds every
        // future resolved.
        let slot = job.slot;
        let _ = job.reply.send(result);
        session.release(slot);
    }
}

/// The CUDA device that is the Vulkan device, found by its UUID.
fn cuda_device(libs: &Libs, context: &VideoContext) -> Result<cuda::CUdevice> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut id);
    unsafe {
        context
            .instance()
            .get_physical_device_properties2(context.physical_device(), &mut properties)
    };
    let uuid = id.device_uuid;
    cu_check(libs, unsafe { cu!(libs, init)(0) }, "cuInit")?;
    let mut count = 0;
    cu_check(
        libs,
        unsafe { cu!(libs, device_get_count)(&mut count) },
        "cuDeviceGetCount",
    )?;
    for ordinal in 0..count {
        let mut device = 0;
        cu_check(
            libs,
            unsafe { cu!(libs, device_get)(&mut device, ordinal) },
            "cuDeviceGet",
        )?;
        let mut cu_uuid = cuda::CUuuid { bytes: [0; 16] };
        cu_check(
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

/// `PIXELFORGE_NVENC_SPLIT`: `auto` (the default: the driver splits 4K
/// frames at fast presets on a GPU with more than one encoder), `disable`,
/// `forced`, `2` or `3`.
fn split_mode() -> u32 {
    match std::env::var("PIXELFORGE_NVENC_SPLIT").as_deref() {
        Ok("disable") => sys::NV_ENC_SPLIT_DISABLE_MODE,
        Ok("forced") => sys::NV_ENC_SPLIT_AUTO_FORCED_MODE,
        Ok("2") => sys::NV_ENC_SPLIT_TWO_FORCED_MODE,
        Ok("3") => sys::NV_ENC_SPLIT_THREE_FORCED_MODE,
        _ => sys::NV_ENC_SPLIT_AUTO_MODE,
    }
}

/// Frames from one key frame to the next: `gop_size`, where 0 is none.
fn gop_length(config: &EncodeConfig) -> u32 {
    match config.gop_size {
        0 => sys::NVENC_INFINITE_GOPLENGTH,
        frames => frames,
    }
}

/// How many references a frame predicts from: `active_reference_frames`,
/// or NVENC's choice.
fn references(config: &EncodeConfig) -> sys::NV_ENC_NUM_REF_FRAMES {
    // nvEncodeAPI.h: up to 7 for H.265's L0, up to 4 forward for AV1.
    let most = match config.codec {
        Codec::AV1 => 4,
        _ => 7,
    };
    match config.active_reference_frames {
        Some(n) => n.clamp(1, most),
        None => sys::NV_ENC_NUM_REF_FRAMES_AUTOSELECT,
    }
}

/// The preset for a quality level: P1, the fastest, at level 0.
fn preset(level: u32) -> sys::GUID {
    [
        NV_ENC_PRESET_P1_GUID,
        NV_ENC_PRESET_P2_GUID,
        NV_ENC_PRESET_P3_GUID,
        NV_ENC_PRESET_P4_GUID,
        NV_ENC_PRESET_P5_GUID,
        NV_ENC_PRESET_P6_GUID,
        NV_ENC_PRESET_P7_GUID,
    ][level.min(6) as usize]
}

fn tuning(mode: EncoderTuningMode) -> sys::NV_ENC_TUNING_INFO {
    match mode {
        EncoderTuningMode::UltraLowLatency => sys::NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
        EncoderTuningMode::HighQuality => sys::NV_ENC_TUNING_INFO_HIGH_QUALITY,
        EncoderTuningMode::Lossless => sys::NV_ENC_TUNING_INFO_LOSSLESS,
        EncoderTuningMode::Default | EncoderTuningMode::LowLatency => {
            sys::NV_ENC_TUNING_INFO_LOW_LATENCY
        }
    }
}

/// Write `config`'s rate control, its leaky bucket and its colour into an
/// NVENC configuration.
fn apply(nv: &mut sys::NV_ENC_CONFIG, config: &EncodeConfig) {
    let rc = &mut nv.rcParams;
    rc.multiPass = sys::NV_ENC_MULTI_PASS_DISABLED;
    let peak = match config.rate_control {
        RateControl::Cbr { bitrate } => {
            rc.rateControlMode = sys::NV_ENC_PARAMS_RC_CBR;
            rc.averageBitRate = bitrate;
            rc.maxBitRate = bitrate;
            bitrate
        }
        RateControl::Vbr { target, max } => {
            rc.rateControlMode = sys::NV_ENC_PARAMS_RC_VBR;
            rc.averageBitRate = target;
            rc.maxBitRate = max;
            max
        }
        RateControl::Cqp { qp } => {
            rc.rateControlMode = sys::NV_ENC_PARAMS_RC_CONSTQP;
            rc.constQP = sys::NV_ENC_QP {
                qpInterP: qp,
                qpInterB: qp,
                qpIntra: qp,
            };
            0
        }
    };
    if peak > 0 {
        let bucket = |ms: u32| (peak as u64 * ms as u64 / 1000).min(u32::MAX as u64) as u32;
        rc.vbvBufferSize = bucket(config.virtual_buffer_size_ms);
        rc.vbvInitialDelay = match config.initial_virtual_buffer_size_ms {
            0 => rc.vbvBufferSize,
            ms => bucket(ms).min(rc.vbvBufferSize),
        };
    }
    let color = config.color.description();
    let depth = match config.bit_depth {
        BitDepth::Eight => sys::NV_ENC_BIT_DEPTH_8,
        BitDepth::Ten => sys::NV_ENC_BIT_DEPTH_10,
    };
    // SAFETY: the codec's member of the union, the one NVENC reads.
    unsafe {
        match config.codec {
            Codec::H265 => {
                let hevc = &mut nv.encodeCodecConfig.hevcConfig;
                hevc.idrPeriod = gop_length(config);
                hevc.maxNumRefFramesInDPB = config.max_reference_frames.min(16);
                hevc.numRefL0 = references(config);
                hevc.set_repeatSPSPPS(1);
                hevc.set_chromaFormatIDC(1);
                hevc.inputBitDepth = depth;
                hevc.outputBitDepth = depth;
                let vui = &mut hevc.hevcVUIParameters;
                vui.videoSignalTypePresentFlag = 1;
                // Unspecified.
                vui.videoFormat = 5;
                vui.videoFullRangeFlag = color.full_range as u32;
                vui.colourDescriptionPresentFlag = 1;
                vui.colourPrimaries = color.color_primaries as u32;
                vui.transferCharacteristics = color.transfer_characteristics as u32;
                vui.colourMatrix = color.matrix_coefficients as u32;
            }
            Codec::AV1 => {
                let av1 = &mut nv.encodeCodecConfig.av1Config;
                av1.idrPeriod = gop_length(config);
                av1.maxNumRefFramesInDPB = config.max_reference_frames.min(7);
                av1.numFwdRefs = references(config);
                av1.set_repeatSeqHdr(1);
                av1.set_chromaFormatIDC(1);
                av1.set_outputAnnexBFormat(0);
                av1.inputBitDepth = depth;
                av1.outputBitDepth = depth;
                av1.colorPrimaries = color.color_primaries as u32;
                av1.transferCharacteristics = color.transfer_characteristics as u32;
                av1.matrixCoefficients = color.matrix_coefficients as u32;
                av1.colorRange = color.full_range as u32;
            }
            Codec::H264 => unreachable!("create refuses H.264"),
        }
    }
}

impl Session {
    /// Open the NVENC session and initialise it for `config`.
    fn open(&mut self, codec: sys::GUID, config: &EncodeConfig) -> Result<()> {
        let libs = self.libs.clone();
        let _current = Current::push(&libs, self.context)?;
        let mut open: sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS = unsafe { std::mem::zeroed() };
        open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        open.deviceType = sys::NV_ENC_DEVICE_TYPE_CUDA;
        open.device = self.context as *mut c_void;
        open.apiVersion = NVENCAPI_VERSION;
        nv_check(
            unsafe { nv!(libs, nvEncOpenEncodeSessionEx)(&mut open, &mut self.encoder) },
            "nvEncOpenEncodeSessionEx",
        )?;

        // A GPU without this codec's encoder cannot take this stream at all.
        let mut count = 0;
        nv_check(
            unsafe { nv!(libs, nvEncGetEncodeGUIDCount)(self.encoder, &mut count) },
            "nvEncGetEncodeGUIDCount",
        )?;
        let mut guids = vec![
            sys::GUID {
                Data1: 0,
                Data2: 0,
                Data3: 0,
                Data4: [0; 8]
            };
            count as usize
        ];
        let mut listed = 0;
        nv_check(
            unsafe {
                nv!(libs, nvEncGetEncodeGUIDs)(self.encoder, guids.as_mut_ptr(), count, &mut listed)
            },
            "nvEncGetEncodeGUIDs",
        )?;
        let same = |a: &sys::GUID, b: &sys::GUID| {
            (a.Data1, a.Data2, a.Data3, a.Data4) == (b.Data1, b.Data2, b.Data3, b.Data4)
        };
        if !guids[..listed as usize]
            .iter()
            .any(|guid| same(guid, &codec))
        {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "NVENC: this GPU does not encode {:?}",
                config.codec
            )));
        }

        let preset_guid = preset(config.quality_level);
        let tuning_info = tuning(config.encoder_tuning_mode);
        let mut preset: sys::NV_ENC_PRESET_CONFIG = unsafe { std::mem::zeroed() };
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        nv_check(
            unsafe {
                nv!(libs, nvEncGetEncodePresetConfigEx)(
                    self.encoder,
                    codec,
                    preset_guid,
                    tuning_info,
                    &mut preset,
                )
            },
            "nvEncGetEncodePresetConfigEx",
        )?;

        let encoder = self.encoder;
        let (width, height) = (self.width, self.height);
        let params = self.params.get_mut().expect("params lock");
        *params.config = preset.presetCfg;
        let nv = &mut *params.config;
        nv.profileGUID = match (config.codec, config.bit_depth) {
            (Codec::AV1, _) => NV_ENC_AV1_PROFILE_MAIN_GUID,
            (_, BitDepth::Ten) => NV_ENC_HEVC_PROFILE_MAIN10_GUID,
            _ => NV_ENC_HEVC_PROFILE_MAIN_GUID,
        };
        nv.gopLength = gop_length(config);
        nv.frameIntervalP = 1;
        apply(nv, config);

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
        init.tuningInfo = tuning_info;
        init.encodeConfig = config_pointer;
        init.set_splitEncodeMode(split_mode());
        nv_check(
            unsafe { nv!(libs, nvEncInitializeEncoder)(encoder, init) },
            "nvEncInitializeEncoder",
        )
    }

    /// A slot: an exportable buffer of `size` bytes, mapped into CUDA and
    /// registered with NVENC, and a bitstream buffer.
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
        let fd = unsafe {
            memory_fd.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(slot.memory)
                    .handle_type(handle_type),
            )
        }
        .map_err(PixelForgeError::vk("vkGetMemoryFdKHR"))?;

        let libs = &self.libs;
        let _current = Current::push(libs, self.context)?;
        let mut handle: cuda::CUDA_EXTERNAL_MEMORY_HANDLE_DESC = unsafe { std::mem::zeroed() };
        handle.type_ = cuda::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
        handle.handle.fd = fd;
        handle.size = requirements.size;
        handle.flags = cuda::CUDA_EXTERNAL_MEMORY_DEDICATED;
        let imported = unsafe { cu!(libs, import_external_memory)(&mut slot.cuda_memory, &handle) };
        if imported != cuda::CUDA_SUCCESS {
            // CUDA takes the fd only on success.
            unsafe { close_fd(fd) };
            return cu_check(libs, imported, "cuImportExternalMemory");
        }
        let mut mapping: cuda::CUDA_EXTERNAL_MEMORY_BUFFER_DESC = unsafe { std::mem::zeroed() };
        mapping.size = size;
        cu_check(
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
        nv_check(
            unsafe { nv!(libs, nvEncRegisterResource)(self.encoder, &mut register) },
            "nvEncRegisterResource",
        )?;
        slot.registered = register.registeredResource;

        let mut bitstream: sys::NV_ENC_CREATE_BITSTREAM_BUFFER = unsafe { std::mem::zeroed() };
        bitstream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        nv_check(
            unsafe { nv!(libs, nvEncCreateBitstreamBuffer)(self.encoder, &mut bitstream) },
            "nvEncCreateBitstreamBuffer",
        )?;
        slot.bitstream = bitstream.bitstreamBuffer;
        Ok(())
    }

    /// Free what `make_slot` made of a slot, in reverse.
    fn free_slot(&self, slot: &Slot) {
        let libs = &self.libs;
        match Current::push(libs, self.context) {
            // Destroying them needs the context current.
            Err(e) => tracing::warn!("NVENC: leaking a slot's CUDA and NVENC resources: {e}"),
            Ok(current) => {
                unsafe {
                    if !slot.bitstream.is_null() {
                        nv!(libs, nvEncDestroyBitstreamBuffer)(self.encoder, slot.bitstream);
                    }
                    if !slot.registered.is_null() {
                        nv!(libs, nvEncUnregisterResource)(self.encoder, slot.registered);
                    }
                    // CUDA's interop guide: a mapped buffer is freed with
                    // cuMemFree, before its external memory is destroyed.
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

    /// Wait until no queued encode reads `slot`.
    fn wait_free(&self, slot: usize) {
        let busy = self.busy.lock().expect("busy lock");
        let _free = self
            .idle
            .wait_while(busy, |busy| busy[slot] > 0)
            .expect("busy lock");
    }

    /// One encode of `slot` is done.
    fn release(&self, slot: usize) {
        self.busy.lock().expect("busy lock")[slot] -= 1;
        self.idle.notify_all();
    }

    /// Encode the frame in `job`'s slot and read its bitstream back.
    fn encode(&self, job: &Job) -> Result<EncodedPacket> {
        let libs = &self.libs;
        let _params = self.params.lock().expect("params lock");
        let _current = Current::push(libs, self.context)?;
        let slot = &self.slots[job.slot];
        let mut map: sys::NV_ENC_MAP_INPUT_RESOURCE = unsafe { std::mem::zeroed() };
        map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map.registeredResource = slot.registered;
        nv_check(
            unsafe { nv!(libs, nvEncMapInputResource)(self.encoder, &mut map) },
            "nvEncMapInputResource",
        )?;
        let started = Instant::now();
        let result = self.encode_mapped(job, slot, &map);
        unsafe { nv!(libs, nvEncUnmapInputResource)(self.encoder, map.mappedResource) };
        let (data, frame_type) = result?;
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

    fn encode_mapped(
        &self,
        job: &Job,
        slot: &Slot,
        map: &sys::NV_ENC_MAP_INPUT_RESOURCE,
    ) -> Result<(Vec<u8>, FrameType)> {
        let libs = &self.libs;
        let mut picture: sys::NV_ENC_PIC_PARAMS = unsafe { std::mem::zeroed() };
        picture.version = NV_ENC_PIC_PARAMS_VER;
        picture.inputWidth = self.width;
        picture.inputHeight = self.height;
        picture.inputPitch = self.pitch;
        picture.encodePicFlags = job.flags;
        picture.inputTimeStamp = job.pts;
        picture.inputBuffer = map.mappedResource;
        picture.outputBitstream = slot.bitstream;
        picture.bufferFmt = map.mappedBufferFmt;
        picture.pictureStruct = sys::NV_ENC_PIC_STRUCT_FRAME;
        nv_check(
            unsafe { nv!(libs, nvEncEncodePicture)(self.encoder, &mut picture) },
            "nvEncEncodePicture",
        )?;
        let mut lock: sys::NV_ENC_LOCK_BITSTREAM = unsafe { std::mem::zeroed() };
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = slot.bitstream;
        // Waits for the encode.
        nv_check(
            unsafe { nv!(libs, nvEncLockBitstream)(self.encoder, &mut lock) },
            "nvEncLockBitstream",
        )?;
        let data = unsafe {
            std::slice::from_raw_parts(
                lock.bitstreamBufferPtr as *const u8,
                lock.bitstreamSizeInBytes as usize,
            )
        }
        .to_vec();
        let frame_type = match lock.pictureType {
            sys::NV_ENC_PIC_TYPE_IDR => FrameType::Idr,
            sys::NV_ENC_PIC_TYPE_I => FrameType::I,
            sys::NV_ENC_PIC_TYPE_B => FrameType::B,
            _ => FrameType::P,
        };
        nv_check(
            unsafe { nv!(libs, nvEncUnlockBitstream)(self.encoder, slot.bitstream) },
            "nvEncUnlockBitstream",
        )?;
        if data.is_empty() {
            return Err(PixelForgeError::Driver("NVENC wrote no bytes".to_string()));
        }
        Ok((data, frame_type))
    }

    /// Drop the frame shown as `pts` and every frame predicted from it from
    /// the references.
    fn invalidate(&self, pts: u64) -> Result<()> {
        let libs = &self.libs;
        let _params = self.params.lock().expect("params lock");
        let _current = Current::push(libs, self.context)?;
        nv_check(
            unsafe { nv!(libs, nvEncInvalidateRefFrames)(self.encoder, pts) },
            "nvEncInvalidateRefFrames",
        )
    }

    /// Hand the session `config`'s rate control, frame rate and colour;
    /// with `idr`, start again from a key frame.
    fn reconfigure(&self, config: &EncodeConfig, idr: bool) -> Result<()> {
        let libs = &self.libs;
        let mut params = self.params.lock().expect("params lock");
        apply(&mut params.config, config);
        params.init.frameRateNum = config.frame_rate.numerator;
        params.init.frameRateDen = config.frame_rate.denominator;
        let config_pointer: *mut sys::NV_ENC_CONFIG = &mut *params.config;
        params.init.encodeConfig = config_pointer;
        let mut reconfigure: sys::NV_ENC_RECONFIGURE_PARAMS = unsafe { std::mem::zeroed() };
        reconfigure.version = NV_ENC_RECONFIGURE_PARAMS_VER;
        reconfigure.reInitEncodeParams = *params.init;
        reconfigure.set_forceIDR(idr as u32);
        reconfigure.set_resetEncoder(idr as u32);
        let _current = Current::push(libs, self.context)?;
        nv_check(
            unsafe { nv!(libs, nvEncReconfigureEncoder)(self.encoder, &mut reconfigure) },
            "nvEncReconfigureEncoder",
        )
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        for slot in &self.slots {
            self.free_slot(slot);
        }
        let libs = self.libs.clone();
        if !self.encoder.is_null()
            && let Ok(_current) = Current::push(&libs, self.context)
        {
            unsafe { nv!(libs, nvEncDestroyEncoder)(self.encoder) };
        }
        if !self.context.is_null() {
            unsafe { cu!(libs, primary_ctx_release)(self.device) };
        }
    }
}

/// `close(2)`, for an fd CUDA did not take.
unsafe fn close_fd(fd: i32) {
    unsafe extern "C" {
        fn close(fd: i32) -> i32;
    }
    unsafe { close(fd) };
}
