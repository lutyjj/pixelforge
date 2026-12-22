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
//! buffer and signals an external timeline semaphore (when supported) so the
//! CUDA stream waits on the GPU. A single FIFO worker thread executes every
//! encode, reference invalidation, and reconfigure strictly in submission
//! order. The driver libraries are loaded when the first encoder is made, as
//! FFmpeg loads them, so a build with the feature runs where they are missing:
//! [`NvencEncoder::create`] returns [`PixelForgeError::NoSuitableDevice`], and
//! `EncoderBackend::Auto` takes Vulkan Video.

mod config;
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
mod session;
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

use std::sync::{Arc, mpsc};
use std::time::Instant;

use ash::vk;
use ash::vk::TaggedStructure as _;
use futures_channel::oneshot;

use super::api::{ConversionTarget, EncoderApi};
use super::input::{FrameInput, FrameSync};
use super::source::Plan;
use super::{
    Codec, EncodeConfig, EncodeFuture, EncodedPacket, EncoderBackend, FrameRate, RateControl,
    StreamColor,
};
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::vulkan::VideoContext;
use config::validate_static;
use session::{EncodeJob, SLOTS, Session};

/// Commands processed in strict FIFO submission order on the NVENC worker.
enum Command {
    Encode {
        job: EncodeJob,
        reply: oneshot::Sender<Result<EncodedPacket>>,
    },
    Invalidate {
        pts: u64,
        reply: mpsc::SyncSender<Result<()>>,
    },
    Reconfigure {
        config: EncodeConfig,
        idr: bool,
        reply: mpsc::SyncSender<Result<()>>,
    },
}

/// The [`EncoderApi`] implementation backed by NVENC.
pub(crate) struct NvencEncoder {
    session: Arc<Session>,
    config: EncodeConfig,
    next: usize,
    submitted: u64,
    /// Monotonic signal counter for the optional external timeline semaphore.
    external_signal_value: u64,
    /// Pending GPU timeline value signaled by `conversion_target()` for the
    /// upcoming `encode_frame()` call.
    pending_gpu_wait: Option<u64>,
    idr_pending: bool,
    /// The next frame is the first after an invalidation that left a
    /// reference: see `EncodedPacket::is_recovery_frame`.
    recovery_pending: bool,
    /// The frame the last key frame was, which no frame before it outlives
    /// as a reference.
    last_idr: u64,
    commands: Option<mpsc::Sender<Command>>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// A timeline that stays at 0: where a repeat's future is released,
    /// since a repeat reads no caller source.
    done: TimelinePoint,
}

impl NvencEncoder {
    /// Create an NVENC encoder for `config`, or return why NVENC cannot encode it.
    pub(crate) fn create(context: VideoContext, config: EncodeConfig, plan: &Plan) -> Result<Self> {
        let validated = validate_static(&context, &config, plan)?;
        let session = Arc::new(Session::create(context.clone(), &config, &validated)?);

        // Create the Vulkan timeline semaphore before spawning the worker so a
        // semaphore creation error cannot leave a detached thread behind.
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

        let (commands, queue) = mpsc::channel();
        let worker_session = session.clone();
        let worker = match std::thread::Builder::new()
            .name("pixelforge-nvenc".to_string())
            .spawn(move || run(worker_session, queue))
        {
            Ok(handle) => handle,
            Err(source) => {
                unsafe { context.device().destroy_semaphore(semaphore, None) };
                return Err(PixelForgeError::Io {
                    what: "spawning the NVENC thread",
                    source,
                });
            }
        };

        let name = match config.codec {
            Codec::H265 => "H.265",
            _ => "AV1",
        };
        tracing::info!(
            "Creating {name} encoder: {}x{}, chroma_format={:?}, on NVENC (split mode {}, gpu_sync={})",
            validated.width,
            validated.height,
            config.chroma_format,
            validated.split_mode,
            session.external_semaphore().is_some(),
        );
        Ok(Self {
            session,
            config,
            next: 0,
            submitted: 0,
            external_signal_value: 0,
            pending_gpu_wait: None,
            idr_pending: true,
            recovery_pending: false,
            last_idr: 0,
            commands: Some(commands),
            worker: Some(worker),
            done: TimelinePoint::new(semaphore, 0),
        })
    }

    /// Queue an encode of `slot` onto the ordered FIFO worker.
    fn queue(
        &mut self,
        slot: usize,
        gpu_wait_value: Option<u64>,
        cpu_waits: Vec<TimelinePoint>,
    ) -> Result<EncodeFuture> {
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
        self.session.mark_busy(slot);
        let cmd = Command::Encode {
            job: EncodeJob {
                slot,
                gpu_wait_value,
                cpu_waits,
                flags,
                recovery,
                pts: self.submitted,
                queued: Instant::now(),
            },
            reply,
        };
        let sent = self
            .commands
            .as_ref()
            .is_some_and(|tx| tx.send(cmd).is_ok());
        if !sent {
            self.session.release(slot);
            return Err(PixelForgeError::Cancelled);
        }
        self.submitted += 1;
        Ok(EncodeFuture::new(rx, self.done))
    }

    /// Send a synchronous control command through the FIFO worker so it runs
    /// strictly after every previously queued encode.
    fn send_reconfigure(&self, config: EncodeConfig, idr: bool) -> Result<()> {
        let (tx, rx) = mpsc::sync_channel(1);
        let cmd = Command::Reconfigure {
            config,
            idr,
            reply: tx,
        };
        let sent = self
            .commands
            .as_ref()
            .is_some_and(|cmds| cmds.send(cmd).is_ok());
        if !sent {
            return Err(PixelForgeError::Cancelled);
        }
        rx.recv().map_err(|_| PixelForgeError::Cancelled)?
    }

    fn send_invalidate(&self, pts: u64) -> Result<()> {
        let (tx, rx) = mpsc::sync_channel(1);
        let cmd = Command::Invalidate { pts, reply: tx };
        let sent = self
            .commands
            .as_ref()
            .is_some_and(|cmds| cmds.send(cmd).is_ok());
        if !sent {
            return Err(PixelForgeError::Cancelled);
        }
        rx.recv().map_err(|_| PixelForgeError::Cancelled)?
    }
}

impl Drop for NvencEncoder {
    fn drop(&mut self) {
        // Closing the channel lets the worker finish queued commands and exit.
        drop(self.commands.take());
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
    fn backend(&self) -> EncoderBackend {
        EncoderBackend::Nvenc
    }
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
        let signal = self.session.external_semaphore().map(|sem| {
            self.external_signal_value += 1;
            let value = self.external_signal_value;
            self.pending_gpu_wait = Some(value);
            vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        });
        ConversionTarget::Buffer {
            buffer: self.session.slots[self.next].buffer,
            signal,
        }
    }
    fn encode_frame(&mut self, input: FrameInput, sync: FrameSync) -> Result<EncodeFuture> {
        let gpu_wait = self.pending_gpu_wait.take();
        if !matches!(input, FrameInput::InPlace) || !sync.release_signals.is_empty() {
            return Err(PixelForgeError::InvalidInput(
                "NVENC encodes only frames the colour converter wrote".to_string(),
            ));
        }
        let cpu_waits = sync
            .waits
            .iter()
            .map(|wait| TimelinePoint::new(wait.semaphore, wait.value))
            .collect();
        let slot = self.next;
        let future = self.queue(slot, gpu_wait, cpu_waits)?;
        self.next = (slot + 1) % SLOTS;
        Ok(future)
    }
    fn repeat_frame(&mut self, last: usize) -> Result<EncodeFuture> {
        // The slot already holds the frame and the FIFO worker already ordered
        // its initial conversion wait before this repeat runs.
        self.queue(last, None, Vec::new())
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
        if !self.session.caps.supports_ref_invalidation {
            self.idr_pending = true;
            return false;
        }
        // NVENC drops the lost frame and every frame predicted from it, and
        // predicts the next one from an older reference in its DPB, which
        // holds the last `max_reference_frames` frames since the key frame.
        let window = u64::from(self.config.max_reference_frames.max(1));
        let oldest = self.last_idr.max(self.submitted.saturating_sub(window));
        let survives = first_lost_display_order > oldest
            && first_lost_display_order < self.submitted
            && self.send_invalidate(first_lost_display_order).is_ok();
        if survives {
            self.recovery_pending = true;
        } else {
            self.idr_pending = true;
        }
        survives
    }
    fn acknowledge_reference(&mut self, _display_order: u64) {}
    fn set_color(&mut self, color: StreamColor) -> Result<()> {
        let mut next = self.config.clone();
        next.color = color;
        self.send_reconfigure(next, true)?;
        self.config.color = color;
        self.idr_pending = true;
        Ok(())
    }
    fn set_rate_control(&mut self, rate_control: RateControl) {
        let mut next = self.config.clone();
        next.rate_control = rate_control;
        match self.send_reconfigure(next, false) {
            Ok(()) => self.config.rate_control = rate_control,
            Err(e) => tracing::warn!("NVENC: the new rate control did not take: {e}"),
        }
    }
    fn set_frame_rate(&mut self, frame_rate: FrameRate, virtual_buffer_size_ms: u32) {
        let mut next = self.config.clone();
        next.frame_rate = frame_rate;
        next.virtual_buffer_size_ms = virtual_buffer_size_ms;
        match self.send_reconfigure(next, false) {
            Ok(()) => {
                self.config.frame_rate = frame_rate;
                self.config.virtual_buffer_size_ms = virtual_buffer_size_ms;
            }
            Err(e) => tracing::warn!("NVENC: the new frame rate did not take: {e}"),
        }
    }
}

/// The worker: process encodes, invalidations, and reconfigures in submission order.
fn run(session: Arc<Session>, commands: mpsc::Receiver<Command>) {
    for cmd in commands {
        match cmd {
            Command::Encode { job, reply } => {
                let slot = job.slot;
                let result = session.encode(&job);
                // Resolve the future before releasing the slot so a flush that
                // sees the slot free finds every future already resolved.
                let _ = reply.send(result);
                session.release(slot);
            }
            Command::Invalidate { pts, reply } => {
                let _ = reply.send(session.invalidate(pts));
            }
            Command::Reconfigure { config, idr, reply } => {
                let _ = reply.send(session.reconfigure(&config, idr));
            }
        }
    }
}
