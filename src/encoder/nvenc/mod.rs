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
use config::{dpb_capacity, validate_static};
use session::{EncodeJob, SLOTS, Session};

/// Commands processed in strict FIFO submission order on the NVENC worker.
enum Command {
    Encode {
        job: EncodeJob,
        reply: oneshot::Sender<Result<EncodedPacket>>,
    },
    Invalidate {
        lost: std::ops::Range<u64>,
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
        Self::create_with_sync(context, config, plan, true)
    }

    fn create_with_sync(
        context: VideoContext,
        config: EncodeConfig,
        plan: &Plan,
        enable_external_sync: bool,
    ) -> Result<Self> {
        let validated = validate_static(&context, &config, plan)?;
        let session = Arc::new(Session::create_with_sync(
            context.clone(),
            &config,
            &validated,
            enable_external_sync,
        )?);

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
        let periodic_idr = self.config.gop_size > 0
            && self.submitted > self.last_idr
            && self.submitted - self.last_idr >= u64::from(self.config.gop_size);
        let idr = std::mem::take(&mut self.idr_pending) || periodic_idr;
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

    fn send_invalidate(&self, lost: std::ops::Range<u64>) -> Result<()> {
        let (tx, rx) = mpsc::sync_channel(1);
        let cmd = Command::Invalidate { lost, reply: tx };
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
        // Retire through VideoContext so any caller holding a repeat future's
        // `source_released()` timeline point does not wait on a destroyed handle.
        self.session.vulkan.retire_semaphore(self.done.semaphore);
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
        if !self.session.caps.supports_ref_invalidation || self.idr_pending {
            self.idr_pending = true;
            return false;
        }
        // NVENC drops every invalidated frame and anything predicted from it,
        // predicting the next frame from an older surviving reference in its DPB.
        let window = u64::from(dpb_capacity(
            self.config.codec,
            self.config.max_reference_frames,
        ));
        let oldest = self.last_idr.max(self.submitted.saturating_sub(window));
        let survives = first_lost_display_order > oldest
            && first_lost_display_order < self.submitted
            && self
                .send_invalidate(first_lost_display_order..self.submitted)
                .is_ok();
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
    fn set_rate_control(&mut self, rate_control: RateControl) -> Result<()> {
        let mut next = self.config.clone();
        next.rate_control = rate_control;
        self.send_reconfigure(next, false)?;
        self.config.rate_control = rate_control;
        Ok(())
    }
    fn set_frame_rate(&mut self, frame_rate: FrameRate, virtual_buffer_size_ms: u32) -> Result<()> {
        let mut next = self.config.clone();
        next.frame_rate = frame_rate;
        next.virtual_buffer_size_ms = virtual_buffer_size_ms;
        self.send_reconfigure(next, false)?;
        self.config.frame_rate = frame_rate;
        self.config.virtual_buffer_size_ms = virtual_buffer_size_ms;
        Ok(())
    }
}

/// Ensures a pipeline slot is released even if an encode call unwinds.
struct SlotGuard<'a> {
    session: &'a Session,
    slot: usize,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.session.release(self.slot);
    }
}

/// The worker: process encodes, invalidations, and reconfigures in submission order.
fn run(session: Arc<Session>, commands: mpsc::Receiver<Command>) {
    for cmd in commands {
        match cmd {
            Command::Encode { job, reply } => {
                let _release = SlotGuard {
                    session: &session,
                    slot: job.slot,
                };
                let result = session.encode(&job);
                // Resolve the future before `_release` drops so a flush that
                // sees the slot free finds every future already resolved.
                let _ = reply.send(result);
            }
            Command::Invalidate { lost, reply } => {
                let _ = reply.send(session.invalidate(lost));
            }
            Command::Reconfigure { config, idr, reply } => {
                let _ = reply.send(session.reconfigure(&config, idr));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VideoContextBuilder;
    use crate::converter::{ColorConverter, ColorSpec, RgbFormat};
    use crate::decoder::{DecodeConfig, Decoder, FramePoll};
    use crate::encoder::input::SourceOwnership;
    use crate::encoder::{BitDepth, EncodeConfig, EncoderBackend, RgbSource, Source};
    use crate::test_source::create_src_image;

    /// Exercises the CPU semaphore fallback path (`external_sync = None`)
    /// against real NVENC and a real decoder.
    #[test]
    #[ignore = "requires an NVIDIA GPU with NVENC"]
    fn cpu_wait_fallback_encodes_cleanly() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::test_logging::init();
        let context = VideoContextBuilder::new()
            .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
            .require_encode(Codec::H265)
            .require_decode(Codec::H265)
            .build()?;
        let config = EncodeConfig::h265(320, 240)
            .with_bit_depth(BitDepth::Eight)
            .with_rate_control(RateControl::Cqp { qp: 22 })
            .with_source(Source::Rgb(RgbSource::new(
                RgbFormat::BGRA,
                ColorSpec::Srgb,
            )))
            .with_backend(EncoderBackend::Nvenc);
        let plan = crate::encoder::source::plan(&context, &config)?;
        let mut encoder =
            match NvencEncoder::create_with_sync(context.clone(), config, &plan, false) {
                Ok(enc) => enc,
                Err(PixelForgeError::NoSuitableDevice(_)) => return Ok(()),
                Err(e) => return Err(e.into()),
            };
        assert!(encoder.session.external_semaphore().is_none());
        let mut converter = ColorConverter::new(context.clone(), plan.converter.unwrap())?;

        let mut stream = Vec::new();
        for n in 0..4u32 {
            let mut bgra = Vec::with_capacity(320 * 240 * 4);
            for y in 0..240u32 {
                for x in 0..320u32 {
                    bgra.extend_from_slice(&[
                        ((y + n) * 3) as u8,
                        ((x + n * 3) * 2) as u8,
                        (x ^ y) as u8,
                        255,
                    ]);
                }
            }
            let src = unsafe { create_src_image(&context, 320, 240, &bgra)? };
            let ConversionTarget::Buffer { buffer, signal } = encoder.conversion_target() else {
                unreachable!()
            };
            assert!(signal.is_none());
            let converted = converter.convert_into_buffer(
                src.image,
                SourceOwnership {
                    old_layout: vk::ImageLayout::GENERAL,
                    acquire_from: None,
                    release_to: None,
                    final_layout: vk::ImageLayout::GENERAL,
                },
                buffer,
                &[],
                &[],
            )?;
            let future = encoder.encode_frame(
                FrameInput::InPlace,
                FrameSync {
                    waits: vec![converted.wait_info()],
                    release_signals: Vec::new(),
                },
            )?;
            let packet = pollster::block_on(future)?;
            assert_eq!(packet.pts, u64::from(n));
            stream.extend_from_slice(&packet.data);
            context.wait_point(converted)?;
        }
        encoder.flush()?;
        let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::H265).with_byte_stream())?;
        let mut decoded = 0usize;
        decoder.decode(&stream, 0)?;
        while let FramePoll::Frame(_) = decoder.try_next_frame()? {
            decoded += 1;
        }
        decoder.finish()?;
        while pollster::block_on(decoder.next_frame())?.is_some() {
            decoded += 1;
        }
        assert_eq!(decoded, 4, "all CPU-wait fallback frames decode");
        Ok(())
    }

    /// A repeat future's `source_released` point stays waitable after the
    /// encoder is dropped: `NvencEncoder::drop` retires its semaphore
    /// through `VideoContext` instead of destroying it.
    #[test]
    #[ignore = "requires an NVIDIA GPU with NVENC"]
    fn dropped_encoder_keeps_repeat_semaphore_valid()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::test_logging::init();
        let context = VideoContextBuilder::new()
            .require_encode(Codec::H265)
            .build()?;
        let config = EncodeConfig::h265(320, 240)
            .with_bit_depth(BitDepth::Eight)
            .with_rate_control(RateControl::Cqp { qp: 22 })
            .with_source(Source::Rgb(RgbSource::new(
                RgbFormat::BGRA,
                ColorSpec::Srgb,
            )))
            .with_backend(EncoderBackend::Nvenc);
        let plan = crate::encoder::source::plan(&context, &config)?;
        let mut encoder =
            match NvencEncoder::create_with_sync(context.clone(), config, &plan, false) {
                Ok(enc) => enc,
                Err(PixelForgeError::NoSuitableDevice(_)) => return Ok(()),
                Err(e) => return Err(e.into()),
            };
        let mut converter = ColorConverter::new(context.clone(), plan.converter.unwrap())?;
        let mut bgra = vec![0u8; 320 * 240 * 4];
        for pixel in bgra.as_chunks_mut::<4>().0 {
            pixel.copy_from_slice(&[128, 128, 128, 255]);
        }
        let src = unsafe { create_src_image(&context, 320, 240, &bgra)? };
        let ConversionTarget::Buffer { buffer, .. } = encoder.conversion_target() else {
            unreachable!()
        };
        let converted = converter.convert_into_buffer(
            src.image,
            SourceOwnership {
                old_layout: vk::ImageLayout::GENERAL,
                acquire_from: None,
                release_to: None,
                final_layout: vk::ImageLayout::GENERAL,
            },
            buffer,
            &[],
            &[],
        )?;
        let future = encoder.encode_frame(
            FrameInput::InPlace,
            FrameSync {
                waits: vec![converted.wait_info()],
                release_signals: Vec::new(),
            },
        )?;
        let _ = pollster::block_on(future)?;
        let released = EncoderApi::repeat_frame(&mut encoder, 0)?.source_released();
        drop(encoder);
        context.wait_point(released)?;
        Ok(())
    }

    /// The default creation path takes GPU-side external timeline sync
    /// where the device exports timeline `OPAQUE_FD` semaphores.
    #[test]
    #[ignore = "requires an NVIDIA GPU with NVENC"]
    fn external_sync_is_enabled_by_default() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        crate::test_logging::init();
        let context = VideoContextBuilder::new()
            .require_encode(Codec::H265)
            .build()?;
        let config = EncodeConfig::h265(320, 240).with_backend(EncoderBackend::Nvenc);
        let plan = crate::encoder::source::plan(&context, &config)?;
        match NvencEncoder::create_with_sync(context, config, &plan, true) {
            Ok(encoder) => {
                assert!(
                    encoder.session.external_semaphore().is_some(),
                    "timeline OPAQUE_FD export should enable GPU sync"
                );
                Ok(())
            }
            Err(PixelForgeError::NoSuitableDevice(_)) => Ok(()),
            Err(e) => Err(e.into()),
        }
    }
}
