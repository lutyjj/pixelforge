//! The NVENC backend: RGB frames that the colour converter writes and NVENC
//! encodes as H.265 and AV1, against the same frames through Vulkan Video.
//! Each test skips where NVENC cannot encode at all: a device that is not
//! NVIDIA, or a driver without CUDA or NVENC.
#![cfg(feature = "nvenc")]

#[allow(dead_code)]
mod common;
use common::decode_stream;
use common::source::{SrcImage, create_src_image};

use ash::vk;
use pixelforge::decoder::{DecodeConfig, Decoder};
use pixelforge::{
    BitDepth, Codec, ColorRange, ColorSpec, EncodeConfig, EncodedPacket, Encoder, EncoderBackend,
    EncoderTuningMode, Frame, FrameRate, FrameType, Handoff, PixelForgeError, RateControl,
    RgbFormat, RgbSource, Source, SourceImage, StreamColor, VideoContext, VideoContextBuilder,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const FRAMES: u32 = 8;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn context(codec: Codec) -> Result<VideoContext, Box<dyn std::error::Error>> {
    common::init_logging();
    Ok(VideoContextBuilder::new()
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .require_encode(codec)
        .require_decode(codec)
        .build()?)
}

fn config(codec: Codec, depth: BitDepth, backend: EncoderBackend) -> EncodeConfig {
    EncodeConfig::new(codec, WIDTH, HEIGHT)
        .with_rate_control(RateControl::Cqp {
            qp: if codec == Codec::AV1 { 80 } else { 22 },
        })
        .with_frame_rate(30, 1)
        .with_bit_depth(depth)
        .with_gop_size(0)
        .with_source(Source::Rgb(RgbSource::new(
            RgbFormat::BGRA,
            ColorSpec::Srgb,
        )))
        .with_color(StreamColor::default())
        .with_backend(backend)
}

/// A BGRA frame that moves with `n`.
fn moving_frame(n: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (sx, sy) = (x + n * 3, y + n);
            data.extend_from_slice(&[(sy * 3) as u8, (sx * 2 + sy) as u8, (sx ^ sy) as u8, 255]);
        }
    }
    data
}

/// Encode frame `n` and wait for its packet. The source lives until then.
fn encode_frame(
    context: &VideoContext,
    encoder: &mut Encoder,
    n: u32,
) -> Result<EncodedPacket, Box<dyn std::error::Error>> {
    let src: SrcImage = unsafe { create_src_image(context, WIDTH, HEIGHT, &moving_frame(n))? };
    let image = SourceImage::new(
        context,
        src.image,
        Handoff::Device {
            layout: vk::ImageLayout::GENERAL,
        },
    )?;
    Ok(pollster::block_on(encoder.submit(Frame::image(&image))?)?)
}

/// An NVENC encoder for `config`, or `None` where NVENC cannot encode here.
fn nvenc(
    context: &VideoContext,
    config: EncodeConfig,
    test: &str,
) -> Result<Option<Encoder>, Box<dyn std::error::Error>> {
    match Encoder::new(context.clone(), config) {
        Ok(encoder) => Ok(Some(encoder)),
        Err(PixelForgeError::NoSuitableDevice(why)) => {
            eprintln!("skipping {test}: {why}");
            Ok(None)
        }
        Err(e) => Err(e.into()),
    }
}

fn unpack_plane(plane: &[u8], depth: BitDepth) -> Vec<u16> {
    match depth {
        BitDepth::Ten => plane
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| u16::from_le_bytes(*s) >> 6)
            .collect(),
        _ => plane.iter().map(|&s| u16::from(s)).collect(),
    }
}

/// One decoded frame: luma and interleaved chroma, as samples.
type DecodedPlanes = (Vec<u16>, Vec<u16>);

/// The luma and interleaved chroma of every frame in `stream`, as samples.
fn decode_yuv(
    context: &VideoContext,
    codec: Codec,
    depth: BitDepth,
    stream: &[u8],
) -> Result<Vec<DecodedPlanes>, Box<dyn std::error::Error>> {
    let mut readback = pixelforge::YuvDownloader::new(context)?;
    let mut decoder = Decoder::new(context.clone(), DecodeConfig::new(codec).with_byte_stream())?;
    let mut frames = Vec::new();
    decode_stream(&mut decoder, stream, |frame| {
        let dl = readback.download(&frame)?;
        frames.push((unpack_plane(&dl.y, depth), unpack_plane(&dl.uv, depth)));
        Ok(())
    })?;
    Ok(frames)
}

fn psnr(a: &[u16], b: &[u16], peak: f64) -> f64 {
    let mse = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (peak * peak / mse).log10()
    }
}

/// NVENC encodes what the converter writes: its frames decode to what the
/// same frames through Vulkan Video decode to (luma and chroma), for both
/// codecs and depths.
#[test]
#[ignore = "requires an NVIDIA GPU with NVENC"]
fn nvenc_matches_vulkan_video() -> TestResult {
    for codec in [Codec::H265, Codec::AV1] {
        for depth in [BitDepth::Eight, BitDepth::Ten] {
            let context = context(codec)?;
            let Some(mut encoder) = nvenc(
                &context,
                config(codec, depth, EncoderBackend::Nvenc),
                "nvenc_matches_vulkan_video",
            )?
            else {
                return Ok(());
            };
            assert_eq!(encoder.backend(), EncoderBackend::Nvenc);
            let mut vulkan = Encoder::new(
                context.clone(),
                config(codec, depth, EncoderBackend::Vulkan),
            )?;
            let (mut ours, mut theirs) = (Vec::new(), Vec::new());
            for n in 0..FRAMES {
                let packet = encode_frame(&context, &mut encoder, n)?;
                assert_eq!(packet.pts, u64::from(n), "{codec:?} {depth:?} pts");
                if n == 0 {
                    assert_eq!(
                        packet.frame_type,
                        FrameType::Idr,
                        "{codec:?} {depth:?} first frame"
                    );
                }
                ours.extend_from_slice(&packet.data);
                theirs.extend_from_slice(&encode_frame(&context, &mut vulkan, n)?.data);
            }
            let peak = if depth == BitDepth::Ten {
                1023.0
            } else {
                255.0
            };
            let ours = decode_yuv(&context, codec, depth, &ours)?;
            let theirs = decode_yuv(&context, codec, depth, &theirs)?;
            assert_eq!(ours.len(), FRAMES as usize, "{codec:?} {depth:?} frames");
            assert_eq!(theirs.len(), FRAMES as usize, "{codec:?} {depth:?} frames");
            for (n, ((ay, auv), (by, buv))) in ours.iter().zip(&theirs).enumerate() {
                let py = psnr(ay, by, peak);
                let puv = psnr(auv, buv, peak);
                assert!(
                    py > 35.0,
                    "{codec:?} {depth:?} frame {n} Y: PSNR {py:.1} dB"
                );
                assert!(
                    puv > 35.0,
                    "{codec:?} {depth:?} frame {n} UV: PSNR {puv:.1} dB"
                );
            }
        }
    }
    Ok(())
}

/// Key frame request, repeat (pixel-checked), genuine packet-loss recovery
/// (lost frames omitted from the bitstream before decoding), rate/fps updates,
/// and rate/fps updates.
#[test]
#[ignore = "requires an NVIDIA GPU with NVENC"]
fn nvenc_follows_the_controls() -> TestResult {
    let context = context(Codec::H265)?;
    let Some(mut encoder) = nvenc(
        &context,
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc).with_max_reference_frames(4),
        "nvenc_follows_the_controls",
    )?
    else {
        return Ok(());
    };
    let mut stream = Vec::new();
    let mut push = |packet: EncodedPacket| {
        stream.extend_from_slice(&packet.data);
        packet
    };
    for n in 0..4 {
        push(encode_frame(&context, &mut encoder, n)?);
    }
    encoder.request_idr();
    assert_eq!(
        push(encode_frame(&context, &mut encoder, 4)?).frame_type,
        FrameType::Idr
    );
    let repeat_future = encoder.repeat()?;
    assert_eq!(push(pollster::block_on(repeat_future)?).pts, 5);

    // Simulate losing frames 6 and 7: omit both packets from the decoded stream.
    let _lost6 = encode_frame(&context, &mut encoder, 6)?;
    let _lost7 = encode_frame(&context, &mut encoder, 7)?;
    assert!(encoder.invalidate_reference_frames(6));
    let recovery = push(encode_frame(&context, &mut encoder, 8)?);
    assert!(
        recovery.is_recovery_frame,
        "the frame after the loss recovers without an IDR"
    );
    assert_ne!(recovery.frame_type, FrameType::Idr);

    // A loss before the last key frame leaves nothing to recover from.
    assert!(!encoder.invalidate_reference_frames(2));
    assert_eq!(
        push(encode_frame(&context, &mut encoder, 9)?).frame_type,
        FrameType::Idr
    );

    let new_rc = RateControl::Cqp { qp: 34 };
    encoder.set_rate_control(new_rc)?;
    assert_eq!(encoder.rate_control(), new_rc);
    encoder.set_frame_rate(60, 1, 200)?;
    assert_eq!(
        encoder.frame_rate(),
        FrameRate {
            numerator: 60,
            denominator: 1
        }
    );
    push(encode_frame(&context, &mut encoder, 10)?);
    encoder.flush()?;
    drop(encoder);
    // Encode frame 8 alone on a fresh encoder, so it is an IDR, as the
    // reference for the recovery check below. (The drop-safety of a repeat
    // future's semaphore is checked crate-internally, where
    // `EncodeFuture::source_released` is visible.)
    let mut second = Encoder::new(
        context.clone(),
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc),
    )?;
    let ref_pkt = encode_frame(&context, &mut second, 8)?;
    let ref_decoded = decode_yuv(&context, Codec::H265, BitDepth::Eight, &ref_pkt.data)?;
    // Decode the stream with frames 6 and 7 genuinely missing.
    let frames = decode_yuv(&context, Codec::H265, BitDepth::Eight, &stream)?;
    assert_eq!(
        frames.len(),
        9,
        "all 9 surviving frames decode cleanly without lost frames 6 and 7"
    );
    // Repeated frame 5 matches IDR frame 4.
    let rep_y = psnr(&frames[4].0, &frames[5].0, 255.0);
    let rep_uv = psnr(&frames[4].1, &frames[5].1, 255.0);
    assert!(rep_y > 35.0, "repeat Y PSNR {rep_y:.1} dB");
    assert!(rep_uv > 35.0, "repeat UV PSNR {rep_uv:.1} dB");
    // Recovery frame (index 6 in surviving stream, original frame 8) matches frame 8.
    let rec_y = psnr(&frames[6].0, &ref_decoded[0].0, 255.0);
    let rec_uv = psnr(&frames[6].1, &ref_decoded[0].1, 255.0);
    assert!(
        rec_y > 30.0,
        "recovery frame Y desynced after omitting lost frames: {rec_y:.1} dB"
    );
    assert!(
        rec_uv > 30.0,
        "recovery frame UV desynced after omitting lost frames: {rec_uv:.1} dB"
    );
    Ok(())
}

/// Pipelined CBR/VBR frames with in-flight control calls, live SDR-to-HDR10
/// reconfigure (H.265 and AV1), backend-switching reconfigure, and initial VBV
/// constraint for IDR frames.
#[test]
#[ignore = "requires an NVIDIA GPU with NVENC"]
fn nvenc_pipelines_frames_and_reconfigures() -> TestResult {
    let h265 = context(Codec::H265)?;
    let source = Source::Rgb(RgbSource::new(RgbFormat::BGRA, ColorSpec::Srgb));
    let cbr = config(Codec::H265, BitDepth::Ten, EncoderBackend::Nvenc)
        .with_rate_control(RateControl::Cbr { bitrate: 8_000_000 })
        .with_max_reference_frames(4);
    let Some(mut encoder) = nvenc(&h265, cbr, "nvenc_pipelines_frames_and_reconfigures")? else {
        return Ok(());
    };

    // Keep source images alive until every pipelined future finishes.
    let mut sources = Vec::new();
    let mut futures = Vec::new();
    for n in 0..4u32 {
        let src = unsafe { create_src_image(&h265, WIDTH, HEIGHT, &moving_frame(n))? };
        let image = SourceImage::new(
            &h265,
            src.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        sources.push((src, image));
    }

    futures.push(encoder.submit(Frame::image(&sources[0].1))?);
    futures.push(encoder.submit(Frame::image(&sources[1].1))?);
    let lower_cbr = RateControl::Cbr { bitrate: 4_000_000 };
    encoder.set_rate_control(lower_cbr)?;
    assert_eq!(encoder.rate_control(), lower_cbr);
    encoder.set_frame_rate(60, 1, 200)?;
    assert_eq!(
        encoder.frame_rate(),
        FrameRate {
            numerator: 60,
            denominator: 1
        }
    );
    futures.push(encoder.submit(Frame::image(&sources[2].1))?);
    // Invalidate frame 2 while earlier frames may still be in flight on the worker.
    assert!(encoder.invalidate_reference_frames(2));
    futures.push(encoder.submit(Frame::image(&sources[3].1))?);

    let mut stream = Vec::new();
    for (idx, future) in futures.into_iter().enumerate() {
        let packet = pollster::block_on(future)?;
        assert_eq!(packet.pts, idx as u64);
        if idx == 2 {
            // Omit the lost frame from the decoded bitstream to prove recovery.
            continue;
        }
        if idx == 3 {
            assert!(
                packet.is_recovery_frame,
                "frame after in-flight invalidation recovers"
            );
        }
        stream.extend_from_slice(&packet.data);
    }
    drop(sources);

    let hdr = StreamColor::Hdr10 {
        range: ColorRange::Limited,
    };
    encoder.reconfigure(source, hdr)?;
    assert_eq!(encoder.config().color, hdr);
    let post_idr = encode_frame(&h265, &mut encoder, 4)?;
    assert_eq!(post_idr.frame_type, FrameType::Idr);
    stream.extend_from_slice(&post_idr.data);
    stream.extend_from_slice(&encode_frame(&h265, &mut encoder, 5)?.data);
    encoder.flush()?;

    let decoded = decode_yuv(&h265, Codec::H265, BitDepth::Ten, &stream)?;
    assert_eq!(
        decoded.len(),
        5,
        "all 5 surviving pipelined and reconfigured frames decode"
    );

    // Reconfiguring Auto from RGB (NVENC) to YUV rebuilds cleanly onto Vulkan Video.
    let mut auto_enc = Encoder::new(
        h265.clone(),
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Auto),
    )?;
    assert_eq!(auto_enc.backend(), EncoderBackend::Nvenc);
    auto_enc.reconfigure(Source::Yuv, StreamColor::default())?;
    assert_eq!(auto_enc.backend(), EncoderBackend::Vulkan);

    // AV1 10-bit live SDR -> HDR10 reconfigure decodes cleanly.
    let av1_ctx = context(Codec::AV1)?;
    let mut av1_enc = Encoder::new(
        av1_ctx.clone(),
        config(Codec::AV1, BitDepth::Ten, EncoderBackend::Nvenc),
    )?;
    let mut av1_stream = Vec::new();
    av1_stream.extend_from_slice(&encode_frame(&av1_ctx, &mut av1_enc, 0)?.data);
    av1_enc.reconfigure(source, hdr)?;
    let av1_idr = encode_frame(&av1_ctx, &mut av1_enc, 1)?;
    assert_eq!(av1_idr.frame_type, FrameType::Idr);
    av1_stream.extend_from_slice(&av1_idr.data);
    av1_stream.extend_from_slice(&encode_frame(&av1_ctx, &mut av1_enc, 2)?.data);
    assert_eq!(
        decode_yuv(&av1_ctx, Codec::AV1, BitDepth::Ten, &av1_stream)?.len(),
        3,
        "AV1 reconfigured frames decode"
    );

    // initial_virtual_buffer_size_ms == 0 constrains IDR size below full-buffer headroom.
    let tight_idr = encode_frame(
        &h265,
        &mut Encoder::new(
            h265.clone(),
            config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc)
                .with_rate_control(RateControl::Cbr { bitrate: 300_000 })
                .with_virtual_buffer_size_ms(1000)
                .with_initial_virtual_buffer_size_ms(0),
        )?,
        0,
    )?;
    let loose_idr = encode_frame(
        &h265,
        &mut Encoder::new(
            h265.clone(),
            config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc)
                .with_rate_control(RateControl::Cbr { bitrate: 300_000 })
                .with_virtual_buffer_size_ms(1000)
                .with_initial_virtual_buffer_size_ms(1000),
        )?,
        0,
    )?;
    assert!(
        tight_idr.data.len() < loose_idr.data.len(),
        "initial_virtual_buffer_size_ms=0 should constrain IDR size ({} vs {})",
        tight_idr.data.len(),
        loose_idr.data.len()
    );

    // VBR encodes and decodes cleanly.
    let vbr = config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc).with_rate_control(
        RateControl::Vbr {
            target: 4_000_000,
            max: 8_000_000,
        },
    );
    let mut vbr_encoder = Encoder::new(h265.clone(), vbr)?;
    let mut vbr_stream = Vec::new();
    for n in 0..4 {
        vbr_stream.extend_from_slice(&encode_frame(&h265, &mut vbr_encoder, n)?.data);
    }
    let vbr_decoded = decode_yuv(&h265, Codec::H265, BitDepth::Eight, &vbr_stream)?;
    assert_eq!(vbr_decoded.len(), 4, "VBR frames decoded");
    Ok(())
}

/// With a finite GOP, driver-periodic IDRs anchor the invalidation
/// window: a loss just after a periodic IDR recovers, a loss covering
/// every frame since that IDR forces a new one.
#[test]
#[ignore = "requires an NVIDIA GPU with NVENC"]
fn nvenc_periodic_gop_idrs_anchor_invalidation() -> TestResult {
    let context = context(Codec::H265)?;
    let Some(mut encoder) = nvenc(
        &context,
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc)
            .with_gop_size(4)
            .with_max_reference_frames(4),
        "nvenc_periodic_gop_idrs_anchor_invalidation",
    )?
    else {
        return Ok(());
    };
    let mut types = Vec::new();
    for n in 0..6 {
        types.push(encode_frame(&context, &mut encoder, n)?.frame_type);
    }
    assert_eq!(types[0], FrameType::Idr, "first frame is an IDR");
    assert_eq!(types[4], FrameType::Idr, "frame 4 is a periodic IDR");
    for (n, ty) in types.iter().enumerate() {
        if n != 0 && n != 4 {
            assert_ne!(*ty, FrameType::Idr, "frame {n} is not an IDR");
        }
    }
    // Frame 5 is the only frame after the periodic IDR; losing it leaves
    // the IDR to predict from, so the next frame recovers without an IDR.
    assert!(encoder.invalidate_reference_frames(5));
    let recovery = encode_frame(&context, &mut encoder, 6)?;
    assert!(recovery.is_recovery_frame, "frame 6 recovers from the IDR");
    assert_ne!(recovery.frame_type, FrameType::Idr);
    // Encode past the window so every frame since the IDR is covered by
    // the loss, then invalidate the IDR itself: nothing survives.
    for n in 7..10 {
        encode_frame(&context, &mut encoder, n)?;
    }
    assert!(!encoder.invalidate_reference_frames(4));
    assert_eq!(
        encode_frame(&context, &mut encoder, 10)?.frame_type,
        FrameType::Idr,
        "loss covering the whole window forces an IDR"
    );
    encoder.flush()?;
    Ok(())
}

/// What NVENC cannot encode is an error when NVENC is asked for, and Vulkan
/// Video with `Auto`.
#[test]
#[ignore = "requires an NVIDIA GPU with NVENC"]
fn nvenc_refuses_what_it_cannot_encode() -> TestResult {
    let context = context(Codec::H265)?;
    if nvenc(
        &context,
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc),
        "nvenc_refuses_what_it_cannot_encode",
    )?
    .is_none()
    {
        return Ok(());
    }
    let nvenc_config = || config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc);
    let refused = [
        (
            "H.264",
            config(Codec::H264, BitDepth::Eight, EncoderBackend::Nvenc),
        ),
        ("a YUV source", nvenc_config().with_source(Source::Yuv)),
        ("B-frames", nvenc_config().with_b_frames(1)),
        (
            "acknowledged references",
            nvenc_config().with_acknowledged_references(true),
        ),
        ("an odd size", {
            let mut config = nvenc_config();
            config.dimensions.width = WIDTH + 1;
            config.dimensions.height = HEIGHT + 1;
            config
        }),
        ("below minimum NVENC dimensions", {
            let mut config = nvenc_config();
            config.dimensions.width = 16;
            config.dimensions.height = 16;
            config
        }),
        (
            "lossless with CBR",
            nvenc_config()
                .with_encoder_tuning_mode(EncoderTuningMode::Lossless)
                .with_rate_control(RateControl::Cbr { bitrate: 4_000_000 }),
        ),
    ];
    for (what, config) in refused {
        match Encoder::new(context.clone(), config) {
            Err(PixelForgeError::NoSuitableDevice(_)) => {}
            Err(e) => panic!("NVENC with {what}: {e}"),
            Ok(_) => panic!("NVENC encodes {what}"),
        }
    }
    // Auto takes NVENC when eligible and falls back to Vulkan Video for B-frames.
    let auto_nvenc = Encoder::new(
        context.clone(),
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Auto),
    )?;
    assert_eq!(auto_nvenc.backend(), EncoderBackend::Nvenc);
    let auto_vulkan = Encoder::new(
        context.clone(),
        config(Codec::H265, BitDepth::Eight, EncoderBackend::Auto).with_b_frames(1),
    )?;
    assert_eq!(auto_vulkan.backend(), EncoderBackend::Vulkan);
    Ok(())
}
