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
    Frame, FrameType, Handoff, PixelForgeError, RateControl, RgbFormat, RgbSource, Source,
    SourceImage, StreamColor, VideoContext, VideoContextBuilder,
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

/// The luma of every frame in `stream`, as samples.
fn decode_luma(
    context: &VideoContext,
    codec: Codec,
    depth: BitDepth,
    stream: &[u8],
) -> Result<Vec<Vec<u16>>, Box<dyn std::error::Error>> {
    let mut readback = pixelforge::YuvDownloader::new(context)?;
    let mut decoder = Decoder::new(context.clone(), DecodeConfig::new(codec).with_byte_stream())?;
    let mut frames = Vec::new();
    decode_stream(&mut decoder, stream, |frame| {
        let y = readback.download(&frame)?.y;
        frames.push(match depth {
            BitDepth::Ten => y
                .as_chunks::<2>()
                .0
                .iter()
                .map(|s| u16::from_le_bytes(*s) >> 6)
                .collect(),
            _ => y.iter().map(|&s| u16::from(s)).collect(),
        });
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
/// same frames through Vulkan Video decode to, for both codecs and depths.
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
            let ours = decode_luma(&context, codec, depth, &ours)?;
            let theirs = decode_luma(&context, codec, depth, &theirs)?;
            assert_eq!(ours.len(), FRAMES as usize, "{codec:?} {depth:?} frames");
            for (n, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                let p = psnr(a, b, peak);
                assert!(p > 35.0, "{codec:?} {depth:?} frame {n}: PSNR {p:.1} dB");
            }
        }
    }
    Ok(())
}

/// A key frame on request, a repeat, a recovery after a loss, and a new
/// quantizer, in one stream that still decodes.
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
    assert_eq!(push(pollster::block_on(encoder.repeat()?)?).pts, 5);
    push(encode_frame(&context, &mut encoder, 6)?);
    // Frame 6 is lost: frame 5 is still a reference to recover from.
    assert!(encoder.invalidate_reference_frames(6));
    let recovery = push(encode_frame(&context, &mut encoder, 7)?);
    assert!(
        recovery.is_recovery_frame,
        "the frame after the loss recovers"
    );
    // A loss before the last key frame leaves nothing to recover from.
    assert!(!encoder.invalidate_reference_frames(2));
    assert_eq!(
        push(encode_frame(&context, &mut encoder, 8)?).frame_type,
        FrameType::Idr
    );
    encoder.set_rate_control(RateControl::Cqp { qp: 34 })?;
    encoder.set_frame_rate(60, 1, 200)?;
    push(encode_frame(&context, &mut encoder, 9)?);
    encoder.flush()?;
    let frames = decode_luma(&context, Codec::H265, BitDepth::Eight, &stream)?;
    assert_eq!(frames.len(), 10, "frames decoded");
    Ok(())
}

/// Pipelined CBR/VBR frames with in-flight control calls and a live SDR-to-HDR10
/// reconfigure all stay ordered and decode cleanly.
#[test]
#[ignore = "requires an NVIDIA GPU with NVENC"]
fn nvenc_pipelines_frames_and_reconfigures() -> TestResult {
    let context = context(Codec::H265)?;
    let source = Source::Rgb(RgbSource::new(RgbFormat::BGRA, ColorSpec::Srgb));
    let cbr = config(Codec::H265, BitDepth::Ten, EncoderBackend::Nvenc)
        .with_rate_control(RateControl::Cbr { bitrate: 8_000_000 })
        .with_max_reference_frames(4);
    let Some(mut encoder) = nvenc(&context, cbr, "nvenc_pipelines_frames_and_reconfigures")? else {
        return Ok(());
    };

    // Keep source images alive until every pipelined future finishes.
    let mut sources = Vec::new();
    let mut futures = Vec::new();
    for n in 0..4u32 {
        let src = unsafe { create_src_image(&context, WIDTH, HEIGHT, &moving_frame(n))? };
        let image = SourceImage::new(
            &context,
            src.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        sources.push((src, image));
    }

    futures.push(encoder.submit(Frame::image(&sources[0].1))?);
    futures.push(encoder.submit(Frame::image(&sources[1].1))?);
    encoder.set_rate_control(RateControl::Cbr { bitrate: 4_000_000 })?;
    encoder.set_frame_rate(60, 1, 200)?;
    futures.push(encoder.submit(Frame::image(&sources[2].1))?);
    // Invalidate frame 2 while earlier frames may still be in flight on the worker.
    assert!(encoder.invalidate_reference_frames(2));
    futures.push(encoder.submit(Frame::image(&sources[3].1))?);

    let mut stream = Vec::new();
    for (idx, future) in futures.into_iter().enumerate() {
        let packet = pollster::block_on(future)?;
        assert_eq!(packet.pts, idx as u64);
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
    let post_idr = encode_frame(&context, &mut encoder, 4)?;
    assert_eq!(post_idr.frame_type, FrameType::Idr);
    stream.extend_from_slice(&post_idr.data);
    stream.extend_from_slice(&encode_frame(&context, &mut encoder, 5)?.data);
    encoder.flush()?;

    let decoded = decode_luma(&context, Codec::H265, BitDepth::Ten, &stream)?;
    assert_eq!(
        decoded.len(),
        6,
        "all pipelined and reconfigured frames decode"
    );

    // VBR encodes and decodes cleanly too.
    let vbr = config(Codec::H265, BitDepth::Eight, EncoderBackend::Nvenc).with_rate_control(
        RateControl::Vbr {
            target: 4_000_000,
            max: 8_000_000,
        },
    );
    let mut vbr_encoder = Encoder::new(context.clone(), vbr)?;
    let mut vbr_stream = Vec::new();
    for n in 0..4 {
        vbr_stream.extend_from_slice(&encode_frame(&context, &mut vbr_encoder, n)?.data);
    }
    let vbr_decoded = decode_luma(&context, Codec::H265, BitDepth::Eight, &vbr_stream)?;
    assert_eq!(vbr_decoded.len(), 4, "VBR frames decoded");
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
