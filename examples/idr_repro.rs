//! Repro: mid-stream request_idr() under moonshine's exact AV1 config.
//!
//! Encodes synthetic frames matching moonshine's encoder setup (CBR, infinite
//! GOP, request_idr on demand), writes the raw OBU stream to `idr_repro.av1`,
//! then the caller decodes it with dav1d to check whether mid-stream key
//! frames are valid.
//!
//! Env knobs: RC=cbr|cqp GOP=<n> W=<w> H=<h> FPS=<n> BITRATE=<bps> DEPTH=8|10
//! IDR_AT=<frame> FRAMES=<n>

use pixelforge::{
    Codec, ColorDescription, EncodeBitDepth, EncodeConfig, Encoder, InputImage, PixelFormat,
    RateControlMode, VideoContextBuilder,
};
use std::fs::File;
use std::io::Write;

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let width = env_u32("W", 3840);
    let height = env_u32("H", 2160);
    let fps = env_u32("FPS", 120);
    let bitrate = env_u32("BITRATE", 150_000_000);
    let gop = env_u32("GOP", 0);
    let depth = env_u32("DEPTH", 10);
    let idr_at = env_u32("IDR_AT", 10) as usize;
    let num_frames = env_u32("FRAMES", 20) as usize;
    let rc = std::env::var("RC").unwrap_or_else(|_| "cbr".into());
    let rc_mode = match rc.as_str() {
        "cqp" => RateControlMode::Cqp,
        _ => RateControlMode::Cbr,
    };
    let bit_depth = if depth == 10 {
        EncodeBitDepth::Ten
    } else {
        EncodeBitDepth::Eight
    };

    println!(
        "config: {width}x{height}@{fps} rc={rc} bitrate={bitrate} gop={gop} depth={depth} idr_at={idr_at} frames={num_frames}"
    );

    let context = VideoContextBuilder::new()
        .app_name("idr repro")
        .require_encode(Codec::AV1)
        .build()?;

    let config = EncodeConfig::av1(width, height)
        .with_pixel_format(PixelFormat::Yuv420)
        .with_bit_depth(bit_depth)
        .with_color_description(ColorDescription {
            full_range: true,
            ..ColorDescription::bt709()
        })
        .with_rate_control(rc_mode)
        .with_target_bitrate(bitrate)
        .with_frame_rate(fps, 1)
        .with_gop_size(gop)
        .with_b_frames(0)
        .with_max_reference_frames(1)
        .with_virtual_buffer_size_ms(1000 / fps)
        .with_initial_virtual_buffer_size_ms(0);

    let mut input_image = InputImage::new(
        context.clone(),
        Codec::AV1,
        width,
        height,
        if depth == 10 {
            EncodeBitDepth::Ten
        } else {
            EncodeBitDepth::Eight
        },
        PixelFormat::Yuv420,
    )?;
    let mut encoder = Encoder::new(context, config)?;
    let mut output = File::create("idr_repro.av1")?;

    // Synthetic frame: moving diagonal gradient with per-frame phase, so every
    // frame differs and key frames carry real detail.
    let (ysize, csize) = ((width * height) as usize, (width * height / 4) as usize);
    for i in 0..num_frames {
        // IDR_EVERY>0 simulates the client's IDR storm: a request every N frames.
        let idr_every = env_u32("IDR_EVERY", 0) as usize;
        if (idr_every > 0 && i >= idr_at && (i - idr_at) % idr_every == 0)
            || (idr_every == 0 && i == idr_at)
        {
            println!(">>> request_idr() before frame {i}");
            encoder.request_idr();
        }

        if depth == 10 {
            // 10-bit planar, little-endian u16 per sample.
            let mut buf = vec![0u8; (ysize + 2 * csize) * 2];
            let phase = (i * 37) as u32;
            for y in 0..height as usize {
                for x in 0..width as usize {
                    let v =
                        (((x as u32 + y as u32 + phase) * 1023 / (width + height)) % 1024) as u16;
                    let off = (y * width as usize + x) * 2;
                    buf[off] = (v & 0xff) as u8;
                    buf[off + 1] = (v >> 8) as u8;
                }
            }
            // Chroma: flat mid-grey (512).
            for c in 0..2 * csize {
                let off = (ysize + c) * 2;
                buf[off] = 0x00;
                buf[off + 1] = 0x02;
            }
            input_image.upload_yuv420_10bit(&buf)?;
        } else {
            let mut buf = vec![128u8; ysize + 2 * csize];
            let phase = (i * 37) as u32;
            for y in 0..height as usize {
                for x in 0..width as usize {
                    buf[y * width as usize + x] =
                        (((x as u32 + y as u32 + phase) * 255 / (width + height)) % 256) as u8;
                }
            }
            input_image.upload_yuv420(&buf)?;
        }

        let packet = pollster::block_on(encoder.encode(input_image.image())?)?;
        println!(
            "  frame {i}: pts={} {} bytes{}",
            packet.pts,
            packet.data.len(),
            if packet.is_key_frame { " [KEY]" } else { "" }
        );
        output.write_all(&packet.data)?;
    }

    encoder.flush()?;
    println!("wrote idr_repro.av1");
    Ok(())
}
