//! Repro: reference frame invalidation mid-stream under moonshine's AV1 config.
//!
//! Simulates a Moonlight loss report: encode frames, then call
//! `invalidate_reference_frames` so the next frame re-anchors to an older
//! surviving reference (or falls back to IDR when none survives). Writes the
//! raw OBU stream to `rfi_repro.av1` for decoding with dav1d.
//!
//! Env knobs: RC=cbr|cqp GOP=<n> W=<w> H=<h> FPS=<n> BITRATE=<bps> DEPTH=8|10
//! REFS=<n> INVALIDATE_AT=<frame> LOSE_LAST=<n: invalidate the last n frames>
//! FRAMES=<n>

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
    let refs = env_u32("REFS", 4);
    let invalidate_at = env_u32("INVALIDATE_AT", 10) as usize;
    let lose_last = env_u32("LOSE_LAST", 1) as u64;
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
        "config: {width}x{height}@{fps} rc={rc} bitrate={bitrate} gop={gop} depth={depth} refs={refs} invalidate_at={invalidate_at} lose_last={lose_last} frames={num_frames}"
    );

    let context = VideoContextBuilder::new()
        .app_name("rfi repro")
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
        .with_max_reference_frames(refs)
        .with_virtual_buffer_size_ms(1000 / fps)
        .with_initial_virtual_buffer_size_ms(0);

    let mut input_image = InputImage::new(
        context.clone(),
        Codec::AV1,
        width,
        height,
        bit_depth,
        PixelFormat::Yuv420,
    )?;
    let mut encoder = Encoder::new(context, config)?;
    let mut output = File::create("rfi_repro.av1")?;

    let (ysize, csize) = ((width * height) as usize, (width * height / 4) as usize);
    for i in 0..num_frames {
        if i == invalidate_at {
            // Client reports the last `lose_last` frames as lost; references at
            // or after that display order are dropped, and the next frame
            // re-anchors to an older survivor (or IDRs when none is left).
            let first_lost = (i as u64).saturating_sub(lose_last);
            println!(">>> invalidate_reference_frames({first_lost}) before frame {i}");
            encoder.invalidate_reference_frames(first_lost);
        }

        if depth == 10 {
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
    println!("wrote rfi_repro.av1");
    Ok(())
}
