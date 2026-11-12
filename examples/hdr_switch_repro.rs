//! Scratch repro: moonshine-style AV1 HDR session with mid-stream color switches.
//!
//! 10-bit 1080p, like a real moonshine HDR session. Encodes SDR (BT.709),
//! switches to BT.2020+PQ, back, and forth again, mimicking moonshine's dynamic
//! VUI switching. Writes plain.av1 (raw) plus packets.idx marking key frames
//! and the active color description, so an external tool can inject HDR
//! metadata exactly where moonshine would.

use pixelforge::{
    Codec, ColorDescription, EncodeBitDepth, EncodeConfig, Encoder, InputImage, PixelFormat,
    RateControlMode, VideoContextBuilder,
};
use std::fs::File;
use std::io::{Read, Write};

const WIDTH: u32 = 3840;
const HEIGHT: u32 = 2160;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut yuv_data = Vec::new();
    File::open("testdata/test_frames_10bit.yuv")?.read_to_end(&mut yuv_data)?;
    let frame_size = (WIDTH * HEIGHT * 3) as usize; // 10-bit = 2 bytes/sample * 1.5
    let num_frames = yuv_data.len() / frame_size;

    let context = VideoContextBuilder::new()
        .app_name("hdr switch repro")
        .require_encode(Codec::AV1)
        .build()?;

    let config = EncodeConfig::av1(WIDTH, HEIGHT)
        .with_bit_depth(EncodeBitDepth::Ten)
        .with_rate_control(RateControlMode::Cqp)
        .with_quality_level(26)
        .with_frame_rate(30, 1)
        .with_gop_size(300)
        .with_b_frames(0)
        .with_color_description(ColorDescription {
            full_range: true,
            ..ColorDescription::bt709()
        });

    let mut input_image = InputImage::new(
        context.clone(),
        Codec::AV1,
        WIDTH,
        HEIGHT,
        EncodeBitDepth::Ten,
        PixelFormat::Yuv420,
    )?;
    let mut encoder = Encoder::new(context, config)?;
    let mut output = File::create("plain.av1")?;
    let mut index = File::create("packets.idx")?;

    // Frame idx -> color description switch, like moonshine's per-frame VUI switching.
    let mut current = "bt709";
    for i in 0..num_frames {
        // Switch: SDR -> HDR at 4, HDR -> SDR at 8, SDR -> HDR at 12.
        let switch = match i {
            4 => Some((
                "bt2020pq",
                ColorDescription {
                    full_range: true,
                    ..ColorDescription::bt2020_pq()
                },
            )),
            8 => Some((
                "bt709",
                ColorDescription {
                    full_range: true,
                    ..ColorDescription::bt709()
                },
            )),
            12 => Some((
                "bt2020pq",
                ColorDescription {
                    full_range: true,
                    ..ColorDescription::bt2020_pq()
                },
            )),
            _ => None,
        };
        if let Some((name, desc)) = switch {
            encoder.set_color_description(desc)?;
            current = name;
        }

        let frame = &yuv_data[i * frame_size..(i + 1) * frame_size];
        input_image.upload_yuv420_10bit(frame)?;
        let packet = pollster::block_on(encoder.encode(input_image.image())?)?;
        writeln!(
            index,
            "{} {} {}",
            packet.data.len(),
            if packet.is_key_frame { "key" } else { "delta" },
            current
        )?;
        output.write_all(&packet.data)?;
        println!(
            "frame {i}: {} bytes {:?} key={} desc={current}",
            packet.data.len(),
            packet.frame_type,
            packet.is_key_frame
        );
    }
    encoder.flush()?;
    Ok(())
}
