//! Configuration mapping and capability checks for the NVENC backend.

use std::ffi::c_void;

use super::consts::*;
use super::libs::{Libs, nv, nv_check_init};
use super::sys;
use crate::encoder::source::{Conversion, Plan, shader_output};
use crate::encoder::{BitDepth, ChromaFormat, Codec, EncodeConfig, EncoderTuningMode, RateControl};
use crate::error::{PixelForgeError, Result};
use crate::vulkan::VideoContext;

/// NVIDIA's PCI vendor id.
const NVIDIA: u32 = 0x10de;

/// Validated static inputs needed to allocate an NVENC session and its buffers.
pub(super) struct ValidatedConfig {
    pub codec_guid: sys::GUID,
    pub buffer_format: sys::NV_ENC_BUFFER_FORMAT,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub buffer_size: u64,
    pub split_mode: u32,
}

/// Check that `context`, `config`, and `plan` can be encoded by NVENC before
/// loading CUDA/NVENC libraries or allocating device resources.
pub(super) fn validate_static(
    context: &VideoContext,
    config: &EncodeConfig,
    plan: &Plan,
) -> Result<ValidatedConfig> {
    let unsupported = |why: &str| Err(PixelForgeError::NoSuitableDevice(format!("NVENC: {why}")));
    if context.device_properties().vendor_id != NVIDIA {
        return unsupported("not an NVIDIA device");
    }
    if plan.conversion != Conversion::Shader {
        return unsupported(
            "it encodes what the colour converter writes, so it needs an RGB source",
        );
    }
    let codec_guid = match config.codec {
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
    let (buffer_format, bytes_per_sample) = match config.bit_depth {
        BitDepth::Eight => (sys::NV_ENC_BUFFER_FORMAT_NV12, 1),
        BitDepth::Ten => (sys::NV_ENC_BUFFER_FORMAT_YUV420_10BIT, 2),
    };
    // The converter's rows are as wide as the frame, and NVENC wants a
    // pitch that is a multiple of 4 bytes and 4:2:0 planes of whole rows.
    let (width, height) = (config.dimensions.width, config.dimensions.height);
    if width == 0
        || height == 0
        || width % 2 != 0
        || height % 2 != 0
        || (width * bytes_per_sample) % 4 != 0
    {
        return unsupported("a 4:2:0 frame of even size whose rows are a multiple of 4 bytes");
    }
    Ok(ValidatedConfig {
        codec_guid,
        buffer_format,
        width,
        height,
        pitch: width * bytes_per_sample,
        buffer_size: output.output_size(width, height) as u64,
        split_mode: split_mode_from_env(),
    })
}

/// Query one NVENC capability for `codec`.
pub(super) fn query_cap(
    libs: &Libs,
    encoder: *mut c_void,
    codec: sys::GUID,
    cap: sys::NV_ENC_CAPS,
) -> Result<i32> {
    // SAFETY: zero is valid for all integer and reserved fields.
    let mut param: sys::NV_ENC_CAPS_PARAM = unsafe { std::mem::zeroed() };
    param.version = NV_ENC_CAPS_PARAM_VER;
    param.capsToQuery = cap;
    let mut value = 0;
    nv_check_init(
        unsafe { nv!(libs, nvEncGetEncodeCaps)(encoder, codec, &mut param, &mut value) },
        "nvEncGetEncodeCaps",
    )?;
    Ok(value)
}

/// Capabilities queried from the open NVENC session for `codec`.
pub(super) struct Caps {
    pub supports_ref_invalidation: bool,
}

/// Verify that the GPU's NVENC encoder supports `config`'s dimensions and bit
/// depth, returning [`PixelForgeError::NoSuitableDevice`] when it does not so
/// `EncoderBackend::Auto` falls back to Vulkan Video.
pub(super) fn check_caps(
    libs: &Libs,
    encoder: *mut c_void,
    codec: sys::GUID,
    config: &EncodeConfig,
) -> Result<Caps> {
    let min_w = query_cap(libs, encoder, codec, sys::NV_ENC_CAPS_WIDTH_MIN)? as u32;
    let max_w = query_cap(libs, encoder, codec, sys::NV_ENC_CAPS_WIDTH_MAX)? as u32;
    let min_h = query_cap(libs, encoder, codec, sys::NV_ENC_CAPS_HEIGHT_MIN)? as u32;
    let max_h = query_cap(libs, encoder, codec, sys::NV_ENC_CAPS_HEIGHT_MAX)? as u32;
    let (w, h) = (config.dimensions.width, config.dimensions.height);
    if w < min_w || w > max_w || h < min_h || h > max_h {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "NVENC: {w}x{h} outside supported range {min_w}x{min_h}..={max_w}x{max_h}"
        )));
    }
    if config.bit_depth == BitDepth::Ten
        && query_cap(libs, encoder, codec, sys::NV_ENC_CAPS_SUPPORT_10BIT_ENCODE)? == 0
    {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "NVENC: this GPU does not support 10-bit {:?}",
            config.codec
        )));
    }
    if config.encoder_tuning_mode == EncoderTuningMode::Lossless {
        if !matches!(config.rate_control, RateControl::Cqp { .. }) {
            return Err(PixelForgeError::NoSuitableDevice(
                "NVENC: lossless tuning requires CQP rate control".to_string(),
            ));
        }
        if query_cap(
            libs,
            encoder,
            codec,
            sys::NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE,
        )? == 0
        {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "NVENC: this GPU does not support lossless {:?}",
                config.codec
            )));
        }
    }
    let supports_ref_invalidation = query_cap(
        libs,
        encoder,
        codec,
        sys::NV_ENC_CAPS_SUPPORT_REF_PIC_INVALIDATION,
    )? != 0;
    Ok(Caps {
        supports_ref_invalidation,
    })
}

/// `PIXELFORGE_NVENC_SPLIT`: `auto` (the default: the driver splits 4K
/// frames at fast presets on a GPU with more than one encoder), `disable`,
/// `forced`, `2` or `3`.
pub(super) fn split_mode_from_env() -> u32 {
    parse_split_mode(std::env::var("PIXELFORGE_NVENC_SPLIT").ok().as_deref())
}

pub(super) fn parse_split_mode(value: Option<&str>) -> u32 {
    match value {
        Some("disable") => sys::NV_ENC_SPLIT_DISABLE_MODE,
        Some("forced") => sys::NV_ENC_SPLIT_AUTO_FORCED_MODE,
        Some("2") => sys::NV_ENC_SPLIT_TWO_FORCED_MODE,
        Some("3") => sys::NV_ENC_SPLIT_THREE_FORCED_MODE,
        _ => sys::NV_ENC_SPLIT_AUTO_MODE,
    }
}

/// Maximum reference frames NVENC's DPB holds for `codec`.
pub(super) fn dpb_capacity(codec: Codec, max_reference_frames: u32) -> u32 {
    let limit = match codec {
        Codec::AV1 => 7,
        _ => 16,
    };
    max_reference_frames.clamp(1, limit)
}

/// Frames from one key frame to the next: `gop_size`, where 0 is infinite.
pub(super) fn gop_length(config: &EncodeConfig) -> u32 {
    match config.gop_size {
        0 => sys::NVENC_INFINITE_GOPLENGTH,
        frames => frames,
    }
}

/// How many references a frame predicts from: `active_reference_frames`,
/// or NVENC's choice.
pub(super) fn references(config: &EncodeConfig) -> sys::NV_ENC_NUM_REF_FRAMES {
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
pub(super) fn preset_guid(level: u32) -> sys::GUID {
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

pub(super) fn profile_guid(codec: Codec, bit_depth: BitDepth) -> sys::GUID {
    match (codec, bit_depth) {
        (Codec::AV1, _) => NV_ENC_AV1_PROFILE_MAIN_GUID,
        (_, BitDepth::Ten) => NV_ENC_HEVC_PROFILE_MAIN10_GUID,
        _ => NV_ENC_HEVC_PROFILE_MAIN_GUID,
    }
}

pub(super) fn tuning_info(mode: EncoderTuningMode) -> sys::NV_ENC_TUNING_INFO {
    match mode {
        EncoderTuningMode::UltraLowLatency => sys::NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
        EncoderTuningMode::HighQuality => sys::NV_ENC_TUNING_INFO_HIGH_QUALITY,
        EncoderTuningMode::Lossless => sys::NV_ENC_TUNING_INFO_LOSSLESS,
        EncoderTuningMode::Default | EncoderTuningMode::LowLatency => {
            sys::NV_ENC_TUNING_INFO_LOW_LATENCY
        }
    }
}

pub(super) fn guids_equal(a: &sys::GUID, b: &sys::GUID) -> bool {
    (a.Data1, a.Data2, a.Data3, a.Data4) == (b.Data1, b.Data2, b.Data3, b.Data4)
}

/// Write `config`'s rate control, leaky bucket, references, and colour into an
/// NVENC 12.1 configuration.
pub(super) fn apply_config(nv: &mut sys::NV_ENC_CONFIG, config: &EncodeConfig) {
    let rc = &mut nv.rcParams;
    rc.multiPass = sys::NV_ENC_MULTI_PASS_DISABLED;
    rc.set_enableLookahead(0);
    rc.lookaheadDepth = 0;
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
        rc.vbvBufferSize = bucket(config.virtual_buffer_size_ms).max(1);
        // NVENC treats vbvInitialDelay == 0 as driver default; map 0 ms to one
        // frame's budget to constrain IDR frames to P-frame size.
        let one_frame = (peak as u64 * config.frame_rate.denominator.max(1) as u64
            / config.frame_rate.numerator.max(1) as u64)
            .min(u32::MAX as u64) as u32;
        rc.vbvInitialDelay = match config.initial_virtual_buffer_size_ms {
            0 => one_frame.clamp(1, rc.vbvBufferSize),
            ms => bucket(ms).clamp(1, rc.vbvBufferSize),
        };
    }
    let color = config.color.description();
    let depth_minus8 = match config.bit_depth {
        BitDepth::Eight => 0,
        BitDepth::Ten => 2,
    };
    let dpb = dpb_capacity(config.codec, config.max_reference_frames);
    // SAFETY: access only the union arm matching `config.codec`.
    unsafe {
        match config.codec {
            Codec::H265 => {
                let hevc = &mut nv.encodeCodecConfig.hevcConfig;
                hevc.idrPeriod = gop_length(config);
                hevc.maxNumRefFramesInDPB = dpb;
                hevc.numRefL0 = references(config);
                hevc.set_repeatSPSPPS(1);
                hevc.set_chromaFormatIDC(1);
                hevc.set_pixelBitDepthMinus8(depth_minus8);
                let vui = &mut hevc.hevcVUIParameters;
                vui.videoSignalTypePresentFlag = 1;
                // Unspecified video format.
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
                av1.maxNumRefFramesInDPB = dpb;
                av1.numFwdRefs = references(config);
                av1.set_repeatSeqHdr(1);
                av1.set_chromaFormatIDC(1);
                av1.set_outputAnnexBFormat(0);
                av1.set_inputPixelBitDepthMinus8(depth_minus8);
                av1.set_pixelBitDepthMinus8(depth_minus8);
                av1.colorPrimaries = color.color_primaries as u32;
                av1.transferCharacteristics = color.transfer_characteristics as u32;
                av1.matrixCoefficients = color.matrix_coefficients as u32;
                av1.colorRange = color.full_range as u32;
            }
            Codec::H264 => unreachable!("validate_static refuses H.264"),
        }
    }
}
