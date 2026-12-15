//! Scalar decoders for ggml's little-endian weight layouts.

use half::{bf16, f16};

use super::{QuantMeta, WeightsError};
use crate::errors::Result;
use crate::gguf::GgmlType;
use crate::tensor::{Shape, Tensor};

pub(super) fn decode(kind: GgmlType, name: &str, data: &[u8], shape: Shape) -> Result<Tensor> {
    let meta = QuantMeta::for_type(kind)?;
    let numel = u64::try_from(shape.numel())
        .map_err(|_| WeightsError::InvalidElementCount { name: name.into() })?;
    let expected = meta.nbytes(numel, name)?;
    if u64::try_from(data.len()).ok() != Some(expected) {
        return Err(if kind == GgmlType::Bf16 {
            WeightsError::InvalidFloatPayload {
                name: name.into(),
                got: data.len(),
            }
        } else {
            WeightsError::InvalidQuantPayload {
                name: name.into(),
                ggml_type: kind,
                got: data.len(),
                expected,
            }
        }
        .into());
    }

    let mut values = Vec::with_capacity(shape.numel());
    match kind {
        GgmlType::Bf16 => {
            for bytes in data.chunks_exact(2) {
                values.push(bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32());
            }
        }
        GgmlType::Q8_0 => {
            for block in data.chunks_exact(34) {
                let d = fp16(block);
                values.extend(
                    block[2..]
                        .iter()
                        .map(|&q| d * f32::from(i8::from_ne_bytes([q]))),
                );
            }
        }
        GgmlType::Q4_0 => {
            for block in data.chunks_exact(18) {
                let d = fp16(block);
                values.extend(
                    block[2..]
                        .iter()
                        .map(|q| d * f32::from(i16::from(q & 15) - 8)),
                );
                values.extend(
                    block[2..]
                        .iter()
                        .map(|q| d * f32::from(i16::from(q >> 4) - 8)),
                );
            }
        }
        GgmlType::Q4K => {
            for block in data.chunks_exact(144) {
                let d = fp16(block);
                let dmin = fp16(&block[2..]);
                let scales = &block[4..16];
                for group in 0..8 {
                    let (scale, min) = scale_min(scales, group);
                    let qs = &block[16 + (group / 2) * 32..][..32];
                    let ds = d * f32::from(scale);
                    let dm = dmin * f32::from(min);
                    values.extend(qs.iter().map(|&q| {
                        let quant = if group % 2 == 0 { q & 15 } else { q >> 4 };
                        ds * f32::from(quant) - dm
                    }));
                }
            }
        }
        GgmlType::Q6K => {
            for block in data.chunks_exact(210) {
                let d = fp16(&block[208..]);
                let mut decoded = [0.0; 256];
                for half in 0..2 {
                    let ql = &block[half * 64..][..64];
                    let qh = &block[128 + half * 32..][..32];
                    let scales = &block[192 + half * 8..][..8];
                    let dst = &mut decoded[half * 128..][..128];
                    decode_q6_group::<0>(ql, qh, scales, d, &mut dst[0..32]);
                    decode_q6_group::<1>(ql, qh, scales, d, &mut dst[32..64]);
                    decode_q6_group::<2>(ql, qh, scales, d, &mut dst[64..96]);
                    decode_q6_group::<3>(ql, qh, scales, d, &mut dst[96..128]);
                }
                values.extend_from_slice(&decoded);
            }
        }
        _ => unreachable!("only supported formats are dispatched"),
    }
    Tensor::from_vec(values, shape)
}

fn decode_q6_group<const GROUP: usize>(
    ql: &[u8],
    qh: &[u8],
    scales: &[u8],
    d: f32,
    dst: &mut [f32],
) {
    for sub in 0..2 {
        let scale = i8::from_ne_bytes([scales[GROUP * 2 + sub]]);
        let ds = d * f32::from(scale);
        let low = &ql[(GROUP % 2) * 32 + sub * 16..][..16];
        let high = &qh[sub * 16..][..16];
        let dst = &mut dst[sub * 16..][..16];
        for ((dst, &low), &high) in dst.iter_mut().zip(low).zip(high) {
            let low = if GROUP < 2 { low & 15 } else { low >> 4 };
            let q = i16::from(low | (((high >> (GROUP * 2)) & 3) << 4)) - 32;
            *dst = ds * f32::from(q);
        }
    }
}

pub(super) fn fp16(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

pub(super) fn scale_min(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhalanxError;
    use crate::gguf::TensorInfo;
    use crate::weights::WeightTensor;

    fn materialize(kind: GgmlType, numel: u64, bytes: &[u8]) -> Result<Tensor> {
        let info = TensorInfo {
            name: "golden".into(),
            dimensions: vec![numel],
            ggml_type: kind,
            offset: 0,
        };
        WeightTensor {
            info: &info,
            quant: QuantMeta::for_type(kind).unwrap(),
            absolute_offset: 0,
            data: bytes,
        }
        .to_f32_tensor()
    }

    #[test]
    fn bf16_known_bytes() {
        let t = materialize(
            GgmlType::Bf16,
            4,
            &[0x80, 0x3f, 0x20, 0xc0, 0, 0, 0x80, 0x7f],
        )
        .unwrap();
        assert_eq!(t.as_slice(), &[1.0, -2.5, 0.0, f32::INFINITY]);
    }

    #[test]
    fn q8_0_known_bytes_and_zero_scale() {
        let mut bytes = vec![0, 0x38];
        bytes.extend([0x80, 0xff, 0, 1, 0x7f]);
        bytes.resize(34, 0);
        bytes.extend([0, 0]);
        bytes.extend([0xff; 32]);
        let t = materialize(GgmlType::Q8_0, 64, &bytes).unwrap();
        assert_eq!(&t.as_slice()[..5], &[-64.0, -0.5, 0.0, 0.5, 63.5]);
        assert!(t.as_slice()[5..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q4_0_known_bytes_and_zero_scale() {
        let mut bytes = vec![0, 0x40];
        bytes.extend([0xf0, 0x81, 0x78, 0x0f]);
        bytes.resize(18, 0x88);
        bytes.extend([0, 0]);
        bytes.extend([0xf0; 16]);
        let t = materialize(GgmlType::Q4_0, 64, &bytes).unwrap();
        assert_eq!(&t.as_slice()[..4], &[-16.0, -14.0, 0.0, 14.0]);
        assert_eq!(&t.as_slice()[16..20], &[14.0, 0.0, -2.0, -16.0]);
        assert!(t.as_slice()[32..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q4k_known_bytes_and_zero_scales() {
        let mut bytes = vec![0, 0x3c, 0, 0x38];
        bytes.extend([
            0xc1, 0x82, 0x43, 0x04, 0x45, 0x86, 0xc7, 0x08, 0x21, 0x43, 0x65, 0x87,
        ]);
        for q in [0x21, 0x43, 0x65, 0x87] {
            bytes.extend([q; 32]);
        }
        let mut zero_scale_block = bytes.clone();
        zero_scale_block[..4].fill(0);
        bytes.extend(zero_scale_block);
        let t = materialize(GgmlType::Q4K, 512, &bytes).unwrap();
        for (chunk, expected) in t.as_slice()[..256]
            .chunks_exact(32)
            .zip([-1.5, 1.0, 5.5, 12.0, 236.0, 192.0, 120.0, 52.0])
        {
            assert_eq!(chunk, &[expected; 32]);
        }
        assert!(t.as_slice()[256..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q6k_known_bytes_and_zero_scale() {
        let mut bytes = vec![0xf0; 128];
        bytes.extend([0xe4; 32]);
        bytes.extend([0x1b; 32]);
        bytes.extend([1, 0xfe, 3, 0xfc, 5, 0xfa, 7, 0xf8]);
        bytes.extend([9, 0xf6, 11, 0xf4, 13, 0xf2, 15, 0xf0]);
        bytes.extend([0, 0x38]);
        let mut zero_scale_block = bytes.clone();
        zero_scale_block[208..].fill(0);
        bytes.extend(zero_scale_block);
        let t = materialize(GgmlType::Q6K, 512, &bytes).unwrap();
        let expected = [
            -16.0, 32.0, -24.0, 32.0, 37.5, -45.0, 108.5, -124.0, 72.0, -80.0, 0.0, 0.0, -6.5, 7.0,
            -127.5, 136.0,
        ];
        for (chunk, value) in t.as_slice()[..256].chunks_exact(16).zip(expected) {
            assert_eq!(chunk, &[value; 16]);
        }
        assert!(t.as_slice()[256..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_bad_lengths_and_accepts_unaligned_addresses() {
        for (kind, count, size) in [
            (GgmlType::Bf16, 1, 2),
            (GgmlType::Q8_0, 32, 34),
            (GgmlType::Q4_0, 32, 18),
            (GgmlType::Q4K, 256, 144),
            (GgmlType::Q6K, 256, 210),
        ] {
            let data = vec![0; size + 2];
            assert!(materialize(kind, count, &data[1..size]).is_err(), "{kind}");
            assert!(materialize(kind, count, &data).is_err(), "{kind}");
            assert!(materialize(kind, count, &data[1..=size]).is_ok(), "{kind}");
            if kind != GgmlType::Bf16 {
                assert!(matches!(
                    materialize(kind, count - 1, &data),
                    Err(PhalanxError::Weights(
                        WeightsError::MisalignedElements { .. }
                    ))
                ));
            }
        }
    }

    #[test]
    fn rejects_overflowing_shape() {
        let info = TensorInfo {
            name: "overflow".into(),
            dimensions: vec![usize::MAX as u64, 2],
            ggml_type: GgmlType::Q4_0,
            offset: 0,
        };
        let view = WeightTensor {
            info: &info,
            quant: QuantMeta::for_type(info.ggml_type).unwrap(),
            absolute_offset: 0,
            data: &[],
        };
        assert!(matches!(
            view.to_f32_tensor(),
            Err(PhalanxError::Weights(
                WeightsError::InvalidElementCount { .. }
            ))
        ));
    }
}
