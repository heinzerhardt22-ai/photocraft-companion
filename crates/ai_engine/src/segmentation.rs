use crate::cv_ops::parsing::class_mask_from_logits;
use crate::AiEngine;
use core_contracts::{CompanionError, NormalizationMode, Result};
use image::{imageops::FilterType, DynamicImage, GrayImage, RgbaImage};
use std::path::Path;

/// Resizes the image to a square `input_size` and encodes it as NCHW f32 (RGB).
fn preprocess_nchw(img: &RgbaImage, norm_mode: &NormalizationMode, input_size: u32) -> Vec<f32> {
    let dynamic_img = DynamicImage::ImageRgba8(img.clone());
    let resized = dynamic_img
        .resize_exact(input_size, input_size, FilterType::Triangle)
        .to_rgb8();

    let s = input_size as usize;
    let channel_stride = s * s;
    let mut input_data = vec![0.0f32; 3 * channel_stride];
    for y in 0..s {
        for x in 0..s {
            let idx = y * s + x;
            let pixel = resized.get_pixel(x as u32, y as u32);
            input_data[idx] = crate::cv_ops::encode_pixel_channel(pixel[0], 0, norm_mode);
            input_data[channel_stride + idx] =
                crate::cv_ops::encode_pixel_channel(pixel[1], 1, norm_mode);
            input_data[2 * channel_stride + idx] =
                crate::cv_ops::encode_pixel_channel(pixel[2], 2, norm_mode);
        }
    }
    input_data
}

impl AiEngine {
    /// Paradigm 4 Engine: Segmentation Mask & Monocular Depth Map (RMBG-1.4, Depth Anything V2)
    pub(crate) fn run_segmentation_inference(
        &self,
        model_path: &Path,
        img: &RgbaImage,
        norm_mode: &NormalizationMode,
        input_size: u32,
        is_grayscale_layer: bool,
    ) -> Result<GrayImage> {
        let (orig_w, orig_h) = (img.width(), img.height());
        let s = input_size as usize;
        let input_data = preprocess_nchw(img, norm_mode, input_size);

        let mask_slice =
            self.run_single_inference_vector(model_path, input_data, [1usize, 3, s, s])?;

        let mask_raw: Vec<u8> = if is_grayscale_layer {
            // For depth maps, model outputs unconstrained disparity/depth values (e.g. 0..30+).
            // Perform robust min-max normalization to map full depth range into 0..255.
            let mut min_val = f32::INFINITY;
            let mut max_val = f32::NEG_INFINITY;
            for &val in &mask_slice {
                if val.is_finite() {
                    if val < min_val {
                        min_val = val;
                    }
                    if val > max_val {
                        max_val = val;
                    }
                }
            }
            let range = (max_val - min_val).max(1e-6);
            mask_slice
                .iter()
                .map(|&val| {
                    let norm = (val - min_val) / range;
                    (norm.clamp(0.0, 1.0) * 255.0).round() as u8
                })
                .collect()
        } else {
            // Standard segmentation mask (0.0..1.0 probability)
            mask_slice
                .iter()
                .map(|&val| (val.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect()
        };

        let mask_sq = GrayImage::from_raw(input_size, input_size, mask_raw)
            .ok_or_else(|| CompanionError::AiEngine("Failed to create mask GrayImage".into()))?;

        let resized_mask = DynamicImage::ImageLuma8(mask_sq)
            .resize_exact(orig_w, orig_h, FilterType::CatmullRom)
            .to_luma8();

        Ok(resized_mask)
    }

    /// Class-selectable mask from a per-pixel parsing model (e.g. BiSeNet face parsing).
    ///
    /// The model output holds one score per class and pixel. The number of classes is
    /// derived from the output length, because the output is `[1, C, input_size, input_size]`.
    /// Eye refinement: pupil or eyeball mask, derived from the model's eye classes (4 and 5).
    pub(crate) fn run_eye_split(
        &self,
        model_path: &Path,
        img: &RgbaImage,
        norm_mode: &NormalizationMode,
        input_size: u32,
        part: &str,
    ) -> Result<GrayImage> {
        let (orig_w, orig_h) = (img.width(), img.height());
        let s = input_size as usize;
        let input_data = preprocess_nchw(img, norm_mode, input_size);
        let logits =
            self.run_single_inference_vector(model_path, input_data, [1usize, 3, s, s])?;
        let plane = s * s;
        if plane == 0 || logits.len() % plane != 0 {
            return Err(CompanionError::AiEngine(format!(
                "eye split: output of {} values does not match {s}x{s} classes",
                logits.len()
            )));
        }
        let num_classes = logits.len() / plane;
        let eye = crate::cv_ops::class_mask_from_logits(&logits, num_classes, s, s, &[4, 5])?;
        let luma = DynamicImage::ImageRgba8(img.clone())
            .resize_exact(input_size, input_size, FilterType::Triangle)
            .to_luma8();
        let (pupil, eyeball) = crate::cv_ops::split_eye_parts(&eye, luma.as_raw(), s, s);
        let chosen = if part == "pupil" { pupil } else { eyeball };
        let mask_sq = GrayImage::from_raw(input_size, input_size, chosen)
            .ok_or_else(|| CompanionError::AiEngine("Failed to create eye mask".into()))?;
        Ok(DynamicImage::ImageLuma8(mask_sq)
            .resize_exact(orig_w, orig_h, FilterType::Nearest)
            .to_luma8())
    }

    pub(crate) fn run_parsing_inference(
        &self,
        model_path: &Path,
        img: &RgbaImage,
        norm_mode: &NormalizationMode,
        input_size: u32,
        classes: &[usize],
    ) -> Result<GrayImage> {
        let (orig_w, orig_h) = (img.width(), img.height());
        let s = input_size as usize;
        let input_data = preprocess_nchw(img, norm_mode, input_size);

        let logits =
            self.run_single_inference_vector(model_path, input_data, [1usize, 3, s, s])?;

        let plane = s * s;
        if plane == 0 || logits.len() % plane != 0 {
            return Err(CompanionError::AiEngine(format!(
                "parsing: output of {} values does not match {s}x{s} classes",
                logits.len()
            )));
        }
        let num_classes = logits.len() / plane;

        let mask_raw = class_mask_from_logits(&logits, num_classes, s, s, classes)?;
        let mask_sq = GrayImage::from_raw(input_size, input_size, mask_raw)
            .ok_or_else(|| CompanionError::AiEngine("Failed to create parsing mask".into()))?;

        // Nearest neighbour keeps the class boundary hard; smoothing is left to the user.
        let resized = DynamicImage::ImageLuma8(mask_sq)
            .resize_exact(orig_w, orig_h, FilterType::Nearest)
            .to_luma8();
        Ok(resized)
    }
}
