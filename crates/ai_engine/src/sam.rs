//! SAM 2.1 (tiny) point-prompt segmentation on CPU, plus the eye-part helpers built on it.
//!
//! The encoder runs once per image and is kept in a [`SamEmbedding`]. The decoder runs per
//! set of points and is cheap. Eye parts: the iris and the white of the eye come from point
//! prompts; the pupil is a circle fitted to the lower dark edge inside the iris mask.

use crate::loader::ensure_ort_initialized;
use core_contracts::{CompanionError, Result};
use image::{imageops::FilterType, DynamicImage, GrayImage, RgbaImage};
use ndarray::{Array1, Array2, Array3, Array4};
use ort::{inputs, session::Session, value::Tensor};
use std::path::Path;
use std::sync::Mutex;

/// Side length of the square model input.
pub const SAM_INPUT: usize = 1024;
/// Side length of the low-resolution mask that the decoder returns.
pub const SAM_LOW_RES: usize = 256;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// One prompt point in original image pixels. Positive points select, negative points exclude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamPoint {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

/// Encoder output for one image. Reused for every decoder call on that image.
pub struct SamEmbedding {
    orig_w: u32,
    orig_h: u32,
    scale: f32,
    valid_w: u32,
    valid_h: u32,
    feat0: Array4<f32>,
    feat1: Array4<f32>,
    emb: Array4<f32>,
}

impl SamEmbedding {
    pub fn size(&self) -> (u32, u32) {
        (self.orig_w, self.orig_h)
    }
}

/// Encoder and decoder sessions for SAM 2.1 tiny.
pub struct SamModel {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
}

fn build_cpu_session(path: &Path) -> Result<Session> {
    ensure_ort_initialized()?;
    let builder = Session::builder()
        .map_err(|e| CompanionError::AiEngine(format!("Failed to init Session builder: {e}")))?;
    let mut builder = builder
        .with_execution_providers([ort::ep::CPU::default().build()])
        .map_err(|e| CompanionError::AiEngine(format!("CPU provider error: {e}")))?;
    builder.commit_from_file(path).map_err(|e| {
        CompanionError::AiEngine(format!("Failed to load SAM model {}: {e}", path.display()))
    })
}

/// Resizes the longest side to `SAM_INPUT`, pads bottom-right and normalises like the
/// reference export. Returns the NCHW tensor, the scale factor and the valid region size.
pub(crate) fn preprocess(img: &RgbaImage) -> (Array4<f32>, f32, u32, u32) {
    let (w, h) = img.dimensions();
    let scale = SAM_INPUT as f32 / w.max(h) as f32;
    let nw = ((w as f32 * scale).round() as u32).clamp(1, SAM_INPUT as u32);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, SAM_INPUT as u32);
    let rgb = DynamicImage::ImageRgba8(img.clone())
        .resize_exact(nw, nh, FilterType::Triangle)
        .to_rgb8();

    let s = SAM_INPUT;
    let plane = s * s;
    let mut data = vec![0.0f32; 3 * plane];
    // Padding is zero in [0,1] space, so it is (0 - mean) / std after normalisation.
    for c in 0..3 {
        let pad = (0.0 - MEAN[c]) / STD[c];
        data[c * plane..(c + 1) * plane]
            .iter_mut()
            .for_each(|v| *v = pad);
    }
    for y in 0..nh as usize {
        for x in 0..nw as usize {
            let p = rgb.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                let v = p[c] as f32 / 255.0;
                data[c * plane + y * s + x] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    let tensor = Array4::from_shape_vec((1, 3, s, s), data).expect("shape matches data length");
    (tensor, scale, nw, nh)
}

/// Bilinear resize of a row-major f32 plane (pixel centres aligned, no clamping).
pub(crate) fn resize_plane(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let fx = sw as f32 / dw as f32;
    let fy = sh as f32 / dh as f32;
    for dy in 0..dh {
        let sy = ((dy as f32 + 0.5) * fy - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = sy - y0 as f32;
        for dx in 0..dw {
            let sx = ((dx as f32 + 0.5) * fx - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = sx - x0 as f32;
            let top = src[y0 * sw + x0] * (1.0 - tx) + src[y0 * sw + x1] * tx;
            let bot = src[y1 * sw + x0] * (1.0 - tx) + src[y1 * sw + x1] * tx;
            out[dy * dw + dx] = top * (1.0 - ty) + bot * ty;
        }
    }
    out
}

/// Turns 256x256 decoder logits into a binary mask at the original image size.
pub(crate) fn logits_to_mask(logits: &[f32], emb: &SamEmbedding) -> GrayImage {
    let (w, h) = (emb.orig_w as usize, emb.orig_h as usize);
    let full = resize_plane(logits, SAM_LOW_RES, SAM_LOW_RES, SAM_INPUT, SAM_INPUT);
    let (vw, vh) = (emb.valid_w as usize, emb.valid_h as usize);
    let mut cropped = vec![0.0f32; vw * vh];
    for y in 0..vh {
        cropped[y * vw..(y + 1) * vw].copy_from_slice(&full[y * SAM_INPUT..y * SAM_INPUT + vw]);
    }
    let resized = resize_plane(&cropped, vw, vh, w, h);
    let raw: Vec<u8> = resized
        .iter()
        .map(|&v| if v > 0.0 { 255 } else { 0 })
        .collect();
    GrayImage::from_raw(w as u32, h as u32, raw).expect("mask size matches image size")
}

fn extract4(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> Result<Array4<f32>> {
    let (shape, data) = outputs[name].try_extract_tensor::<f32>().map_err(|e| {
        CompanionError::AiEngine(format!("SAM output '{name}' not readable as f32: {e}"))
    })?;
    let d: Vec<usize> = shape.iter().map(|&v| v.max(0) as usize).collect();
    if d.len() != 4 {
        return Err(CompanionError::AiEngine(format!(
            "SAM output '{name}' has rank {}, expected 4",
            d.len()
        )));
    }
    Array4::from_shape_vec((d[0], d[1], d[2], d[3]), data.to_vec())
        .map_err(|e| CompanionError::AiEngine(format!("SAM output '{name}' shape error: {e}")))
}

impl SamModel {
    pub fn load(encoder: &Path, decoder: &Path) -> Result<Self> {
        Ok(Self {
            encoder: Mutex::new(build_cpu_session(encoder)?),
            decoder: Mutex::new(build_cpu_session(decoder)?),
        })
    }

    /// Runs the encoder once for an image.
    pub fn encode(&self, img: &RgbaImage) -> Result<SamEmbedding> {
        let (input, scale, valid_w, valid_h) = preprocess(img);
        let mut enc = self.encoder.lock().unwrap_or_else(|e| e.into_inner());
        let tensor = Tensor::from_array(input)
            .map_err(|e| CompanionError::AiEngine(format!("SAM input tensor: {e}")))?;
        let outputs = enc
            .run(inputs![tensor])
            .map_err(|e| CompanionError::AiEngine(format!("SAM encoder failed: {e}")))?;
        Ok(SamEmbedding {
            orig_w: img.width(),
            orig_h: img.height(),
            scale,
            valid_w,
            valid_h,
            feat0: extract4(&outputs, "high_res_feats_0")?,
            feat1: extract4(&outputs, "high_res_feats_1")?,
            emb: extract4(&outputs, "image_embed")?,
        })
    }

    /// Runs the decoder for one set of points. Returns the mask with the best predicted IoU.
    pub fn segment(&self, emb: &SamEmbedding, points: &[SamPoint]) -> Result<(GrayImage, f32)> {
        if points.is_empty() {
            return Err(CompanionError::AiEngine(
                "SAM needs at least one point".into(),
            ));
        }
        let n = points.len();
        let mut coords = Vec::with_capacity(n * 2);
        let mut labels = Vec::with_capacity(n);
        for p in points {
            coords.push(p.x * emb.scale);
            coords.push(p.y * emb.scale);
            labels.push(if p.positive { 1.0f32 } else { 0.0 });
        }
        let coords = Array3::from_shape_vec((1, n, 2), coords)
            .map_err(|e| CompanionError::AiEngine(format!("SAM coords: {e}")))?;
        let labels = Array2::from_shape_vec((1, n), labels)
            .map_err(|e| CompanionError::AiEngine(format!("SAM labels: {e}")))?;
        let mask_input = Array4::<f32>::zeros((1, 1, SAM_LOW_RES, SAM_LOW_RES));
        let has_mask = Array1::from_vec(vec![0.0f32]);

        let mut dec = self.decoder.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = dec
            .run(inputs![
                "image_embed" => Tensor::from_array(emb.emb.clone())
                    .map_err(|e| CompanionError::AiEngine(format!("SAM embed tensor: {e}")))?,
                "high_res_feats_0" => Tensor::from_array(emb.feat0.clone())
                    .map_err(|e| CompanionError::AiEngine(format!("SAM feat0 tensor: {e}")))?,
                "high_res_feats_1" => Tensor::from_array(emb.feat1.clone())
                    .map_err(|e| CompanionError::AiEngine(format!("SAM feat1 tensor: {e}")))?,
                "point_coords" => Tensor::from_array(coords)
                    .map_err(|e| CompanionError::AiEngine(format!("SAM coords tensor: {e}")))?,
                "point_labels" => Tensor::from_array(labels)
                    .map_err(|e| CompanionError::AiEngine(format!("SAM labels tensor: {e}")))?,
                "mask_input" => Tensor::from_array(mask_input)
                    .map_err(|e| CompanionError::AiEngine(format!("SAM mask tensor: {e}")))?,
                "has_mask_input" => Tensor::from_array(has_mask)
                    .map_err(|e| CompanionError::AiEngine(format!("SAM flag tensor: {e}")))?,
            ])
            .map_err(|e| CompanionError::AiEngine(format!("SAM decoder failed: {e}")))?;

        let masks = extract4(&outputs, "masks")?;
        let (_, iou_data) = outputs["iou_predictions"]
            .try_extract_tensor::<f32>()
            .map_err(|e| CompanionError::AiEngine(format!("SAM iou not readable: {e}")))?;
        let plane = SAM_LOW_RES * SAM_LOW_RES;
        let best = iou_data
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
                if v > acc.1 {
                    (i, v)
                } else {
                    acc
                }
            })
            .0;
        let logits = &masks
            .as_slice()
            .ok_or_else(|| CompanionError::AiEngine("SAM masks not contiguous".into()))?
            [best * plane..(best + 1) * plane];
        let iou = iou_data[best];
        Ok((logits_to_mask(logits, emb), iou))
    }
}

/// Runs one eye part from user points on an image. `part` is "iris" (positive points on the
/// iris), "pupil" (points on pupil and iris: the iris comes from SAM, the pupil from the dark
/// blob inside it) or "sclera" (positive points on the white, negative on the iris).
pub fn run_eye_part(
    model: &SamModel,
    img: &RgbaImage,
    points: &[core_contracts::point_picker::PickedPoint],
    part: &str,
) -> Result<GrayImage> {
    let prompts: Vec<SamPoint> = points
        .iter()
        .map(|p| SamPoint {
            x: p.x,
            y: p.y,
            positive: p.positive,
        })
        .collect();
    let emb = model.encode(img)?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    match part {
        "iris" | "sclera" => model.segment(&emb, &prompts).map(|(m, _)| m),
        "pupil" => {
            let (iris, _) = model.segment(&emb, &prompts)?;
            let iris_bool: Vec<bool> = iris.pixels().map(|p| p[0] > 0).collect();
            let luma = luma_plane(img);
            let pupil = pupil_mask(&luma, &iris_bool, w, h).ok_or_else(|| {
                CompanionError::AiEngine(
                    "Pupille nicht gefunden. Bitte einen Punkt in die Pupille und einen in die Iris setzen.".into(),
                )
            })?;
            let raw: Vec<u8> = pupil.iter().map(|&v| if v { 255 } else { 0 }).collect();
            GrayImage::from_raw(w as u32, h as u32, raw)
                .ok_or_else(|| CompanionError::AiEngine("pupil mask size".into()))
        }
        other => Err(CompanionError::AiEngine(format!(
            "unknown SAM part '{other}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Mask helpers on row-major boolean planes (4-neighbourhood, like scipy's default).
// ---------------------------------------------------------------------------

pub(crate) fn dilate(m: &[bool], w: usize, h: usize, iters: usize) -> Vec<bool> {
    let mut cur = m.to_vec();
    for _ in 0..iters {
        let prev = cur.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if prev[i] {
                    continue;
                }
                cur[i] = (x > 0 && prev[i - 1])
                    || (x + 1 < w && prev[i + 1])
                    || (y > 0 && prev[i - w])
                    || (y + 1 < h && prev[i + w]);
            }
        }
    }
    cur
}

pub(crate) fn erode(m: &[bool], w: usize, h: usize, iters: usize) -> Vec<bool> {
    let mut cur = m.to_vec();
    for _ in 0..iters {
        let prev = cur.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let inside = x > 0 && x + 1 < w && y > 0 && y + 1 < h;
                cur[i] =
                    prev[i] && inside && prev[i - 1] && prev[i + 1] && prev[i - w] && prev[i + w];
            }
        }
    }
    cur
}

/// Fills holes: everything not reachable from the border through background is set.
pub(crate) fn fill_holes(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut outside = vec![false; w * h];
    let mut stack = Vec::new();
    for x in 0..w {
        for &y in &[0, h - 1] {
            let i = y * w + x;
            if !m[i] && !outside[i] {
                outside[i] = true;
                stack.push(i);
            }
        }
    }
    for y in 0..h {
        for &x in &[0, w - 1] {
            let i = y * w + x;
            if !m[i] && !outside[i] {
                outside[i] = true;
                stack.push(i);
            }
        }
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let mut push = |j: usize| {
            if !m[j] && !outside[j] {
                outside[j] = true;
                stack.push(j);
            }
        };
        if x > 0 {
            push(i - 1);
        }
        if x + 1 < w {
            push(i + 1);
        }
        if y > 0 {
            push(i - w);
        }
        if y + 1 < h {
            push(i + w);
        }
    }
    m.iter()
        .zip(outside.iter())
        .map(|(&a, &o)| a || !o)
        .collect()
}

/// Keeps only the largest 4-connected component.
pub(crate) fn largest_component(m: &[bool], w: usize, h: usize) -> Option<Vec<bool>> {
    let mut label = vec![0usize; w * h];
    let mut best: (usize, usize) = (0, 0); // (label, size)
    let mut next = 0usize;
    for start in 0..w * h {
        if !m[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        let mut size = 0usize;
        let mut stack = vec![start];
        label[start] = next;
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if m[j] && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        if size > best.1 {
            best = (next, size);
        }
    }
    if best.0 == 0 {
        return None;
    }
    Some(label.iter().map(|&l| l == best.0).collect())
}

/// Least-squares circle through points (Kasa fit). Returns (cx, cy, r).
pub fn fit_circle(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if points.len() < 3 {
        return None;
    }
    // Normal equations for [2x 2y 1] · [cx cy c] = x² + y²
    let mut a = [[0.0f64; 4]; 3];
    for &(x, y) in points {
        let row = [2.0 * x, 2.0 * y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += row[r] * row[c];
            }
            a[r][3] += row[r] * rhs;
        }
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..3 {
        let piv =
            (col..3).max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        for r in 0..3 {
            if r != col {
                let f = a[r][col] / a[col][col];
                for c in col..4 {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    let cx = a[0][3] / a[0][0];
    let cy = a[1][3] / a[1][1];
    let c = a[2][3] / a[2][2];
    let r2 = c + cx * cx + cy * cy;
    if r2 <= 0.0 {
        return None;
    }
    Some((cx, cy, r2.sqrt()))
}

/// Pupil inside an iris mask: darkest part of the iris, closed and cleaned, then a circle
/// fitted to its lower edge. The upper edge is often hidden by the eyelid, so it is skipped.
pub fn pupil_mask(luma: &[f32], iris: &[bool], w: usize, h: usize) -> Option<Vec<bool>> {
    let mut vals: Vec<f32> = luma
        .iter()
        .zip(iris.iter())
        .filter(|(_, &m)| m)
        .map(|(&v, _)| v)
        .collect();
    if vals.len() < 50 {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let thr = vals[vals.len() * 12 / 100] * 1.25;
    let dark: Vec<bool> = iris
        .iter()
        .zip(luma.iter())
        .map(|(&m, &v)| m && v < thr)
        .collect();
    let dark = erode(&dilate(&fill_holes(&dark, w, h), w, h, 6), w, h, 6);
    let blob = largest_component(&dark, w, h)?;
    let blob = fill_holes(&blob, w, h);

    let near_outside = dilate(&iris.iter().map(|&m| !m).collect::<Vec<_>>(), w, h, 8);
    let edge: Vec<bool> = blob
        .iter()
        .zip(erode(&blob, w, h, 1).iter())
        .map(|(&b, &e)| b && !e)
        .collect();

    let (mut sum_y, mut count) = (0.0f64, 0usize);
    for (i, &b) in blob.iter().enumerate() {
        if b {
            sum_y += (i / w) as f64;
            count += 1;
        }
    }
    let cy_blob = sum_y / count.max(1) as f64;

    let points: Vec<(f64, f64)> = (0..w * h)
        .filter(|&i| edge[i] && !near_outside[i] && (i / w) as f64 > cy_blob)
        .map(|i| ((i % w) as f64, (i / w) as f64))
        .collect();
    let (cx, cy, r) = fit_circle(&points)?;

    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            out[i] = iris[i] && dx * dx + dy * dy <= r * r;
        }
    }
    Some(out)
}

/// Luma in 0..255 as f32, same weights as the eye split in `cv_ops`.
pub fn luma_plane(img: &RgbaImage) -> Vec<f32> {
    img.pixels()
        .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
        .collect()
}

/// Sclera is the white that is not iris: removes the iris mask grown by a few pixels.
pub fn sclera_from_white(
    white: &[bool],
    iris: &[bool],
    w: usize,
    h: usize,
    grow: usize,
) -> Vec<bool> {
    let iris_grown = dilate(iris, w, h, grow);
    white
        .iter()
        .zip(iris_grown.iter())
        .map(|(&a, &b)| a && !b)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_circle_recovers_synthetic_circle() {
        let pts: Vec<(f64, f64)> = (0..64)
            .map(|k| {
                let t = k as f64 / 64.0 * std::f64::consts::TAU;
                (100.0 + 50.0 * t.cos(), 80.0 + 50.0 * t.sin())
            })
            .collect();
        let (cx, cy, r) = fit_circle(&pts).unwrap();
        assert!((cx - 100.0).abs() < 1e-6);
        assert!((cy - 80.0).abs() < 1e-6);
        assert!((r - 50.0).abs() < 1e-6);
    }

    #[test]
    fn fit_circle_rejects_too_few_points() {
        assert!(fit_circle(&[(0.0, 0.0), (1.0, 1.0)]).is_none());
    }

    #[test]
    fn preprocess_pads_with_normalised_zero() {
        let img = RgbaImage::from_pixel(200, 100, image::Rgba([255, 255, 255, 255]));
        let (t, scale, nw, nh) = preprocess(&img);
        assert_eq!(t.shape(), &[1, 3, SAM_INPUT, SAM_INPUT]);
        assert!((scale - SAM_INPUT as f32 / 200.0).abs() < 1e-6);
        assert_eq!((nw, nh), (1024, 512));
        // Bottom padding row (below the valid 512 rows) is (0 - mean) / std.
        let pad_r = (0.0 - MEAN[0]) / STD[0];
        assert!((t[[0, 0, 900, 10]] - pad_r).abs() < 1e-5);
        // Valid white pixel is (1 - mean) / std.
        let white_r = (1.0 - MEAN[0]) / STD[0];
        assert!((t[[0, 0, 10, 10]] - white_r).abs() < 1e-4);
    }

    #[test]
    fn resize_plane_keeps_constant_and_ramp() {
        let flat = vec![0.5f32; 16];
        let big = resize_plane(&flat, 4, 4, 8, 8);
        assert!(big.iter().all(|&v| (v - 0.5).abs() < 1e-6));
        let ramp: Vec<f32> = (0..4).map(|x| x as f32).collect();
        let up = resize_plane(&ramp, 4, 1, 8, 1);
        assert!(up[0] <= up[7]);
        assert!((up[0] - 0.0).abs() < 1e-6 && (up[7] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn fill_holes_and_largest_component() {
        let (w, h) = (9usize, 9usize);
        let mut m = vec![false; w * h];
        for y in 2..7 {
            for x in 2..7 {
                m[y * w + x] = true;
            }
        }
        m[4 * w + 4] = false; // hole
        let filled = fill_holes(&m, w, h);
        assert!(filled[4 * w + 4]);
        m[0] = true; // separate speck in the corner
        let big = largest_component(&m, w, h).unwrap();
        assert!(!big[0]);
        assert!(big[3 * w + 3]);
    }

    #[test]
    fn pupil_mask_finds_dark_disc_inside_iris() {
        let (w, h) = (200usize, 200usize);
        let mut luma = vec![150.0f32; w * h];
        let mut iris = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - 100.0;
                let dy = y as f64 - 100.0;
                let d2 = dx * dx + dy * dy;
                if d2 <= 80.0 * 80.0 {
                    iris[y * w + x] = true;
                    luma[y * w + x] = 120.0;
                }
                if d2 <= 30.0 * 30.0 {
                    luma[y * w + x] = 15.0;
                }
            }
        }
        let pupil = pupil_mask(&luma, &iris, w, h).expect("pupil found");
        let area = pupil.iter().filter(|&&v| v).count() as f64;
        let expect = std::f64::consts::PI * 30.0 * 30.0;
        assert!(
            (area - expect).abs() / expect < 0.15,
            "area {area} vs {expect}"
        );
        assert!(pupil[100 * w + 100]);
    }

    #[test]
    fn sclera_excludes_grown_iris() {
        let (w, h) = (10usize, 1usize);
        let white = vec![true; w];
        let mut iris = vec![false; w];
        iris[5] = true;
        let scl = sclera_from_white(&white, &iris, w, h, 1);
        assert!(!scl[4] && !scl[5] && !scl[6]);
        assert!(scl[0] && scl[9]);
    }

    /// Needs the real SAM models. Run with:
    /// SAM_ENCODER=... SAM_DECODER=... SAM_TEST_IMAGE=... cargo test -p ai_engine sam -- --ignored
    #[test]
    #[ignore]
    fn sam_iris_point_selects_iris_on_real_image() {
        let (enc, dec, img) = match (
            std::env::var("SAM_ENCODER"),
            std::env::var("SAM_DECODER"),
            std::env::var("SAM_TEST_IMAGE"),
        ) {
            (Ok(e), Ok(d), Ok(i)) => (e, d, i),
            _ => return,
        };
        let model = SamModel::load(Path::new(&enc), Path::new(&dec)).unwrap();
        let rgba = image::open(img).unwrap().to_rgba8();
        let emb = model.encode(&rgba).unwrap();
        let (mask, iou) = model
            .segment(
                &emb,
                &[
                    SamPoint {
                        x: 400.0,
                        y: 200.0,
                        positive: true,
                    },
                    SamPoint {
                        x: 300.0,
                        y: 240.0,
                        positive: true,
                    },
                ],
            )
            .unwrap();
        let area = mask.pixels().filter(|p| p[0] > 0).count() as f64;
        let frac = area / (rgba.width() as f64 * rgba.height() as f64);
        assert!(iou > 0.7, "iou {iou}");
        let (w, h) = (rgba.width() as usize, rgba.height() as usize);
        let iris_bool: Vec<bool> = mask.pixels().map(|p| p[0] > 0).collect();
        let luma = luma_plane(&rgba);
        match pupil_mask(&luma, &iris_bool, w, h) {
            Some(p) => println!(
                "SAM pupil fraction={:.4}",
                p.iter().filter(|&&v| v).count() as f64 / (w * h) as f64
            ),
            None => println!("SAM pupil: no fit"),
        }
        println!("SAM iris iou={iou:.3} fraction={frac:.4}");
        assert!(frac > 0.01 && frac < 0.5, "fraction {frac}");
    }

    /// Same as the plugin path: point lists per part through `run_eye_part`.
    #[test]
    #[ignore]
    fn run_eye_part_all_parts_on_real_image() {
        use core_contracts::point_picker::PickedPoint;
        let (enc, dec, img) = match (
            std::env::var("SAM_ENCODER"),
            std::env::var("SAM_DECODER"),
            std::env::var("SAM_TEST_IMAGE"),
        ) {
            (Ok(e), Ok(d), Ok(i)) => (e, d, i),
            _ => return,
        };
        let model = SamModel::load(Path::new(&enc), Path::new(&dec)).unwrap();
        let rgba = image::open(img).unwrap().to_rgba8();
        let pt = |x: f32, y: f32, positive: bool| PickedPoint { x, y, positive };
        let total = (rgba.width() * rgba.height()) as f64;
        let cases: [(&str, Vec<PickedPoint>); 3] = [
            ("iris", vec![pt(400.0, 200.0, true), pt(300.0, 240.0, true)]),
            (
                "pupil",
                vec![pt(400.0, 200.0, true), pt(300.0, 240.0, true)],
            ),
            (
                "sclera",
                vec![
                    pt(185.0, 280.0, true),
                    pt(600.0, 265.0, true),
                    pt(330.0, 250.0, false),
                ],
            ),
        ];
        for (part, points) in cases {
            let mask = run_eye_part(&model, &rgba, &points, part).unwrap();
            let frac = mask.pixels().filter(|p| p[0] > 0).count() as f64 / total;
            println!("PART {part}: fraction={frac:.4}");
            assert!(frac > 0.005, "{part} mask empty");
        }
    }
}
