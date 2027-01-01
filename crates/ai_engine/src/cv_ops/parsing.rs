//! Class-selectable masks from semantic-segmentation logits (e.g. BiSeNet face parsing).
//!
//! A parsing model outputs one score per class and pixel, laid out as NCHW
//! (`[1, C, H, W]`). Given a set of class ids, this module picks the best class
//! per pixel (argmax) and returns a binary mask where the winning class is in the
//! requested set.

use core_contracts::{CompanionError, Result};

/// Build a binary mask (0 or 255) where the per-pixel argmax class is one of `selected`.
///
/// * `logits`: flat NCHW data, length must equal `num_classes * height * width`.
/// * `selected`: class ids to keep. Must be non-empty and each id `< num_classes`.
pub fn class_mask_from_logits(
    logits: &[f32],
    num_classes: usize,
    height: usize,
    width: usize,
    selected: &[usize],
) -> Result<Vec<u8>> {
    if num_classes == 0 || height == 0 || width == 0 {
        return Err(CompanionError::AiEngine(
            "parsing: dimensions must be non-zero".into(),
        ));
    }
    let plane = height * width;
    let expected = num_classes * plane;
    if logits.len() != expected {
        return Err(CompanionError::AiEngine(format!(
            "parsing: expected {expected} logits, got {}",
            logits.len()
        )));
    }
    if selected.is_empty() {
        return Err(CompanionError::AiEngine(
            "parsing: no classes selected".into(),
        ));
    }
    if let Some(bad) = selected.iter().find(|&&c| c >= num_classes) {
        return Err(CompanionError::AiEngine(format!(
            "parsing: class {bad} out of range (model has {num_classes})"
        )));
    }

    let mut is_selected = vec![false; num_classes];
    for &c in selected {
        is_selected[c] = true;
    }

    let mut mask = vec![0u8; plane];
    for (px, out) in mask.iter_mut().enumerate() {
        let mut best_class = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let score = logits[c * plane + px];
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }
        if is_selected[best_class] {
            *out = 255;
        }
    }
    Ok(mask)
}

/// Connected components (4-neighbourhood) of the pixels where `pred` holds.
fn label_components(w: usize, h: usize, pred: impl Fn(usize) -> bool) -> Vec<Vec<usize>> {
    let n = w * h;
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    for start in 0..n {
        if seen[start] || !pred(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            comp.push(i);
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if !seen[j] && pred(j) {
                    seen[j] = true;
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
        comps.push(comp);
    }
    comps
}

/// Splits an eye mask into a pupil mask and an eyeball mask (both 0 or 255).
///
/// `eye` is the binary eye-region mask and `luma` the grayscale image, both `w * h`.
/// Each separate eye region gets one pupil: the largest blob of its darkest pixels.
/// The eyeball is the rest of the eye region.
pub fn split_eye_parts(eye: &[u8], luma: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
    let n = w * h;
    let mut pupil = vec![0u8; n];
    let mut eyeball = vec![0u8; n];
    if n == 0 || eye.len() != n || luma.len() != n {
        return (pupil, eyeball);
    }
    for region in label_components(w, h, |i| eye[i] == 255) {
        let mut in_region = vec![false; n];
        for &i in &region {
            in_region[i] = true;
        }
        // Threshold: a quarter of the way from the region's darkest to its median pixel.
        let mut vals: Vec<u8> = region.iter().map(|&i| luma[i]).collect();
        vals.sort_unstable();
        let lo = vals[0] as u32;
        let med = vals[vals.len() / 2] as u32;
        let threshold = (lo + (med - lo) / 4) as u8;

        let pupil_set: std::collections::HashSet<usize> =
            label_components(w, h, |i| in_region[i] && luma[i] <= threshold)
                .into_iter()
                .max_by_key(|c| c.len())
                .unwrap_or_default()
                .into_iter()
                .collect();
        for &i in &region {
            if pupil_set.contains(&i) {
                pupil[i] = 255;
            } else {
                eyeball[i] = 255;
            }
        }
    }
    (pupil, eyeball)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds NCHW logits where pixel `i` has class `winners[i]` with score 1.0, others 0.0.
    fn logits_for(winners: &[usize], num_classes: usize) -> Vec<f32> {
        let plane = winners.len();
        let mut data = vec![0.0f32; num_classes * plane];
        for (px, &cls) in winners.iter().enumerate() {
            data[cls * plane + px] = 1.0;
        }
        data
    }

    #[test]
    fn selects_only_requested_class() {
        // 2x2 image, 4 classes: pixels won by classes 0,1,2,1
        let logits = logits_for(&[0, 1, 2, 1], 4);
        let mask = class_mask_from_logits(&logits, 4, 2, 2, &[1]).unwrap();
        assert_eq!(mask, vec![0, 255, 0, 255]);
    }

    #[test]
    fn multiple_classes_union() {
        let logits = logits_for(&[0, 1, 2, 3], 4);
        let mask = class_mask_from_logits(&logits, 4, 2, 2, &[0, 3]).unwrap();
        assert_eq!(mask, vec![255, 0, 0, 255]);
    }

    #[test]
    fn argmax_wins_over_small_scores() {
        // pixel 0: class 2 at 0.4 beats class 1 at 0.3 -> class 2 selected
        let plane = 1;
        let logits = vec![0.1, 0.3, 0.4]; // classes 0,1,2 for one pixel
        assert_eq!(
            class_mask_from_logits(&logits, 3, 1, plane, &[2]).unwrap(),
            vec![255]
        );
        assert_eq!(
            class_mask_from_logits(&logits, 3, 1, plane, &[1]).unwrap(),
            vec![0]
        );
    }

    #[test]
    fn rejects_wrong_logit_length() {
        let err = class_mask_from_logits(&[0.0; 5], 4, 2, 2, &[0]).unwrap_err();
        assert!(err.to_string().contains("expected 16 logits"));
    }

    #[test]
    fn rejects_empty_selection() {
        let logits = logits_for(&[0, 1, 2, 3], 4);
        assert!(class_mask_from_logits(&logits, 4, 2, 2, &[]).is_err());
    }

    #[test]
    fn rejects_out_of_range_class() {
        let logits = logits_for(&[0, 1, 2, 3], 4);
        let err = class_mask_from_logits(&logits, 4, 2, 2, &[4]).unwrap_err();
        assert!(err.to_string().contains("out of range"));
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert!(class_mask_from_logits(&[], 4, 0, 2, &[0]).is_err());
    }

    #[test]
    fn split_eye_parts_finds_dark_pupil() {
        let (w, h) = (20usize, 10usize);
        let mut eye = vec![0u8; w * h];
        let mut luma = vec![200u8; w * h];
        for y in 2..8 {
            for x in 4..16 {
                eye[y * w + x] = 255;
            }
        }
        for y in 4..8 {
            for x in 8..12 {
                luma[y * w + x] = 20;
            }
        }
        let (pupil, eyeball) = split_eye_parts(&eye, &luma, w, h);
        let p = pupil.iter().filter(|&&v| v == 255).count();
        let e = eyeball.iter().filter(|&&v| v == 255).count();
        assert_eq!(p, 16);
        assert_eq!(e, 6 * 12 - 16);
        assert!((0..w * h).all(|i| !(pupil[i] == 255 && eyeball[i] == 255)));
    }
}
