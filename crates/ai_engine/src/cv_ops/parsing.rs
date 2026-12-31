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
}
