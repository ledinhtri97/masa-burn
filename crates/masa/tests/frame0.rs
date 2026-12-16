//! Frame 0 of `minions_rush_out.mp4` against upstream MASA, one stage at a time.
//!
//! Each stage takes the upstream input of that stage, so an error in one stage
//! does not hide or inflate another. The heavy stages are ignored by default:
//!
//! ```text
//! cargo test --release -p masa-burn --test frame0 -- --include-ignored
//! ```

mod common;

use burn::tensor::Tensor;
use masa::{
    match_device_precision, prepare_bgr, GroundingDino, Prompt, Swin, SwinConfig, Tokenizer,
};

const PROMPT: &str = "yellow_minions";

/// Stage bounds off Flex f32 (CUDA, half precision): mean and max absolute error.
const LOOSE: (f64, f32) = (1.0, 100.0);

fn detector() -> Option<GroundingDino> {
    let checkpoint = common::checkpoint()?;
    let device = common::device();
    let mut detector = GroundingDino::new(&device);
    let report = detector.load_masa(&checkpoint).unwrap();
    assert!(
        report.missing.is_empty(),
        "missing {:?}",
        &report.missing[..report.missing.len().min(8)]
    );
    Some(match_device_precision(detector, &device))
}

fn prompt() -> Prompt {
    Prompt::new(&Tokenizer::bert_base_uncased(), PROMPT)
}

fn frame() -> Option<(common::Reference, masa::PreparedFrame)> {
    let reference = common::Reference::open()?;
    let (shape, bgr) = reference.u8("frame.bgr");
    let prepared = prepare_bgr(&bgr, shape[1] as u32, shape[0] as u32).unwrap();
    Some((reference, prepared))
}

#[test]
fn preprocess_matches_upstream_input() {
    let Some((reference, prepared)) = frame() else { return };
    let (want_shape, want) = reference.f32("input");
    assert_eq!(want_shape, [1, 3, prepared.height as usize, prepared.width as usize]);
    common::assert_close("input", &prepared.chw, &want, 1e-4, 1e-4);
}

#[test]
fn prompt_tokens_match_upstream() {
    let Some(reference) = common::Reference::open() else { return };
    let prompt = prompt();
    assert_eq!(prompt.caption, "yellow_minions. ");
    assert_eq!(prompt.input_ids, reference.i64("text.input_ids").1);
    let (_, position_ids) = reference.f32("text.position_ids");
    let position_ids: Vec<i64> = position_ids.iter().map(|v| *v as i64).collect();
    assert_eq!(prompt.position_ids, position_ids);
    let (_, masks) = reference.f32("text.masks");
    let masks: Vec<bool> = masks.iter().map(|v| *v != 0.0).collect();
    assert_eq!(prompt.self_attention_mask, masks);
    assert_eq!(prompt.entities, ["yellow_minions"]);
    assert_eq!(prompt.positive_tokens, [vec![1, 2, 3]]);
}

#[test]
fn swin_b_binds_every_backbone_tensor() {
    let Some(checkpoint) = common::checkpoint() else { return };
    let mut swin = Swin::new(SwinConfig::swin_b(), &common::device());
    let report = swin.load_masa(&checkpoint).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors.iter().take(4).collect::<Vec<_>>());
    assert!(
        report.missing.is_empty(),
        "missing {:?}",
        &report.missing[..report.missing.len().min(8)]
    );
    // `relative_position_index` is a fixed buffer, computed here instead of read.
    let stray: Vec<_> = report
        .unused
        .iter()
        .filter(|key| {
            let backbone = key.starts_with("stages.")
                || key.starts_with("patch_embed.")
                || key.starts_with("norm");
            backbone && !key.ends_with("relative_position_index")
        })
        .collect();
    assert!(stray.is_empty(), "backbone keys left unused: {stray:?}");
    assert_eq!(report.applied.len(), 4 + 24 * 13 + 3 * 3 + 6);
}

#[test]
fn grounding_dino_binds_every_detector_tensor() {
    let Some(checkpoint) = common::checkpoint() else { return };
    let mut detector = GroundingDino::new(&common::device());
    let report = detector.load_masa(&checkpoint).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors.iter().take(4).collect::<Vec<_>>());
    assert!(
        report.missing.is_empty(),
        "missing {:?}",
        &report.missing[..report.missing.len().min(8)]
    );
    // Not part of detection: the MASA adapter and heads, the BERT pooler, the
    // training-only denoising queries, and Swin's fixed index buffers.
    let allowed = [
        "masa_adapter.",
        "track_head.",
        "roi_head.",
        "rpn_head.",
        "dn_query_generator.",
        "language_model.pooler.",
    ];
    let stray: Vec<_> = report
        .unused
        .iter()
        .filter(|key| {
            !allowed.iter().any(|prefix| key.starts_with(prefix))
                && !key.ends_with("relative_position_index")
        })
        .collect();
    assert!(stray.is_empty(), "detector keys left unused: {stray:?}");
    assert_eq!(report.applied.len(), 1071 - 24 - 2 - 1);
}

#[test]
#[ignore = "full Swin-B on the CPU; run with --release -- --include-ignored"]
fn swin_b_matches_upstream_backbone() {
    let Some(reference) = common::Reference::open() else { return };
    let Some(checkpoint) = common::checkpoint() else { return };
    let device = common::device();
    let mut swin = Swin::new(SwinConfig::swin_b(), &device);
    swin.load_masa(&checkpoint).unwrap();
    let swin = match_device_precision(swin, &device);
    let started = std::time::Instant::now();
    let outs = swin.forward(reference.tensor::<4>("input", &device));
    eprintln!("swin-b forward {:.1} s", started.elapsed().as_secs_f32());
    assert_eq!(outs.len(), 3);
    for (level, out) in outs.into_iter().enumerate() {
        let name = format!("backbone.{level}");
        let (want_shape, want) = reference.f32(&name);
        assert_eq!(out.dims().to_vec(), want_shape, "{name} shape");
        common::check_stage(&name, &common::values(out), &want, (1e-3, 1e-3), LOOSE);
    }
}

#[test]
#[ignore = "loads the detector; run with --release -- --include-ignored"]
fn neck_matches_upstream() {
    let Some(reference) = common::Reference::open() else { return };
    let Some(detector) = detector() else { return };
    let device = common::device();
    let feats: Vec<Tensor<4>> =
        (0..3).map(|l| reference.tensor::<4>(&format!("backbone.{l}"), &device)).collect();
    let outs = detector.neck(feats);
    assert_eq!(outs.len(), 4);
    for (level, out) in outs.into_iter().enumerate() {
        let name = format!("neck.{level}");
        common::check_stage(
            &name,
            &common::values(out),
            &reference.f32(&name).1,
            (1e-4, 1e-4),
            LOOSE,
        );
    }
}

#[test]
#[ignore = "loads the detector; run with --release -- --include-ignored"]
fn text_features_match_upstream() {
    let Some(reference) = common::Reference::open() else { return };
    let Some(detector) = detector() else { return };
    let text = detector.encode_text(&prompt());
    common::check_stage(
        "text.embedded",
        &common::values(text.hidden.clone()),
        &reference.f32("text.embedded").1,
        (1e-4, 1e-4),
        LOOSE,
    );
    common::check_stage(
        "text.feat_map",
        &common::values(text.embedded.clone()),
        &reference.f32("text.feat_map").1,
        (1e-4, 1e-4),
        LOOSE,
    );
}

#[test]
#[ignore = "full encoder on the CPU; run with --release -- --include-ignored"]
fn encoder_matches_upstream() {
    let Some((reference, prepared)) = frame() else { return };
    let Some(detector) = detector() else { return };
    let device = common::device();
    let prompt = prompt();
    let feats: Vec<Tensor<4>> =
        (0..4).map(|l| reference.tensor::<4>(&format!("neck.{l}"), &device)).collect();
    let text = detector.text_from(&prompt, reference.tensor::<3>("text.feat_map", &device));
    let inputs = detector.encoder_inputs(&feats, &prepared.meta());
    common::check_stage(
        "encoder.query_pos",
        &common::values(inputs.query_pos.clone()),
        &reference.f32("encoder.query_pos").1,
        (1e-4, 1e-4),
        LOOSE,
    );
    let (_, want_mask) = reference.f32("encoder.key_padding_mask");
    let want_mask: Vec<bool> = want_mask.iter().map(|v| *v != 0.0).collect();
    assert_eq!(inputs.padding, want_mask);
    let started = std::time::Instant::now();
    let (memory, memory_text) = detector.encode(&inputs, &text);
    eprintln!("encoder {:.1} s", started.elapsed().as_secs_f32());
    common::check_stage(
        "encoder.memory_text",
        &common::values(memory_text),
        &reference.f32("encoder.memory_text").1,
        (2e-3, 2e-3),
        LOOSE,
    );
    common::check_stage(
        "encoder.memory",
        &common::values(memory),
        &reference.f32("encoder.memory").1,
        (2e-3, 2e-3),
        LOOSE,
    );
}

#[test]
#[ignore = "full decoder on the CPU; run with --release -- --include-ignored"]
fn decoder_matches_upstream() {
    let Some((reference, prepared)) = frame() else { return };
    let Some(detector) = detector() else { return };
    let device = common::device();
    let prompt = prompt();
    let feats: Vec<Tensor<4>> =
        (0..4).map(|l| reference.tensor::<4>(&format!("neck.{l}"), &device)).collect();
    let inputs = detector.encoder_inputs(&feats, &prepared.meta());
    let text = detector.text_from(&prompt, reference.tensor::<3>("encoder.memory_text", &device));
    let memory = reference.tensor::<3>("encoder.memory", &device);
    let started = std::time::Instant::now();
    let decoded = detector.decode(&inputs, memory, &text);
    eprintln!("decoder {:.1} s", started.elapsed().as_secs_f32());
    let selected = common::values(decoded.references[0].clone());
    let (_, want_selected) = reference.f32("decoder.reference_points");
    if !common::exact() {
        // Off Flex f32 the 900 query scores move by ~1e-4, enough to reorder
        // near-ties, so every later per-query comparison is misaligned. Check
        // that the same queries are selected, in any order, and stop there.
        let found = want_selected
            .chunks(4)
            .filter(|w| selected.chunks(4).any(|g| (0..4).all(|i| (g[i] - w[i]).abs() < 2e-3)))
            .count();
        eprintln!("decoder.reference_points: {found} of 900 upstream queries selected");
        assert!(found >= 880, "only {found} of 900 upstream queries selected");
        return;
    }
    common::assert_close("decoder.reference_points", &selected, &want_selected, 1e-4, 1e-4);
    let (_, want_hidden) = reference.f32("decoder.hidden");
    let (_, want_refs) = reference.f32("decoder.references");
    let per_layer = want_hidden.len() / decoded.hidden.len();
    let per_ref = want_refs.len() / decoded.references.len();
    // Layer 0 must agree tightly. Each later layer samples the image at
    // locations moved by the previous one, so float32 rounding compounds
    // (about 3x per layer here); those are held to a mean and a ceiling.
    for (layer, hidden) in decoded.hidden.into_iter().enumerate() {
        let name = format!("decoder.hidden.{layer}");
        let want = &want_hidden[layer * per_layer..(layer + 1) * per_layer];
        let got = common::values(hidden);
        if layer == 0 {
            common::check_stage(&name, &got, want, (2e-4, 2e-4), LOOSE);
        } else {
            common::assert_mean_and_max(&name, &got, want, 5e-5, 2e-2);
        }
    }
    for (layer, refs) in decoded.references.into_iter().enumerate() {
        let name = format!("decoder.references.{layer}");
        let want = &want_refs[layer * per_ref..(layer + 1) * per_ref];
        common::assert_mean_and_max(&name, &common::values(refs), want, 1e-5, 2e-3);
    }
}

#[test]
#[ignore = "loads the detector; run with --release -- --include-ignored"]
fn head_boxes_match_upstream() {
    let Some((reference, prepared)) = frame() else { return };
    let Some(detector) = detector() else { return };
    let device = common::device();
    let prompt = prompt();
    let text = detector.text_from(&prompt, reference.tensor::<3>("encoder.memory_text", &device));
    let hidden = reference.tensor::<4>("decoder.hidden", &device);
    let references = reference.tensor::<4>("decoder.references", &device);
    let [layers, batch, queries, dims] = hidden.dims();
    let last = hidden.narrow(0, layers - 1, 1).reshape([batch, queries, dims]);
    let reference_in = references.narrow(0, layers - 1, 1).reshape([batch, queries, 4]);
    let detections = detector.predict(last, reference_in, &text, &prepared.meta());
    let got: Vec<([f32; 4], f32)> = detections.iter().map(|d| (d.bbox, d.score)).collect();
    let (min_iou, score_tol) = if common::exact() { (0.99, 1e-3) } else { (0.95, 0.01) };
    common::assert_boxes_match(
        &got,
        &reference.f32("det.boxes").1,
        &reference.f32("det.scores").1,
        0.2,
        min_iou,
        score_tol,
    );
}

#[test]
#[ignore = "whole detector on one frame; run with --release -- --include-ignored"]
fn frame0_boxes_match_upstream() {
    let Some((reference, prepared)) = frame() else { return };
    let Some(detector) = detector() else { return };
    let started = std::time::Instant::now();
    let detections = detector.detect(&prepared, &prompt());
    eprintln!("frame 0 detect {:.1} s", started.elapsed().as_secs_f32());
    let got: Vec<([f32; 4], f32)> = detections.iter().map(|d| (d.bbox, d.score)).collect();
    // Half precision moves end-to-end scores by up to ~0.015 on this frame. So
    // can f32 on CUDA (one box by 0.011): Burn runs f32 matmuls and
    // convolutions on TF32 tensor cores, 10 bits of mantissa.
    let half = common::device().settings().float_dtype != burn::tensor::FloatDType::F32;
    let (min_iou, score_tol) = match (half, common::exact()) {
        (true, _) => (0.9, 0.02),
        (false, false) => (0.95, 0.02),
        (false, true) => (0.95, 0.01),
    };
    common::assert_boxes_match(
        &got,
        &reference.f32("det.boxes").1,
        &reference.f32("det.scores").1,
        0.2,
        min_iou,
        score_tol,
    );
}

fn tracking() -> Option<masa::MasaTracking> {
    let checkpoint = common::checkpoint()?;
    let device = common::device();
    let mut tracking = masa::MasaTracking::new(&device);
    let report = tracking.load_masa(&checkpoint).unwrap();
    assert!(
        report.missing.is_empty(),
        "missing {:?}",
        &report.missing[..report.missing.len().min(8)]
    );
    Some(match_device_precision(tracking, &device))
}

#[test]
fn masa_tracking_binds_every_adapter_and_track_head_tensor() {
    let Some(checkpoint) = common::checkpoint() else { return };
    let mut tracking = masa::MasaTracking::new(&common::device());
    let report = tracking.load_masa(&checkpoint).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors.iter().take(4).collect::<Vec<_>>());
    assert!(
        report.missing.is_empty(),
        "missing {:?}",
        &report.missing[..report.missing.len().min(8)]
    );
    let stray: Vec<_> = report
        .unused
        .iter()
        .filter(|key| {
            (key.starts_with("masa_adapter.") || key.starts_with("track_head."))
                && !key.ends_with("num_batches_tracked")
        })
        .collect();
    assert!(stray.is_empty(), "adapter keys left unused: {stray:?}");
    // 69 adapter tensors less 6 `num_batches_tracked`, and 16 track head tensors.
    assert_eq!(report.applied.len(), 69 - 6 + 16);
}

#[test]
#[ignore = "MASA adapter on the CPU; run with --release -- --include-ignored"]
fn masa_adapter_matches_upstream() {
    let Some(reference) = common::Reference::open() else { return };
    let Some(tracking) = tracking() else { return };
    let device = common::device();
    let feats: Vec<Tensor<4>> =
        (0..3).map(|l| reference.tensor::<4>(&format!("backbone.{l}"), &device)).collect();
    let fpn = tracking.adapter().fpn(feats.clone());
    for (level, out) in fpn.iter().enumerate() {
        let name = format!("fpn.{level}");
        common::check_stage(
            &name,
            &common::values(out.clone()),
            &reference.f32(&name).1,
            (1e-3, 1e-3),
            LOOSE,
        );
    }
    let upstream_fpn: Vec<Tensor<4>> =
        (0..5).map(|l| reference.tensor::<4>(&format!("fpn.{l}"), &device)).collect();
    let block = tracking.adapter().fusion_block(0, &upstream_fpn);
    for (level, out) in block.into_iter().enumerate() {
        let name = format!("dyhead0.{level}");
        common::check_stage(
            &name,
            &common::values(out),
            &reference.f32(&name).1,
            (1e-3, 1e-3),
            LOOSE,
        );
    }
    let started = std::time::Instant::now();
    let adapted = tracking.adapter().forward(feats);
    eprintln!("adapter {:.1} s", started.elapsed().as_secs_f32());
    for (level, out) in adapted.into_iter().enumerate() {
        let name = format!("adapter.{level}");
        common::check_stage(
            &name,
            &common::values(out),
            &reference.f32(&name).1,
            (2e-3, 2e-3),
            LOOSE,
        );
    }
}

#[test]
#[ignore = "track head on 300 boxes; run with --release -- --include-ignored"]
fn track_head_matches_upstream() {
    let Some(reference) = common::Reference::open() else { return };
    let Some(tracking) = tracking() else { return };
    let device = common::device();
    let feats: Vec<Tensor<4>> =
        (0..5).map(|l| reference.tensor::<4>(&format!("adapter.{l}"), &device)).collect();
    let (_, rois) = reference.f32("track.rois");
    let boxes: Vec<[f32; 4]> = rois.chunks(5).map(|r| [r[1], r[2], r[3], r[4]]).collect();
    let roi_feats = tracking.roi_features(&feats, &boxes);
    common::check_stage(
        "track.roi_feats",
        &common::values(roi_feats),
        &reference.f32("track.roi_feats").1,
        (1e-4, 1e-4),
        LOOSE,
    );
    let embeds = tracking.embed(reference.tensor::<4>("track.roi_feats", &device));
    common::check_stage(
        "track.embeds",
        &common::values(embeds),
        &reference.f32("track.embeds").1,
        (1e-3, 1e-3),
        LOOSE,
    );
}
