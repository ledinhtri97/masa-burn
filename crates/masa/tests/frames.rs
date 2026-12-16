//! Frames 0 to 7 of `minions_rush_out.mp4` through the MASA tracker, against
//! upstream ids. Written by `tools/reference_frame.py --frames 8`.

mod common;

use masa::{FrameRequest, Masa, Observation, TaoTracker, TaoTrackerConfig};

const FRAMES: usize = 8;

fn open() -> Option<common::Reference> {
    let paths = match masa::LocalPaths::load() {
        Ok(paths) => paths,
        Err(err) => {
            eprintln!("skip: {err}");
            return None;
        }
    };
    common::Reference::read(paths.reference_frames())
}

/// The tracker alone: upstream boxes, scores, and embeddings in, ids out.
#[test]
fn tracker_ids_match_upstream_on_eight_frames() {
    let Some(reference) = open() else { return };
    let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
    for frame in 0..FRAMES {
        let (_, boxes) = reference.f32(&format!("f{frame}.det.boxes"));
        let (_, scores) = reference.f32(&format!("f{frame}.det.scores"));
        let (_, embeds) = reference.f32(&format!("f{frame}.embeds"));
        let observations: Vec<Observation> = scores
            .iter()
            .enumerate()
            .map(|(i, &score)| Observation {
                bbox: [boxes[i * 4], boxes[i * 4 + 1], boxes[i * 4 + 2], boxes[i * 4 + 3]],
                score,
                label: 0,
                embed: embeds[i * 256..(i + 1) * 256].to_vec(),
            })
            .collect();
        let tracked = tracker.assign(observations, frame as i64).unwrap();
        let (_, want_ids) = reference.i64(&format!("f{frame}.track.ids"));
        let (_, want_boxes) = reference.f32(&format!("f{frame}.track.boxes"));
        let got_ids: Vec<i64> = tracked.iter().map(|t| t.id).collect();
        assert_eq!(got_ids, want_ids, "frame {frame} ids");
        let got_boxes: Vec<f32> = tracked.iter().flat_map(|t| t.bbox).collect();
        assert_eq!(got_boxes, want_boxes, "frame {frame} boxes");
    }
}

/// The whole model on raw pixels: detector, adapter, track head, tracker.
#[test]
#[ignore = "eight full frames on the CPU; run with --release -- --include-ignored"]
fn masa_track_ids_match_upstream_on_eight_frames() {
    let Some(reference) = open() else { return };
    let Some(checkpoint) = common::checkpoint() else { return };
    let mut model = Masa::grounding_dino_swinb();
    model.load_checkpoint_on(&checkpoint, &common::device()).unwrap();
    let exact = common::exact();
    // Off Flex f32, scores near a threshold can fall either side, so ids are
    // compared by identity rather than number: every upstream track drawn at
    // 0.2 must map to one Rust track, the same one on every frame.
    let mut id_map: std::collections::HashMap<i64, i64> = Default::default();
    for frame in 0..FRAMES {
        let (shape, bgr) = reference.u8(&format!("f{frame}.frame.bgr"));
        let started = std::time::Instant::now();
        let tracked = model
            .track_frame(FrameRequest {
                bgr: &bgr,
                width: shape[1] as u32,
                height: shape[0] as u32,
                frame_id: frame as i64,
                video_len: FRAMES as i64,
                text: "yellow_minions",
            })
            .unwrap();
        let (_, want_ids) = reference.i64(&format!("f{frame}.track.ids"));
        let (_, want_boxes) = reference.f32(&format!("f{frame}.track.boxes"));
        let (_, want_scores) = reference.f32(&format!("f{frame}.track.scores"));
        let got_ids: Vec<i64> = tracked.iter().map(|t| t.track_id).collect();
        eprintln!(
            "frame {frame}: {} tracks, {:.1} s",
            tracked.len(),
            started.elapsed().as_secs_f32()
        );
        if !exact {
            let mut drawn = 0;
            let mut matched = 0;
            for (i, &id) in want_ids.iter().enumerate() {
                if want_scores[i] < 0.2 {
                    continue;
                }
                drawn += 1;
                let want = [
                    want_boxes[i * 4],
                    want_boxes[i * 4 + 1],
                    want_boxes[i * 4 + 2],
                    want_boxes[i * 4 + 3],
                ];
                let best = tracked
                    .iter()
                    .map(|t| (common::iou([t.x0, t.y0, t.x1, t.y1], want), t.track_id))
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((overlap, ours)) = best.filter(|(overlap, _)| *overlap >= 0.9) {
                    let _ = overlap;
                    matched += 1;
                    let mapped = *id_map.entry(id).or_insert(ours);
                    assert_eq!(mapped, ours, "frame {frame}: upstream id {id} changed Rust id");
                }
            }
            let mut values: Vec<i64> = id_map.values().copied().collect();
            values.sort_unstable();
            values.dedup();
            assert_eq!(values.len(), id_map.len(), "two upstream ids share one Rust id");
            eprintln!(
                "  {matched} of {drawn} upstream tracks at >= 0.2 matched with consistent ids"
            );
            assert!(matched * 10 >= drawn * 9, "frame {frame}: {matched} of {drawn} matched");
            continue;
        }
        assert_eq!(got_ids, want_ids, "frame {frame} ids");
        let got_boxes: Vec<f32> = tracked.iter().flat_map(|t| [t.x0, t.y0, t.x1, t.y1]).collect();
        common::assert_close(&format!("frame {frame} boxes"), &got_boxes, &want_boxes, 0.5, 1e-3);
        let got_scores: Vec<f32> = tracked.iter().map(|t| t.score).collect();
        common::assert_close(
            &format!("frame {frame} scores"),
            &got_scores,
            &want_scores,
            5e-3,
            0.0,
        );
    }
}
