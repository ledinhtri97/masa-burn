use crate::config::{TaoTrackerConfig, EMBED_DIM};
use crate::error::Error;

/// One remembered instance. `embed` is the 256-d appearance vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Tracklet {
    pub id: i64,
    pub bbox: Vec<f32>,
    pub embed: Vec<f32>,
    pub label: i64,
    pub score: f32,
    pub last_frame: i64,
}

/// Appearance memory from `MasaTaoTracker.update` and `MasaTaoTracker.reset`.
///
/// Matching a detection to these memories is still in the Python tracker.
/// This type keeps the buffer: create, momentum update, and the ten-frame drop.
#[derive(Debug, Clone, PartialEq)]
pub struct TaoTracker {
    config: TaoTrackerConfig,
    tracks: Vec<Tracklet>,
    /// Next id to hand out. Upstream `num_tracks`, cleared only by `reset`.
    num_tracks: i64,
}

/// One detector output, before ids are assigned.
#[derive(Debug, Clone)]
pub struct Observation {
    /// `x0, y0, x1, y1` in pixels.
    pub bbox: [f32; 4],
    pub score: f32,
    pub label: i64,
    pub embed: Vec<f32>,
}

/// A detection that received a track id.
#[derive(Debug, Clone, PartialEq)]
pub struct Tracked {
    pub id: i64,
    pub bbox: [f32; 4],
    pub score: f32,
    pub label: i64,
}

/// Rows for one `update` call. Lengths match, and each embedding has [`EMBED_DIM`] values.
pub struct MemoryUpdate<'a> {
    pub ids: &'a [i64],
    pub bboxes: &'a [Vec<f32>],
    pub embeds: &'a [Vec<f32>],
    pub labels: &'a [i64],
    pub scores: &'a [f32],
    pub frame_id: i64,
}

impl TaoTracker {
    pub fn new(config: TaoTrackerConfig) -> Self {
        Self { config, tracks: Vec::new(), num_tracks: 0 }
    }

    pub fn config(&self) -> TaoTrackerConfig {
        self.config
    }

    pub fn tracks(&self) -> &[Tracklet] {
        &self.tracks
    }

    /// `MasaTaoTracker.reset`: clear tracks. Backdrop storage is not ported.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.num_tracks = 0;
    }

    /// `MasaTaoTracker.update` for ids greater than -1, then drop stale memories.
    pub fn update(&mut self, rows: MemoryUpdate<'_>) -> Result<(), Error> {
        let n = rows.ids.len();
        if rows.bboxes.len() != n {
            return Err(Error::Shape { what: "bboxes", expected: n, got: rows.bboxes.len() });
        }
        if rows.embeds.len() != n {
            return Err(Error::Shape { what: "embeds", expected: n, got: rows.embeds.len() });
        }
        if rows.labels.len() != n {
            return Err(Error::Shape { what: "labels", expected: n, got: rows.labels.len() });
        }
        if rows.scores.len() != n {
            return Err(Error::Shape { what: "scores", expected: n, got: rows.scores.len() });
        }
        for embed in rows.embeds {
            if embed.len() != EMBED_DIM {
                return Err(Error::Shape { what: "embed", expected: EMBED_DIM, got: embed.len() });
            }
        }

        let momentum = self.config.memo_momentum;
        for i in 0..n {
            let id = rows.ids[i];
            if id <= -1 {
                continue;
            }
            if let Some(track) = self.tracks.iter_mut().find(|track| track.id == id) {
                track.bbox.clone_from(&rows.bboxes[i]);
                for (kept, observed) in track.embed.iter_mut().zip(rows.embeds[i].iter()) {
                    *kept = (1.0 - momentum) * *kept + momentum * *observed;
                }
                track.last_frame = rows.frame_id;
                track.label = rows.labels[i];
                track.score = rows.scores[i];
            } else {
                self.tracks.push(Tracklet {
                    id,
                    bbox: rows.bboxes[i].clone(),
                    embed: rows.embeds[i].clone(),
                    label: rows.labels[i],
                    score: rows.scores[i],
                    last_frame: rows.frame_id,
                });
            }
        }

        let horizon = i64::from(self.config.memo_tracklet_frames);
        self.tracks.retain(|track| rows.frame_id - track.last_frame < horizon);
        Ok(())
    }

    /// `MasaTaoTracker.track` after the embeddings already exist.
    ///
    /// The network that produces those embeddings is separate. This assigns ids,
    /// writes the memory, and returns only rows whose id is greater than -1.
    pub fn assign(
        &mut self,
        mut observations: Vec<Observation>,
        frame_id: i64,
    ) -> Result<Vec<Tracked>, Error> {
        for observation in &observations {
            if observation.embed.len() != EMBED_DIM {
                return Err(Error::Shape {
                    what: "embed",
                    expected: EMBED_DIM,
                    got: observation.embed.len(),
                });
            }
        }
        if frame_id == 0 {
            self.reset();
        }
        observations.sort_by(|a, b| b.score.total_cmp(&a.score));
        observations = drop_distractors(
            observations,
            self.config.distractor_score_thr,
            self.config.distractor_nms_thr,
        );
        if observations.is_empty() {
            return Ok(Vec::new());
        }

        let mut ids = vec![-1_i64; observations.len()];
        if !self.tracks.is_empty() {
            let mut scores = match_scores(&observations, &self.tracks, frame_id, &self.config);
            let memories = self.tracks.len();
            for i in 0..observations.len() {
                let (memo_index, conf) = (0..memories)
                    .map(|memo| (memo, scores[i * memories + memo]))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, 0.0));
                let id = self.tracks[memo_index].id;
                if conf > self.config.match_score_thr
                    && id > -1
                    && observations[i].score > self.config.obj_score_thr
                {
                    ids[i] = id;
                    for row in 0..observations.len() {
                        if row != i {
                            scores[row * memories + memo_index] = 0.0;
                        }
                    }
                }
            }
        }

        let mut next = self.num_tracks;
        for (observation, id) in observations.iter().zip(ids.iter_mut()) {
            if *id == -1 && observation.score > self.config.init_score_thr {
                *id = next;
                next += 1;
            }
        }
        self.num_tracks = next;

        let bboxes: Vec<Vec<f32>> =
            observations.iter().map(|observation| observation.bbox.to_vec()).collect();
        let embeds: Vec<Vec<f32>> =
            observations.iter().map(|observation| observation.embed.clone()).collect();
        let labels: Vec<i64> = observations.iter().map(|observation| observation.label).collect();
        let score_row: Vec<f32> =
            observations.iter().map(|observation| observation.score).collect();
        self.update(MemoryUpdate {
            ids: &ids,
            bboxes: &bboxes,
            embeds: &embeds,
            labels: &labels,
            scores: &score_row,
            frame_id,
        })?;

        Ok(observations
            .into_iter()
            .zip(ids)
            .filter(|(_, id)| *id > -1)
            .map(|(observation, id)| Tracked {
                id,
                bbox: observation.bbox,
                score: observation.score,
                label: observation.label,
            })
            .collect())
    }
}

fn drop_distractors(
    observations: Vec<Observation>,
    score_thr: f32,
    nms_thr: f32,
) -> Vec<Observation> {
    let mut keep = vec![true; observations.len()];
    for index in 0..observations.len() {
        if observations[index].label <= -1 {
            keep[index] = false;
            continue;
        }
        if observations[index].score >= score_thr {
            continue;
        }
        // Upstream compares with every higher-scoring box, including dropped ones.
        if (0..index)
            .any(|earlier| iou(observations[index].bbox, observations[earlier].bbox) > nms_thr)
        {
            keep[index] = false;
        }
    }
    observations
        .into_iter()
        .zip(keep)
        .filter(|(_, kept)| *kept)
        .map(|(observation, _)| observation)
        .collect()
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Row-major detection-by-memory scores: average of bi-softmax and cosine, times the distance gate.
fn match_scores(
    observations: &[Observation],
    tracks: &[Tracklet],
    frame_id: i64,
    config: &TaoTrackerConfig,
) -> Vec<f32> {
    let rows = observations.len();
    let cols = tracks.len();
    let mut dots = vec![0.0_f32; rows * cols];
    let mut cosine = vec![0.0_f32; rows * cols];
    for (row, observation) in observations.iter().enumerate() {
        let norm_a = l2(&observation.embed);
        for (col, track) in tracks.iter().enumerate() {
            let mut dot = 0.0;
            for (a, b) in observation.embed.iter().zip(track.embed.iter()) {
                dot += a * b;
            }
            dots[row * cols + col] = dot;
            let norm_b = l2(&track.embed);
            cosine[row * cols + col] =
                if norm_a == 0.0 || norm_b == 0.0 { 0.0 } else { dot / (norm_a * norm_b) };
        }
    }
    let mut scores = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        let row_soft = softmax_row(&dots[row * cols..(row + 1) * cols]);
        for col in 0..cols {
            let col_values: Vec<f32> = (0..rows).map(|r| dots[r * cols + col]).collect();
            let col_soft = softmax_row(&col_values);
            let bisoft = 0.5 * (row_soft[col] + col_soft[row]);
            let mut score = 0.5 * (bisoft + cosine[row * cols + col]);
            if config.max_distance != -1.0 {
                score *= distance_gate(
                    observation_center(observations[row].bbox),
                    track_center(tracks[col].bbox.as_slice()),
                    frame_id,
                    tracks[col].last_frame,
                    config,
                );
            }
            scores[row * cols + col] = score;
        }
    }
    scores
}

fn observation_center(bbox: [f32; 4]) -> (f32, f32) {
    ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
}

fn track_center(bbox: &[f32]) -> (f32, f32) {
    if bbox.len() < 4 {
        return (0.0, 0.0);
    }
    ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
}

fn distance_gate(
    a: (f32, f32),
    b: (f32, f32),
    frame_a: i64,
    frame_b: i64,
    config: &TaoTrackerConfig,
) -> f32 {
    let distance = ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let growth = config.fps / 6.0;
    let smoothing = 100.0 / config.fps;
    let frame_gap = (frame_a - frame_b).abs() as f32;
    let scaled = config.max_distance * (frame_gap / growth).exp();
    if distance <= scaled {
        1.0
    } else {
        (-(distance - scaled) / smoothing).exp()
    }
}

fn l2(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn softmax_row(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|value| (value - max).exp()).collect();
    let sum = exps.iter().sum::<f32>();
    if sum == 0.0 {
        vec![0.0; values.len()]
    } else {
        exps.into_iter().map(|value| value / sum).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embed(fill: f32) -> Vec<f32> {
        vec![fill; EMBED_DIM]
    }

    fn update<'a>(tracker: &mut TaoTracker, ids: &'a [i64], embeds: &'a [Vec<f32>], frame_id: i64) {
        let bboxes = vec![vec![0.0, 0.0, 1.0, 1.0, 1.0]; ids.len()];
        let labels = vec![0; ids.len()];
        let scores = vec![1.0; ids.len()];
        tracker
            .update(MemoryUpdate {
                ids,
                bboxes: &bboxes,
                embeds,
                labels: &labels,
                scores: &scores,
                frame_id,
            })
            .unwrap();
    }

    #[test]
    fn momentum_mixes_the_old_embedding_and_a_gap_drops_the_track() {
        let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
        let first = embed(0.0);
        update(&mut tracker, &[3], &[first], 0);
        let second = embed(1.0);
        update(&mut tracker, &[3], &[second], 1);
        let mixed = tracker.tracks()[0].embed[0];
        assert!((mixed - 0.8).abs() < 1e-5);

        update(&mut tracker, &[-1], &[embed(0.0)], 11);
        assert!(tracker.tracks().is_empty());
    }

    #[test]
    fn reset_clears_every_track() {
        let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
        update(&mut tracker, &[1], &[embed(0.2)], 0);
        tracker.reset();
        assert!(tracker.tracks().is_empty());
    }

    fn observation(bbox: [f32; 4], score: f32, fill: f32) -> Observation {
        Observation { bbox, score, label: 0, embed: embed(fill) }
    }

    #[test]
    fn the_same_appearance_keeps_its_id_on_the_next_frame() {
        let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
        let first = tracker.assign(vec![observation([0.0, 0.0, 10.0, 10.0], 0.9, 1.0)], 0).unwrap();
        assert_eq!(first[0].id, 0);
        let second =
            tracker.assign(vec![observation([1.0, 1.0, 11.0, 11.0], 0.9, 1.0)], 1).unwrap();
        assert_eq!(second[0].id, 0);
    }

    #[test]
    fn a_low_score_box_on_top_of_a_stronger_one_is_dropped() {
        let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
        let tracked = tracker
            .assign(
                vec![
                    observation([0.0, 0.0, 10.0, 10.0], 0.9, 1.0),
                    observation([0.0, 0.0, 10.0, 10.0], 0.2, 0.0),
                ],
                4,
            )
            .unwrap();
        assert_eq!(tracked.len(), 1);
        assert_eq!(tracked[0].score, 0.9);
    }

    #[test]
    fn a_box_on_top_of_a_dropped_box_is_dropped_too() {
        // C overlaps only B; B is dropped for overlapping A. Upstream compares
        // C with every higher-scoring box, dropped or not, so C goes as well.
        let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
        let tracked = tracker
            .assign(
                vec![
                    observation([0.0, 0.0, 10.0, 10.0], 0.9, 1.0),
                    observation([4.0, 0.0, 14.0, 10.0], 0.3, 0.0),
                    observation([9.0, 0.0, 19.0, 10.0], 0.2, 0.5),
                ],
                0,
            )
            .unwrap();
        assert_eq!(tracked.len(), 1);
    }

    #[test]
    fn a_short_embedding_is_rejected() {
        let mut tracker = TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb());
        let error = tracker
            .update(MemoryUpdate {
                ids: &[1],
                bboxes: &[vec![0.0; 5]],
                embeds: &[vec![0.0; 4]],
                labels: &[0],
                scores: &[1.0],
                frame_id: 0,
            })
            .unwrap_err();
        assert_eq!(error, Error::Shape { what: "embed", expected: EMBED_DIM, got: 4 });
    }
}
