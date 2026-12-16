//! Stream an MP4 through MASA-GroundingDINO and write an annotated video.
//!
//! Decode and encode stay on ffmpeg with `-hwaccel none`. One frame is in
//! memory at a time. Without a checkpoint the video is written with no boxes.
//!
//! ```text
//! cargo run --release [--features cuda] -p masa-burn --example video_demo -- \
//!     /path/to/clip.mp4 [text] [frames] [--fp16 | --bf16]
//! ```
//!
//! The network runs on `masa::inference_device()`: CUDA when built with
//! `--features cuda` (`MASA_DEVICE=cpu` overrides), otherwise Flex. `--fp16`
//! stores weights and activations in half precision; `--bf16` is faster still
//! but less accurate.
//!
//! The text prompt defaults to `yellow_minions` and is passed to the model as
//! written, as upstream does with a plain string. `frames` limits how many
//! frames are processed. Tracks at or above score `0.2` are drawn, matching
//! the upstream demo, colored and labeled by track id. Frame 0 is also written
//! as a PNG.

use std::env;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use masa::{inference_device, set_precision, FrameRequest, Masa, Precision};
use mp4::{Mp4Reader, TrackType};

const SCORE_THR: f32 = 0.2;

fn main() -> ExitCode {
    let (flags, args): (Vec<String>, Vec<String>) =
        env::args().skip(1).partition(|arg| arg.starts_with("--"));
    let precision = if flags.iter().any(|f| f == "--fp16") {
        Precision::F16
    } else if flags.iter().any(|f| f == "--bf16") {
        Precision::Bf16
    } else {
        Precision::F32
    };
    let mut args = args.into_iter();
    let Some(path) = args.next() else {
        eprintln!("usage: video_demo <video.mp4> [text] [frames] [--fp16 | --bf16]");
        return ExitCode::from(2);
    };
    let prompt = args.next().unwrap_or_else(|| "yellow_minions".to_string());
    let limit = match args.next().map(|n| n.parse::<i64>()) {
        None => None,
        Some(Ok(n)) if n > 0 => Some(n),
        Some(_) => {
            eprintln!("frames must be a positive integer");
            return ExitCode::from(2);
        }
    };

    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) => {
            eprintln!("cannot open {path}: {err}");
            return ExitCode::from(1);
        }
    };
    let size = match file.metadata() {
        Ok(meta) => meta.len(),
        Err(err) => {
            eprintln!("cannot stat {path}: {err}");
            return ExitCode::from(1);
        }
    };
    let mp4 = match Mp4Reader::read_header(file, size) {
        Ok(mp4) => mp4,
        Err(err) => {
            eprintln!("cannot read mp4 header {path}: {err}");
            return ExitCode::from(1);
        }
    };
    let Some(video) =
        mp4.tracks().values().find(|track| matches!(track.track_type(), Ok(TrackType::Video)))
    else {
        eprintln!("{path} has no video track");
        return ExitCode::from(1);
    };

    let width = u32::from(video.width());
    let height = u32::from(video.height());
    let total = i64::from(video.sample_count());
    let fps = frame_rate(video.duration(), total);
    let frames = limit.map_or(total, |n| n.min(total));
    let stem = Path::new(&path).file_stem().and_then(|s| s.to_str()).unwrap_or("clip");
    let out = PathBuf::from(format!("demo_outputs/{stem}.mp4"));
    let still = PathBuf::from(format!("demo_outputs/{stem}_frame0.png"));
    if let Some(parent) = out.parent() {
        if let Err(err) = std::fs::create_dir_all(parent) {
            eprintln!("cannot create {}: {err}", parent.display());
            return ExitCode::from(1);
        }
    }

    println!("masa-burn  MASA-GroundingDINO");
    println!("video       {path}");
    println!("size        {width}x{height}, {total} frames, {fps:.3} fps, running {frames}");
    let mut model = Masa::grounding_dino_swinb();
    let caption = model.prompt(&prompt);
    println!(
        "text        {prompt:?} -> caption {:?}, phrases {:?}",
        caption.caption, caption.entities
    );
    println!("out         {} and {}", out.display(), still.display());
    let device = inference_device();
    if let Err(err) = set_precision(&device, precision) {
        eprintln!("device      {err}");
        return ExitCode::from(1);
    }
    println!("device      {device:?}, {precision:?}, one frame at a time");
    let paths = match masa::LocalPaths::load() {
        Ok(paths) => paths,
        Err(err) => {
            eprintln!("weights     {err}");
            return ExitCode::from(1);
        }
    };
    let checkpoint = paths.checkpoint();
    if checkpoint.exists() {
        match model.load_checkpoint_on(checkpoint, &device) {
            Ok(bound) => println!("weights     bound {bound} tensors by checkpoint name"),
            Err(err) => {
                eprintln!("weights     {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        println!("weights     none at {}", checkpoint.display());
    }

    match write_annotated(Clip {
        input: &path,
        output: &out,
        still: &still,
        width,
        height,
        frames,
        fps,
        prompt: &prompt,
        model: &mut model,
    }) {
        Ok(drawn) => {
            println!("tracks      {drawn} drawn across the clip");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

fn frame_rate(duration: std::time::Duration, frames: i64) -> f64 {
    let seconds = duration.as_secs_f64();
    if seconds == 0.0 || frames <= 0 {
        24.0
    } else {
        frames as f64 / seconds
    }
}

struct Clip<'a> {
    input: &'a str,
    output: &'a Path,
    still: &'a Path,
    width: u32,
    height: u32,
    frames: i64,
    fps: f64,
    prompt: &'a str,
    model: &'a mut Masa,
}

fn write_annotated(clip: Clip<'_>) -> Result<usize, String> {
    let Clip { input, output, still, width, height, frames, fps, prompt, model } = clip;
    let mut decoder = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "none",
            "-i",
            input,
            "-frames:v",
            &frames.to_string(),
            // OpenCV converts YUV with BT.601 whatever the file says, and
            // upstream decodes with OpenCV. This makes the frames identical.
            "-vf",
            "scale=in_color_matrix=bt601",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("cannot start ffmpeg decode: {err}"))?;
    let mut encoder = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "none",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            &format!("{width}x{height}"),
            "-framerate",
            &format!("{fps:.6}"),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            &output.display().to_string(),
        ])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("cannot start ffmpeg encode: {err}"))?;

    let mut source = decoder.stdout.take().ok_or("ffmpeg decode has no stdout")?;
    let mut sink = encoder.stdin.take().ok_or("ffmpeg encode has no stdin")?;
    let frame_bytes = width as usize * height as usize * 3;
    let mut frame = vec![0u8; frame_bytes];
    let mut index = 0_i64;
    let mut drawn = 0_usize;
    let started = Instant::now();
    while index < frames {
        read_exact(&mut source, &mut frame)?;
        let frame_started = Instant::now();
        let detections = model
            .track_frame(FrameRequest {
                bgr: &frame,
                width,
                height,
                frame_id: index,
                video_len: frames,
                text: prompt,
            })
            .map_err(|err| err.to_string())?;
        let shown: Vec<_> =
            detections.iter().filter(|detection| detection.score >= SCORE_THR).collect();
        for detection in &shown {
            let color = track_color(detection.track_id);
            let canvas = Canvas { frame: &mut frame, width, height };
            draw_track(canvas, detection, color);
        }
        drawn += shown.len();
        sink.write_all(&frame).map_err(|err| format!("cannot write a frame: {err}"))?;
        if index == 0 {
            write_png(still, &frame, width, height)?;
        }
        index += 1;
        let top = shown.first().map_or(0.0, |d| d.score);
        println!(
            "frame       {index}/{frames}  {} tracks >= {SCORE_THR}  top {top:.3}  {:.1} s  (elapsed {:.0} s)",
            shown.len(),
            frame_started.elapsed().as_secs_f32(),
            started.elapsed().as_secs_f32()
        );
    }
    drop(sink);
    let decode_status = decoder.wait().map_err(|err| format!("ffmpeg decode failed: {err}"))?;
    let encode_status = encoder.wait().map_err(|err| format!("ffmpeg encode failed: {err}"))?;
    if !decode_status.success() {
        return Err(format!("ffmpeg decode exited with {decode_status}"));
    }
    if !encode_status.success() {
        return Err(format!("ffmpeg encode exited with {encode_status}"));
    }
    let _ = source;
    Ok(drawn)
}

fn read_exact(reader: &mut impl Read, buf: &mut [u8]) -> Result<(), String> {
    let mut filled = 0;
    while filled < buf.len() {
        let n =
            reader.read(&mut buf[filled..]).map_err(|err| format!("cannot read a frame: {err}"))?;
        if n == 0 {
            return Err("the video ended before every frame was read".to_string());
        }
        filled += n;
    }
    Ok(())
}

/// One frame as a PNG through ffmpeg.
fn write_png(path: &Path, frame: &[u8], width: u32, height: u32) -> Result<(), String> {
    let mut png = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"])
        .args(["-s", &format!("{width}x{height}"), "-i", "pipe:0", "-frames:v", "1"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|err| format!("cannot start ffmpeg png: {err}"))?;
    png.stdin
        .take()
        .ok_or("ffmpeg png has no stdin")?
        .write_all(frame)
        .map_err(|err| format!("cannot write the png frame: {err}"))?;
    let status = png.wait().map_err(|err| format!("ffmpeg png failed: {err}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("ffmpeg png exited with {status}"))
    }
}

const LINE: u32 = 3;
/// Pixel size of one cell of the 3×5 digit font.
const FONT_SCALE: u32 = 4;

struct Canvas<'a> {
    frame: &'a mut [u8],
    width: u32,
    height: u32,
}

impl Canvas<'_> {
    fn paint(&mut self, x: u32, y: u32, color: [u8; 3]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let index = (y as usize * self.width as usize + x as usize) * 3;
        self.frame[index..index + 3].copy_from_slice(&color);
    }

    fn fill(&mut self, x0: u32, y0: u32, x1: u32, y1: u32, color: [u8; 3]) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.paint(x, y, color);
            }
        }
    }
}

/// A BGR color per track id, from a fixed palette.
fn track_color(id: i64) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 10] = [
        [40, 180, 255],
        [255, 120, 40],
        [80, 220, 80],
        [220, 80, 220],
        [40, 230, 230],
        [255, 200, 60],
        [120, 120, 255],
        [60, 160, 120],
        [200, 200, 200],
        [0, 120, 240],
    ];
    PALETTE[id.rem_euclid(PALETTE.len() as i64) as usize]
}

/// 3×5 bitmaps of the digits, one row per byte, high bit on the left.
const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b001, 0b001, 0b001],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];

/// The box outline and its track id on a filled tag above the top-left corner.
fn draw_track(mut canvas: Canvas<'_>, detection: &masa::Detection, color: [u8; 3]) {
    let clamp = |v: f32, max: u32| v.round().clamp(0.0, max.saturating_sub(1) as f32) as u32;
    let x0 = clamp(detection.x0.min(detection.x1), canvas.width);
    let x1 = clamp(detection.x0.max(detection.x1), canvas.width);
    let y0 = clamp(detection.y0.min(detection.y1), canvas.height);
    let y1 = clamp(detection.y0.max(detection.y1), canvas.height);
    for t in 0..LINE {
        for x in x0..=x1 {
            canvas.paint(x, y0 + t, color);
            canvas.paint(x, y1.saturating_sub(t), color);
        }
        for y in y0..=y1 {
            canvas.paint(x0 + t, y, color);
            canvas.paint(x1.saturating_sub(t), y, color);
        }
    }
    let label = detection.track_id.max(0).to_string();
    let pad = FONT_SCALE;
    let glyph_w = 3 * FONT_SCALE;
    let tag_w = label.len() as u32 * (glyph_w + FONT_SCALE) + pad;
    let tag_h = 5 * FONT_SCALE + 2 * pad;
    let tag_y = y0.saturating_sub(tag_h);
    canvas.fill(x0, tag_y, x0 + tag_w, tag_y + tag_h, color);
    for (i, ch) in label.chars().enumerate() {
        let digit = DIGITS[ch.to_digit(10).unwrap_or(0) as usize];
        let left = x0 + pad + i as u32 * (glyph_w + FONT_SCALE);
        for (row, bits) in digit.iter().enumerate() {
            for col in 0..3 {
                if bits & (0b100 >> col) != 0 {
                    let x = left + col * FONT_SCALE;
                    let y = tag_y + pad + row as u32 * FONT_SCALE;
                    canvas.fill(x, y, x + FONT_SCALE, y + FONT_SCALE, [0, 0, 0]);
                }
            }
        }
    }
}
