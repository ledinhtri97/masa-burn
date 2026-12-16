//! Time each MASA-GroundingDINO block on one video frame.
//!
//! ```text
//! cargo run --release [--features cuda] -p masa-burn --example frame_timing -- \
//!     /path/to/clip.mp4 [text] [frame] [runs] [--fp16 | --bf16]
//! ```
//!
//! The network runs on `masa::inference_device()`: CUDA when built with
//! `--features cuda` (`MASA_DEVICE=cpu` overrides), otherwise Flex. The frame is
//! decoded by ffmpeg as BGR. Every block ends with a device sync, so each time
//! is that block's own work. With `runs > 1` the last run is reported, after
//! the first has compiled kernels and warmed allocations.

use std::env;
use std::io::Read;
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use masa::{
    inference_device, match_device_precision, prepare_bgr, set_precision, GroundingDino,
    MasaTracking, Precision, Prompt, Tokenizer,
};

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
    let Some(video) = args.next() else {
        eprintln!("usage: frame_timing <video.mp4> [text] [frame] [runs] [--fp16 | --bf16]");
        return ExitCode::from(2);
    };
    let text = args.next().unwrap_or_else(|| "yellow_minions".to_string());
    let frame_index: usize = args.next().and_then(|n| n.parse().ok()).unwrap_or(0);
    let runs: usize = args.next().and_then(|n| n.parse().ok()).unwrap_or(1).max(1);
    match run(&video, &text, frame_index, runs, precision) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

fn run(
    video: &str,
    text: &str,
    frame_index: usize,
    runs: usize,
    precision: Precision,
) -> Result<(), String> {
    let (bgr, width, height) = decode_frame(video, frame_index)?;
    let device = inference_device();
    set_precision(&device, precision)?;
    let sync = || device.sync().map_err(|err| format!("sync: {err:?}"));
    let checkpoint = masa::LocalPaths::load()?.checkpoint().to_path_buf();
    if !checkpoint.exists() {
        return Err(format!("no checkpoint at {}", checkpoint.display()));
    }

    let started = Instant::now();
    let mut detector = GroundingDino::new(&device);
    let mut applied = detector.load_masa(&checkpoint)?.applied.len();
    let mut tracking = MasaTracking::new(&device);
    applied += tracking.load_masa(&checkpoint)?.applied.len();
    let detector = match_device_precision(detector, &device);
    let tracking = match_device_precision(tracking, &device);
    sync()?;
    println!("device      {device:?}, {precision:?}");
    println!("load        {:>7.2} s  ({applied} tensors)", started.elapsed().as_secs_f32());
    report_memory(&device, "after load");

    let tokenizer = Tokenizer::bert_base_uncased();
    for run in 1..=runs {
        let mut rows: Vec<(&str, f32)> = Vec::new();
        let mut time = |name: &'static str, started: Instant| -> Result<(), String> {
            sync()?;
            rows.push((name, started.elapsed().as_secs_f32()));
            Ok(())
        };

        let t = Instant::now();
        let prompt = Prompt::new(&tokenizer, text);
        let text_features = detector.encode_text(&prompt);
        time("text: tokenize + BERT", t)?;

        let t = Instant::now();
        let prepared = prepare_bgr(&bgr, width, height).map_err(|e| e.to_string())?;
        let meta = prepared.meta();
        let image = detector.image(&prepared);
        time("preprocess + upload", t)?;

        let t = Instant::now();
        let backbone = detector.backbone(image);
        time("Swin-B backbone", t)?;

        let t = Instant::now();
        let feats = detector.neck(backbone.clone());
        time("neck", t)?;

        let t = Instant::now();
        let inputs = detector.encoder_inputs(&feats, &meta);
        drop(feats);
        time("encoder inputs", t)?;

        let t = Instant::now();
        let (memory, memory_text) = detector.encode(&inputs, &text_features);
        time("encoder (6 layers)", t)?;

        let t = Instant::now();
        let text_memory = detector.text_from(&prompt, memory_text);
        let decoded = detector.decode(&inputs, memory, &text_memory);
        time("query selection + decoder", t)?;

        let t = Instant::now();
        let last = decoded.hidden.len() - 1;
        let detections = detector.predict(
            decoded.hidden[last].clone(),
            decoded.references[last].clone(),
            &text_memory,
            &meta,
        );
        drop(decoded);
        time("head + boxes", t)?;

        let t = Instant::now();
        let adapted = tracking.adapter().forward(backbone);
        time("MASA adapter", t)?;

        let t = Instant::now();
        let [sx, sy] = meta.scale;
        let boxes: Vec<[f32; 4]> = detections
            .iter()
            .map(|d| [d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy])
            .collect();
        let embeds = tracking.embeddings(&adapted, &boxes);
        time("track head (RoIAlign + embed)", t)?;

        if run == runs {
            let total: f32 = rows.iter().map(|(_, s)| s).sum();
            println!(
                "run         {run} of {runs}, frame {frame_index}, {width}x{height}, {text:?}"
            );
            for (name, seconds) in &rows {
                println!("  {name:<30} {seconds:>7.3} s  {:>5.1}%", 100.0 * seconds / total);
            }
            println!("  {:<30} {total:>7.3} s", "total");
            let shown = detections.iter().filter(|d| d.score >= 0.2).count();
            println!(
                "boxes       {shown} at score >= 0.2, top {:.3}, {} embeddings",
                detections[0].score,
                embeds.len()
            );
            report_memory(&device, "after frame");
        }
    }
    Ok(())
}

fn report_memory(device: &burn::tensor::Device, when: &str) {
    if let Some(usage) = device.memory_pool_usage() {
        println!(
            "memory      {when}: {:.0} MiB in use, {:.0} MiB reserved",
            usage.bytes_in_use as f64 / 1048576.0,
            usage.bytes_reserved as f64 / 1048576.0
        );
    }
}

fn decode_frame(video: &str, index: usize) -> Result<(Vec<u8>, u32, u32), String> {
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height"])
        .args(["-of", "csv=p=0", video])
        .output()
        .map_err(|err| format!("cannot run ffprobe: {err}"))?;
    let dims = String::from_utf8_lossy(&probe.stdout);
    let mut parts = dims.trim().split(',').map(|v| v.parse::<u32>());
    let (Some(Ok(width)), Some(Ok(height))) = (parts.next(), parts.next()) else {
        return Err(format!("cannot read the size of {video}"));
    };
    let mut decoder = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-hwaccel", "none", "-i", video])
        // BT.601 conversion, as OpenCV (and so upstream) decodes.
        .args(["-vf", &format!("select=eq(n\\,{index}),scale=in_color_matrix=bt601")])
        .args(["-frames:v", "1"])
        .args(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|err| format!("cannot start ffmpeg: {err}"))?;
    let mut bgr = Vec::new();
    decoder
        .stdout
        .take()
        .ok_or("ffmpeg has no stdout")?
        .read_to_end(&mut bgr)
        .map_err(|err| format!("cannot read the frame: {err}"))?;
    decoder.wait().map_err(|err| format!("ffmpeg failed: {err}"))?;
    if bgr.len() != width as usize * height as usize * 3 {
        return Err(format!("frame {index} has {} bytes", bgr.len()));
    }
    Ok((bgr, width, height))
}
