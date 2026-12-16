"""Run upstream MASA-GroundingDINO on one video frame and dump the stage tensors.

The Rust port is checked stage by stage against these tensors. CPU and fp32
only: the 4 GB GPU in fp16 is the setup that took the laptop down.

`masa_root` in `masa.local.toml` (see `masa.local.toml.example`) is the upstream
checkout. `checkpoint` there is the weights file. `MASA_ROOT` and
`MASA_CHECKPOINT` override the file.

    python tools/reference_frame.py clip.mp4 yellow_minions

Writes `demo_outputs/reference/frame{N}.safetensors`, `.json`, and `.jpg`. With
`--frames K` it runs K consecutive frames through the tracker and also writes
`frames{N}-{N+K-1}.safetensors`: each frame's pixels, boxes, embeddings, and track ids.
"""

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "demo_outputs" / "reference"


def local_paths() -> tuple[Path, Path]:
    """`(masa_root, checkpoint)` from `masa.local.toml`, then the environment."""
    config_path = Path(os.environ["MASA_CONFIG"]) if os.environ.get("MASA_CONFIG") else REPO / "masa.local.toml"
    if not config_path.is_absolute():
        config_path = REPO / config_path
    table: dict[str, str] = {}
    if config_path.is_file():
        with config_path.open("rb") as handle:
            loaded = tomllib.load(handle)
        for key in ("checkpoint", "masa_root"):
            value = loaded.get(key)
            if value is not None and not isinstance(value, str):
                raise SystemExit(f"{config_path}: {key} must be a string")
            if isinstance(value, str) and value:
                table[key] = value
    elif os.environ.get("MASA_CONFIG"):
        raise SystemExit(f"MASA_CONFIG {config_path} is not a file")

    def pick(env_name: str, key: str) -> Path | None:
        raw = os.environ.get(env_name) or table.get(key)
        if not raw:
            return None
        path = Path(raw)
        return path if path.is_absolute() else REPO / path

    masa_root = pick("MASA_ROOT", "masa_root")
    if masa_root is None:
        raise SystemExit("set masa_root in masa.local.toml, or set MASA_ROOT")
    checkpoint = pick("MASA_CHECKPOINT", "checkpoint")
    if checkpoint is None:
        checkpoint = REPO / "saved_models/masa_models/gdino_masa.pth"
    return masa_root, checkpoint


def read_frame(video: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    for _ in range(index + 1):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"{video} ended before frame {index}")
    cap.release()
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("text", nargs="?", default="yellow_minions")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--score-thr", type=float, default=0.2)
    parser.add_argument("--frames", type=int, default=1)
    args = parser.parse_args()

    masa_root, checkpoint = local_paths()
    config = masa_root / "configs/masa-gdino/masa_gdino_swinb_inference.py"
    sys.path.insert(0, str(masa_root))
    from masa.apis import build_test_pipeline, inference_masa, init_masa
    from mmengine.config import Config

    torch.set_grad_enabled(False)
    cfg = Config.fromfile(str(config))
    cfg.model.detector.init_cfg = None
    t0 = time.perf_counter()
    model = init_masa(cfg, str(checkpoint), device="cpu")
    pipeline = build_test_pipeline(model.cfg, with_text=True)
    load_s = time.perf_counter() - t0

    tensors: dict[str, torch.Tensor] = {}
    sequence: dict[str, torch.Tensor] = {}
    state = {"frame": 0}

    def keep(name: str, value: torch.Tensor) -> None:
        if state["frame"] == 0:
            tensors[name] = value.detach().float().contiguous().cpu()

    def keep_seq(name: str, value: torch.Tensor, dtype=torch.float32) -> None:
        sequence[f"f{state['frame']}.{name}"] = value.detach().to(dtype).contiguous().cpu()

    def on_preprocess(_m, _i, out):
        keep("input", out["inputs"][:, 0])

    def on_tuple(prefix):
        def hook(_m, _i, out):
            for level, value in enumerate(out):
                keep(f"{prefix}.{level}", value)

        return hook

    def on_language(_m, _i, out):
        for key, value in out.items():
            if isinstance(value, torch.Tensor):
                keep(f"text.{key}", value)

    def on_text_feat_map(_m, _i, out):
        keep("text.feat_map", out)

    def on_encoder(_m, _i, out):
        memory, memory_text = out
        keep("encoder.memory", memory)
        keep("encoder.memory_text", memory_text)

    def on_decoder(_m, _i, out):
        hidden, references = out
        keep("decoder.hidden", torch.stack(list(hidden)) if isinstance(hidden, (list, tuple)) else hidden)
        keep("decoder.references", torch.stack(list(references)))

    def on_encoder_inputs(_m, _a, kwargs):
        keep("encoder.query_pos", kwargs["query_pos"])
        if kwargs["key_padding_mask"] is not None:
            keep("encoder.key_padding_mask", kwargs["key_padding_mask"])
        keep("encoder.valid_ratios", kwargs["valid_ratios"])

    def on_decoder_inputs(_m, _a, kwargs):
        keep("decoder.query", kwargs["query"])
        keep("decoder.reference_points", kwargs["reference_points"])

    def on_fusion0(_m, _i, out):
        keep("enc0.fusion_v", out[0])
        keep("enc0.fusion_l", out[1])

    def on_roi_extractor(_m, inputs, out):
        keep("track.rois", inputs[1])
        keep("track.roi_feats", out)

    def on_embed_head(_m, _i, out):
        keep("track.embeds", out)
        keep_seq("embeds", out)

    det = model.detector
    hooks = [
        det.encoder.register_forward_pre_hook(on_encoder_inputs, with_kwargs=True),
        det.decoder.register_forward_pre_hook(on_decoder_inputs, with_kwargs=True),
        det.encoder.fusion_layers[0].register_forward_hook(on_fusion0),
        det.encoder.text_layers[0].register_forward_hook(lambda _m, _i, o: keep("enc0.text", o)),
        det.encoder.layers[0].register_forward_hook(lambda _m, _i, o: keep("enc0.layer", o)),
        det.decoder.layers[0].register_forward_hook(lambda _m, _i, o: keep("dec0.layer", o)),
        model.data_preprocessor.register_forward_hook(on_preprocess),
        det.backbone.register_forward_hook(on_tuple("backbone")),
        det.neck.register_forward_hook(on_tuple("neck")),
        det.language_model.register_forward_hook(on_language),
        det.text_feat_map.register_forward_hook(on_text_feat_map),
        det.encoder.register_forward_hook(on_encoder),
        det.decoder.register_forward_hook(on_decoder),
        model.masa_adapter.register_forward_hook(on_tuple("adapter")),
        model.masa_adapter[0].register_forward_hook(on_tuple("fpn")),
        model.masa_adapter[1].dyhead_blocks[0].register_forward_hook(on_tuple("dyhead0")),
        model.track_head.roi_extractor.register_forward_hook(on_roi_extractor),
        model.track_head.embed_head.register_forward_hook(on_embed_head),
    ]

    detections = {}
    head_predict = det.bbox_head.predict

    def capture_predict(*a, **kw):
        results = head_predict(*a, **kw)
        detections["boxes"] = results[0].bboxes.clone()
        detections["scores"] = results[0].scores.clone()
        detections["labels"] = results[0].labels.clone()
        return results

    det.bbox_head.predict = capture_predict

    frame_s = []
    for index in range(args.frames):
        state["frame"] = index
        frame = read_frame(args.video, args.frame + index)
        t0 = time.perf_counter()
        result = inference_masa(
            model,
            frame,
            frame_id=index,
            video_len=args.frames,
            test_pipeline=pipeline,
            text_prompt=args.text,
            fp16=False,
        )
        frame_s.append(time.perf_counter() - t0)
        track = result[0].pred_track_instances
        keep_seq("frame.bgr", torch.from_numpy(np.ascontiguousarray(frame)), torch.uint8)
        keep_seq("det.boxes", detections["boxes"])
        keep_seq("det.scores", detections["scores"])
        keep_seq("track.boxes", track.bboxes)
        keep_seq("track.scores", track.scores)
        keep_seq("track.ids", track.instances_id, torch.int64)
        if index == 0:
            first, first_track, first_dets = frame, track, dict(detections)
        print(f"frame {index}: {len(track)} tracks, {frame_s[-1]:.1f} s", flush=True)
    for hook in hooks:
        hook.remove()
    frame, track, detections = first, first_track, first_dets
    height, width = frame.shape[:2]

    tokenizer = det.language_model.tokenizer
    caption = det.track_text_prompt[0]
    if isinstance(caption, list):
        caption = caption[0]
    if not caption.endswith("."):
        caption = caption + det._special_tokens
    ids = tokenizer(
        [caption], padding="max_length" if det.language_model.pad_to_max else "longest",
        return_tensors="pt",
    )["input_ids"]
    tensors["text.input_ids"] = ids.to(torch.int64)
    assert ids.shape[1] == tensors["text.embedded"].shape[1], (ids.shape, caption)

    tensors["frame.bgr"] = torch.from_numpy(np.ascontiguousarray(frame))
    state["frame"] = 0
    keep("det.boxes", detections["boxes"])
    keep("det.scores", detections["scores"])
    tensors["det.labels"] = detections["labels"].to(torch.int64)
    keep("track.boxes", track.bboxes)
    keep("track.scores", track.scores)
    tensors["track.ids"] = track.instances_id.to(torch.int64)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"frame{args.frame}"
    save_file(tensors, str(stem) + ".safetensors")
    if args.frames > 1:
        save_file(sequence, str(OUT / f"frames{args.frame}-{args.frame + args.frames - 1}.safetensors"))

    above = detections["scores"] >= args.score_thr
    report = {
        "video": args.video,
        "frame": args.frame,
        "frames": args.frames,
        "frame_size": [width, height],
        "text": args.text,
        "caption": caption,
        "input_ids": ids[0].tolist(),
        "entities": [list(e) if isinstance(e, (list, tuple)) else e for e in det.track_entities],
        "token_positive_map": {
            str(k): v for k, v in (det.token_positive_maps[0] or {}).items()
        },
        "load_s": round(load_s, 1),
        "frame_s": [round(s, 1) for s in frame_s],
        "detections": len(detections["scores"]),
        "above_thr": int(above.sum()),
        "top": [
            {"box": [round(float(v), 2) for v in box], "score": round(float(score), 4)}
            for box, score in zip(detections["boxes"][:20], detections["scores"][:20])
        ],
        "tracks": [
            {"id": int(i), "box": [round(float(v), 2) for v in b], "score": round(float(s), 4)}
            for i, b, s in zip(track.instances_id, track.bboxes, track.scores)
            if float(s) >= args.score_thr
        ],
        "shapes": {name: list(value.shape) for name, value in tensors.items()},
    }
    (Path(str(stem) + ".json")).write_text(json.dumps(report, indent=2) + "\n")

    view = frame.copy()
    for box, score in zip(detections["boxes"][above], detections["scores"][above]):
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        cv2.rectangle(view, (x0, y0), (x1, y1), (255, 180, 40), 3)
        cv2.putText(view, f"{float(score):.2f}", (x0, max(20, y0 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 180, 40), 2, cv2.LINE_AA)
    cv2.imwrite(str(stem) + ".jpg", view)

    print(json.dumps({k: report[k] for k in ("caption", "input_ids", "load_s", "frame_s",
                                             "detections", "above_thr")}, indent=1))


if __name__ == "__main__":
    main()
