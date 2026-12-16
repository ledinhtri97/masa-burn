# Architecture

MASA-GroundingDINO is one model with a detector and an appearance adapter. The upstream class is `MASA` in `masa/models/mot/masa.py`, with `detector.type = GroundingDINOMasa` and `tracker.type = MasaTaoTracker`.

A frame takes this path. Every step is in this crate and matches upstream on reference frames.

1. The BGR frame is cast to float32 and resized with bilinear sampling so the long side fits 1333 and the short side 800, keeping aspect ratio. It is turned into RGB, normalized with the ImageNet mean and std, and padded with zeros to a multiple of 32 (`preprocess.rs`).
2. The text prompt gets `". "` appended and is tokenized with `bert-base-uncased` WordPiece. Tokens attend only within their phrase, and position ids restart after each `.` (`tokenizer.rs`). BERT and `text_feat_map` turn the tokens into 256-d features. Upstream computes them once per prompt; `Masa` does too.
3. Swin-B extracts three feature levels (strides 8, 16, 32). `ChannelMapper` maps them to 256 channels and adds a fourth level at stride 64.
4. Six encoder layers each fuse image and text tokens, run text self-attention, and run multi-scale deformable attention over the image tokens. Padding is masked at every level.
5. The 900 image tokens whose features best match the text become box queries. Six decoder layers refine them with self-attention, attention to the text, and deformable attention to the image. The last layer's boxes are scored by the mean match with each phrase's tokens, and the top 300 are scaled back to source pixels (`models/detector.rs`).
6. The MASA adapter is an FPN (inputs 256, 512, 1024, five outputs of 256) and `DeformFusion` (three DyHead blocks of modulated deformable convolutions, 256 channels), on the same Swin features the detector uses (`models/adapter.rs`). `MasaTrackHead` pools each of the 300 boxes with RoIAlign at 7×7 from the first three levels and emits a 256-d embedding (`models/track_head.rs`).
7. `MasaTaoTracker` matches those embeddings to a memory of ten frames. Momentum on an existing id is `0.8`. `frame_id == 0` calls `reset`, which drops every track in the process, not one id. The matching is in `models/tracker.rs`; `Masa::track_frame` runs steps 1 to 7.

`inference_masa` has no box argument. After the call, the caller keeps `pred_track_instances.bboxes`, `.scores`, and `.instances_id`, and chooses the id with the highest overlap against the annotator's keyframe.
