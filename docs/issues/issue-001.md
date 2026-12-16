# masa-burn demo issue

Date: 2026-12-15. Clip: `minions_rush_out.mp4` (1920×1080, 91 frames, 23.976 fps). Prompt: `yellow_minions`. Checkpoint: `gdino_masa.pth` (1,091,120,775 bytes, 1,170 tensors under `state_dict`).

## What was done

The crate can open that clip, resize each frame the way the Swin-B config does (1920×1080 becomes 1333×750, then pad to 1344×768), and write `demo_outputs/minions_rush_out.mp4`. Decode and encode stay on ffmpeg with `-hwaccel none`. One frame is in memory at a time.

These pieces run and have tests:

- Text cleaning. `yellow_minions` becomes `yellow minions`.
- Tracker memory and id assignment: bi-softmax, cosine, distance gate, distractor suppression, momentum 0.8, drop after 10 frames. Embeddings stay on the host.
- A small Swin, BERT, and DINO stack (`GroundingStack::tiny`) with a real forward on an 8×8 map. `SwinConfig::swin_b` and `BertConfig::base` record the checkpoint shapes. Tests do not construct those full models.
- Sampling helpers: RoIAlign, one deformable sample, and a deformable-attention mix. `MsDeformAttn` and `ModulatedDeformConv` are modules with learned offset and mask layers. Shifted windows and a relative-position table are on the Swin block.
- Name-for-name load of `detector.backbone.patch_embed`. Four tensors copy in: `projection.weight`, `projection.bias`, `norm.weight`, `norm.bias`. A test checks the first kernel values against the file (`0.03551, 0.06486, -0.028233, -0.043423`). Each demo frame runs that convolution and drops the activation.

The last demo run printed:

```text
weights     bound 4 tensors by checkpoint name
boxes       0 drawn across the clip
```

The output file is 2.6 MB. It is the clip with no rectangles.

## What is wrong

The video is empty of boxes because the detection head never runs. Binding four patch-embed tensors does not produce a box. The file has 1,170 tensors. The other 1,166 are not copied.

Top-level counts from a CPU `torch.load` of `state_dict`:

| Prefix | Tensors |
| --- | --- |
| `detector` | 1071 |
| `masa_adapter` | 69 |
| `track_head` | 16 |
| `roi_head` | 8 |
| `rpn_head` | 6 |

`detector` includes the Swin backbone (patch embed, four stages, the stage-2 block list alone is 255 tensors), BERT (`detector.language_model.language_backbone.body`, 199 tensors), six encoder layers, six fusion layers, six text layers, six decoder layers, and `bbox_head.reg_branches`. `masa_adapter` is the FPN plus three `dyhead_blocks`. `track_head.embed_head` is the 256-d embedding.

Burn copies a checkpoint only into a module whose field path is that key. Our Swin block is `attn.q` / `attn.k` / `attn.v`. The checkpoint stores one matrix, `attn.w_msa.qkv.weight` of shape `(384, 128)`. The feed-forward key is `ffn.layers.0.0.weight`, an extra `.0` because mmdet wraps the linear in a sequential. A module that does not use those names loads nothing for them. The first load attempt applied zero tensors for that reason: a `patch_embed` filter ran before the prefix was stripped, so every key was skipped. Removing the filter bound the four patch-embed tensors.

The operators in this crate are not the ones those weights expect.

- Checkpoint multi-scale deformable attention has learned offsets over several heads and four levels. `ms_deform_attn` adds a few samples. `MsDeformAttn` has the linear maps, then multiplies the projected tokens by the mean attention weight.
- `ModulatedDeformConv2d` is a 3×3 convolution that gathers with an offset and a mask. The module here runs a normal 3×3 and mixes in the mean of the offset and the mask.
- RoIAlign in the config uses sampling ratio 0, which is several points per bin. The demo path still uses one sample at the bin center.
- Swin-B in the checkpoint is a 4×4 patch embed, shifted windows, and a relative-position bias table of shape `(529, 4)` plus an index buffer. The tiny forward used in tests does not load those tables. `GroundingStack::swin_b` can allocate a Swin-B and a BERT-base, and it does not read `gdino_masa.pth`.

`track_frame` therefore still returns an empty list after the patch embedding. The drawer only paints a box when a detection has a score of at least 0.2. Zero detections means zero boxes.

## What else showed up

- This machine has no `nvcc`. `--features cuda` cannot be built. The demo device is Flex CPU. That did not cause the empty boxes.
- A full Python MASA demo on this 1920×1080 clip was started earlier and the laptop died. That process held Grounding DINO on the 4 GB GPU. It was not restarted. The Rust demo does not do that.
- `docs/architecture.md` still says the network steps are unimplemented. That file is behind the crate. The crate has the layers above, and it still does not run the mmdet graph that owns the 1,170 keys.
