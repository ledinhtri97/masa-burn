# Model zoo

This crate loads one checkpoint. The other MASA variants stay in the [upstream model zoo](https://github.com/siyuanliii/masa/blob/main/docs/model_zoo.md).

| Model | Config | Weights | Here |
| --- | --- | --- | --- |
| MASA-GroundingDINO | `configs/masa-gdino/masa_gdino_swinb_inference.py` | [gdino_masa.pth](https://huggingface.co/dereksiyuanli/masa/resolve/main/gdino_masa.pth) | Scaffold. Memory and text prompt only. |

Upstream reports this checkpoint, with public Detic-SwinB detections, at TAO AssocA 44.6 and TETA 46.7, BDD MOT AssocA 53.1 and mIDF1 55.7, BDD MOTS AssocA 53.3 and mIDF1 48.9. Those numbers are from the upstream table. This crate has not reproduced them.

Detector text is a noun phrase. Several classes are separated by ` . `, as in the upstream demo: `"giraffe . lion . zebra"`.
