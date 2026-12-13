"""Build per-pixel confidence maps from SAM 2 masks already saved by
extract_semantics.py (semantics/masks/*_masks.npz). No SAM 2 / GPU needed.

Each pixel gets the confidence of the mask that owns it in the label map
(higher predicted-IoU masks are painted last, exactly as in
_build_label_map). Pixels owned by no mask get 0.

Usage:
    python preprocess/build_conf_maps.py --dataset_path data/dnerf/standup --scheme iou   (plain script: needs only numpy)
Writes semantics/conf_<scheme>/<frame>_conf.npy  (H, W, float16, in [0, 1]).

Schemes:
    iou        predicted_iou
    stability  stability_score
    iou_stab   predicted_iou * stability_score
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCHEMES = {
    "iou": lambda iou, stab: iou,
    "stability": lambda iou, stab: stab,
    "iou_stab": lambda iou, stab: iou * stab,
}


def build_conf_map(npz_path: Path, scheme: str) -> np.ndarray:
    data = np.load(str(npz_path), allow_pickle=False)
    meta = json.loads(str(data["metadata"]))
    n = int(meta["num_masks"])
    H, W = meta["image_shape"]
    conf = np.zeros((H, W), dtype=np.float32)
    fn = SCHEMES[scheme]
    scores = [float(np.clip(fn(meta[f"mask_{i}_iou"], meta[f"mask_{i}_stability"]), 0.0, 1.0))
              for i in range(n)]
    # Same overwrite order as _build_label_map: lowest IoU first, highest last.
    for i in reversed(range(n)):
        seg = data[f"mask_{i}"].astype(bool)
        conf[seg] = scores[i]
    return conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--scheme", default="iou", choices=sorted(SCHEMES))
    a = ap.parse_args()

    sem = Path(a.dataset_path) / "semantics"
    out = sem / f"conf_{a.scheme}"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((sem / "masks").glob("*_masks.npz"))
    if not files:
        raise SystemExit(f"No mask files in {sem / 'masks'} - run extract_semantics first.")
    vals = []
    for f in files:
        conf = build_conf_map(f, a.scheme)
        frame = f.name[: -len("_masks.npz")]
        np.save(str(out / f"{frame}_conf.npy"), conf.astype(np.float16))
        covered = conf[conf > 0]
        if covered.size:
            vals.append(covered)
    allv = np.concatenate(vals) if vals else np.zeros(1)
    print(f"[conf] wrote {len(files)} maps to {out}")
    print(f"[conf] labeled-pixel confidence: mean={allv.mean():.3f} std={allv.std():.3f} "
          f"min={allv.min():.3f} p10={np.percentile(allv, 10):.3f}")
    print("[conf] If std is tiny, weighting will barely differ from uniform - report that honestly.")


if __name__ == "__main__":
    main()
