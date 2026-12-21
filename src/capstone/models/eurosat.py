"""Pretrained EuroSAT heavy land-cover model using Hugging Face transformers on CPU."""

from __future__ import annotations

import csv
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from capstone.contracts.types import Tile
from capstone.models.base import InferenceResult
from capstone.sources.sentinel2 import Sentinel2WindowedSource

DEFAULT_EUROSAT_CHECKPOINT = "nielsr/swin-tiny-patch4-window7-224-finetuned-eurosat"
BUILT_UP_CLASS_KEYWORDS: tuple[str, ...] = ("residential", "industrial", "highway")
VALUE_PROB_THRESHOLD = 0.60


def tile_to_rgb_image(tile: Tile, reflectance_scale: float = 3000.0) -> Image.Image:
    """Convert a multi-band Sentinel-2 uint16 Tile to an 8-bit RGB PIL Image."""
    band_index = {b: i for i, b in enumerate(tile.band_names)}
    if all(b in band_index for b in ("B04", "B03", "B02")):
        rgb_idx = [band_index["B04"], band_index["B03"], band_index["B02"]]
        rgb = tile.pixels[:, :, rgb_idx].astype(np.float32)
    elif tile.pixels.shape[2] >= 3:
        rgb = tile.pixels[:, :, :3].astype(np.float32)
    else:
        gray = tile.pixels[:, :, 0:1].astype(np.float32)
        rgb = np.repeat(gray, 3, axis=2)

    scaled = np.clip(rgb / reflectance_scale, 0.0, 1.0) * 255.0
    return Image.fromarray(scaled.astype(np.uint8), mode="RGB")


class EuroSATHeavyModel:
    """Pretrained EuroSAT classifier implementing the frozen built-up mission rule.

    A tile is labeled valuable (is_valuable=True) if:
        P(Residential) + P(Industrial) + P(Highway) >= threshold (default 0.60).
    """

    def __init__(
        self,
        checkpoint: str = DEFAULT_EUROSAT_CHECKPOINT,
        threshold: float = VALUE_PROB_THRESHOLD,
        reflectance_scale: float = 3000.0,
        name: str = "eurosat",
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        self.checkpoint = checkpoint
        self.threshold = float(threshold)
        self.reflectance_scale = float(reflectance_scale)
        self.name = name

        # Lazy-loaded on first inference to avoid heavy import overhead at registry time
        self._processor = None
        self._model = None
        self._built_up_indices: list[int] = []
        self._id2label: dict[int, str] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._processor = AutoImageProcessor.from_pretrained(self.checkpoint)
        self._model = AutoModelForImageClassification.from_pretrained(self.checkpoint)
        self._model.to("cpu")
        self._model.eval()
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

        raw_id2label = getattr(self._model.config, "id2label", {})
        self._id2label = {int(k): str(v) for k, v in raw_id2label.items()}
        self._built_up_indices = [
            idx
            for idx, lbl in self._id2label.items()
            if any(kw in lbl.lower() for kw in BUILT_UP_CLASS_KEYWORDS)
        ]
        if not self._built_up_indices:
            raise RuntimeError(
                f"Checkpoint {self.checkpoint!r} labels {self._id2label} do not contain "
                f"any built-up keywords {BUILT_UP_CLASS_KEYWORDS}"
            )

    def infer(self, tile: Tile) -> InferenceResult:
        """Run CPU EuroSAT inference on a single tile and apply the frozen mission rule."""
        import torch

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        image = tile_to_rgb_image(tile, reflectance_scale=self.reflectance_scale)
        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        built_up_prob = float(np.sum(probs[self._built_up_indices]))
        built_up_prob = float(np.clip(built_up_prob, 0.0, 1.0))
        top_idx = int(np.argmax(probs))
        top_label = self._id2label.get(top_idx, f"class_{top_idx}")
        is_val = built_up_prob >= self.threshold

        return InferenceResult(
            label=top_label,
            confidence=built_up_prob,
            is_valuable=bool(is_val),
        )


def generate_reference_labels(
    scene_dirs: Sequence[Path],
    out_csv: Path | str,
    model: EuroSATHeavyModel | None = None,
    tile_size: int = 256,
    overlap: int = 0,
    max_nodata_fraction: float = 0.10,
) -> tuple[Path, int, int, float]:
    """Run unconstrained EuroSAT reference pass across Sentinel-2 scenes.

    Writes CSV with columns: tile_id, scene_id, is_valuable, label, confidence, heavy_time_s.
    Returns (out_path, total_tiles, valuable_tiles, prevalence_pct).
    """
    hm = model if model is not None else EuroSATHeavyModel()
    hm._ensure_loaded()

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    valuable = 0
    fieldnames = ["tile_id", "scene_id", "is_valuable", "label", "confidence", "heavy_time_s"]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for s_dir in scene_dirs:
            source = Sentinel2WindowedSource(
                scene_dir=s_dir,
                tile_size=tile_size,
                overlap=overlap,
                max_nodata_fraction=max_nodata_fraction,
            )
            scene_total = 0
            scene_val = 0
            for tile in source.tiles():
                t0 = time.perf_counter()
                res = hm.infer(tile)
                dt = time.perf_counter() - t0
                is_v = 1 if res.is_valuable else 0
                writer.writerow(
                    {
                        "tile_id": tile.tile_id,
                        "scene_id": tile.strip_id,
                        "is_valuable": is_v,
                        "label": res.label,
                        "confidence": f"{res.confidence:.6f}",
                        "heavy_time_s": f"{dt:.6f}",
                    }
                )
                total += 1
                valuable += is_v
                scene_total += 1
                scene_val += is_v
            pct = (100.0 * scene_val / scene_total) if scene_total else 0.0
            print(f"  {s_dir.name:<20} {scene_total:>4} tiles, {scene_val:>4} valuable ({pct:5.1f}%)")

    prevalence = (100.0 * valuable / total) if total else 0.0
    print(f"Reference pass complete: {valuable}/{total} valuable ({prevalence:.2f}%) -> {out_path}")
    return out_path, total, valuable, prevalence
