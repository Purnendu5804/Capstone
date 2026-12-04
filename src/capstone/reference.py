"""Reference ground truth table for evaluating tile prioritization."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceEntry:
    """Ground truth reference record for a single tile."""

    tile_id: str
    is_valuable: int
    label: str | None = None
    confidence: float | None = None
    heavy_time_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tile_id, str) or not self.tile_id.strip():
            raise ValueError(f"tile_id must be a non-empty string, got {self.tile_id!r}")
        if self.is_valuable not in (0, 1):
            raise ValueError(f"is_valuable must be 0 or 1, got {self.is_valuable!r}")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")
        if self.heavy_time_s is not None and self.heavy_time_s < 0.0:
            raise ValueError(f"heavy_time_s must be non-negative, got {self.heavy_time_s!r}")


class ReferenceTable:
    """Lookup table of ground truth tile labels loaded from CSV."""

    def __init__(self, entries: dict[str, ReferenceEntry]) -> None:
        self._entries = dict(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, tile_id: str) -> bool:
        return tile_id in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def keys(self) -> list[str]:
        """Return all tile_ids in the reference table."""
        return list(self._entries.keys())

    def lookup(self, tile_id: str) -> ReferenceEntry:
        """Return ReferenceEntry for tile_id, raising KeyError if absent."""
        if tile_id not in self._entries:
            raise KeyError(f"Tile ID {tile_id!r} not found in ReferenceTable")
        return self._entries[tile_id]

    @classmethod
    def from_csv(
        cls,
        path: Path | str,
        manifest_path: Path | str | None = None,
    ) -> ReferenceTable:
        """Load and validate a ReferenceTable from a CSV file.

        Args:
            path: Path to reference CSV with columns tile_id, is_valuable (0/1),
                and optional label, confidence, heavy_time_s.
            manifest_path: Optional path to manifest.csv; when provided, validates that
                every tile_id in the manifest has a corresponding row in the reference.
        """
        csv_path = Path(path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Reference CSV not found: {csv_path}")

        entries: dict[str, ReferenceEntry] = {}
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required = {"tile_id", "is_valuable"}
            if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
                raise ValueError(
                    f"Reference CSV must contain columns {sorted(required)}, "
                    f"found: {reader.fieldnames}"
                )

            for row in reader:
                tile_id = (row.get("tile_id") or "").strip()
                if not tile_id:
                    raise ValueError("Reference CSV contains an empty tile_id")
                if tile_id in entries:
                    raise ValueError(f"Duplicate tile_id in reference CSV: {tile_id!r}")

                raw_val = (row.get("is_valuable") or "").strip()
                if raw_val not in ("0", "1"):
                    raise ValueError(
                        f"is_valuable for tile {tile_id!r} must be 0 or 1, got {raw_val!r}"
                    )
                is_valuable = int(raw_val)

                raw_label = (row.get("label") or "").strip()
                label = raw_label if raw_label else None

                raw_conf = (row.get("confidence") or "").strip()
                confidence = float(raw_conf) if raw_conf else None

                raw_ht = (row.get("heavy_time_s") or "").strip()
                heavy_time_s = float(raw_ht) if raw_ht else None

                entries[tile_id] = ReferenceEntry(
                    tile_id=tile_id,
                    is_valuable=is_valuable,
                    label=label,
                    confidence=confidence,
                    heavy_time_s=heavy_time_s,
                )

        if manifest_path is not None:
            m_path = Path(manifest_path)
            if not m_path.is_file():
                raise FileNotFoundError(f"Manifest CSV not found: {m_path}")
            with m_path.open("r", encoding="utf-8") as f:
                m_reader = csv.DictReader(f)
                if not m_reader.fieldnames or "tile_id" not in m_reader.fieldnames:
                    raise ValueError(
                        f"Manifest CSV must contain 'tile_id' column, found: {m_reader.fieldnames}"
                    )
                manifest_ids = [
                    (r.get("tile_id") or "").strip() for r in m_reader
                ]
            missing = [tid for tid in manifest_ids if tid not in entries]
            if missing:
                raise ValueError(
                    f"Reference CSV is missing rows for {len(missing)} manifest tile(s): "
                    f"{missing[:5]}"
                )

        return cls(entries)
