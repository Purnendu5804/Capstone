"""Tests for ReferenceTable and FolderTileSource label consistency."""

from pathlib import Path

import pytest

from capstone.reference import ReferenceTable
from capstone.sources.folder import FolderTileSource, save_tiles_to_folder
from capstone.sources.synthetic import SyntheticTileSource


class TestReferenceTable:
    """Tests for ReferenceTable loading and validation."""

    def test_load_full_and_optional_columns(self, tmp_path: Path) -> None:
        ref_csv = tmp_path / "reference.csv"
        ref_csv.write_text(
            "tile_id,is_valuable,label,confidence,heavy_time_s\n"
            "t_01,1,urban,0.92,1.5\n"
            "t_02,0,cloud,,0.8\n",
            encoding="utf-8",
        )
        table = ReferenceTable.from_csv(ref_csv)
        assert len(table) == 2
        assert "t_01" in table

        e1 = table.lookup("t_01")
        assert e1.is_valuable == 1
        assert e1.label == "urban"
        assert e1.confidence == 0.92
        assert e1.heavy_time_s == 1.5

        e2 = table.lookup("t_02")
        assert e2.is_valuable == 0
        assert e2.label == "cloud"
        assert e2.confidence is None
        assert e2.heavy_time_s == 0.8

        with pytest.raises(KeyError, match="not found in ReferenceTable"):
            table.lookup("missing_id")

    def test_duplicate_tile_id_raises(self, tmp_path: Path) -> None:
        ref_csv = tmp_path / "reference.csv"
        ref_csv.write_text(
            "tile_id,is_valuable\n"
            "t_01,1\n"
            "t_01,0\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate tile_id in reference CSV"):
            ReferenceTable.from_csv(ref_csv)

    def test_invalid_is_valuable_raises(self, tmp_path: Path) -> None:
        ref_csv = tmp_path / "reference.csv"
        ref_csv.write_text(
            "tile_id,is_valuable\n"
            "t_01,2\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must be 0 or 1"):
            ReferenceTable.from_csv(ref_csv)

    def test_manifest_validation_missing_tile_raises(self, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "tile_id,strip_id,row,col,timestamp\n"
            "t_01,s1,0,0,0.0\n"
            "t_02,s1,0,1,2.0\n",
            encoding="utf-8",
        )
        ref_csv = tmp_path / "reference.csv"
        ref_csv.write_text(
            "tile_id,is_valuable\n"
            "t_01,1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing rows for 1 manifest tile"):
            ReferenceTable.from_csv(ref_csv, manifest_path=manifest)

        # Adding t_02 makes it pass
        ref_csv.write_text(
            "tile_id,is_valuable\n"
            "t_01,1\n"
            "t_02,0\n",
            encoding="utf-8",
        )
        table = ReferenceTable.from_csv(ref_csv, manifest_path=manifest)
        assert len(table) == 2

    def test_folder_tile_source_accepts_reference_format(self, tmp_path: Path) -> None:
        src = SyntheticTileSource(num_tiles=3, height=16, width=16, seed=1)
        tiles = list(src.tiles())
        save_tiles_to_folder(tiles, tmp_path)

        ref_file = tmp_path / "labels.csv"
        lines = ["tile_id,is_valuable,label"]
        for i, t in enumerate(tiles):
            lines.append(f"{t.tile_id},{i % 2},test")
        ref_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        folder_src = FolderTileSource(tmp_path)
        assert folder_src.value(tiles[0].tile_id) == 0.0
        assert folder_src.value(tiles[1].tile_id) == 1.0
