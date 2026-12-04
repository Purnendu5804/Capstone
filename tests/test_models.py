"""Tests for HeavyModel protocol, registry, ReferenceLookupModel, and MockHeavyModel."""

from pathlib import Path

import numpy as np
import pytest

from capstone.contracts.types import QueueItem, ResultItem, Tile
from capstone.models import (
    HeavyModel,
    InferenceResult,
    MockHeavyModel,
    ReferenceLookupModel,
    build_model,
    list_models,
    register_model,
)
from capstone.reference import ReferenceTable


def _make_tile(tile_id: str = "t_01") -> Tile:
    return Tile(
        tile_id=tile_id,
        strip_id="s1",
        row=0,
        col=0,
        pixels=np.zeros((16, 16, 4), dtype=np.uint16),
        band_names=("B02", "B03", "B04", "B08"),
        timestamp=1.0,
    )


class TestQueueItemAndResultItem:
    """Verify QueueItem protocol on Tile and ResultItem."""

    def test_tile_and_result_item_conform_to_queue_item(self) -> None:
        tile = _make_tile("t_01")
        res = ResultItem(
            tile_id="t_01",
            size_bytes=256,
            is_valuable=True,
            confidence=0.95,
            capture_timestamp=1.0,
        )
        assert isinstance(tile, QueueItem)
        assert isinstance(res, QueueItem)
        assert tile.key == "t_01"
        assert res.key == "result:t_01"
        assert tile.kind == "raw"
        assert res.kind == "result"
        assert res.size_bytes == 256


class TestHeavyModels:
    """Tests for HeavyModel implementations and registry."""

    def test_reference_lookup_model(self, tmp_path: Path) -> None:
        ref_csv = tmp_path / "ref.csv"
        ref_csv.write_text(
            "tile_id,is_valuable,label,confidence,heavy_time_s\n"
            "t_01,1,ship,0.92,1.5\n"
            "t_02,0,cloud,0.88,1.2\n",
            encoding="utf-8",
        )
        table = ReferenceTable.from_csv(ref_csv)
        model = ReferenceLookupModel(table)
        assert isinstance(model, HeavyModel)

        r1 = model.infer(_make_tile("t_01"))
        assert r1 == InferenceResult(label="ship", confidence=0.92, is_valuable=True)

        r2 = model.infer(_make_tile("t_02"))
        assert r2 == InferenceResult(label="cloud", confidence=0.88, is_valuable=False)

    def test_mock_heavy_model_with_valuable_set(self) -> None:
        model = MockHeavyModel(valuable_tile_ids={"t_01"})
        assert isinstance(model, HeavyModel)
        assert model.infer(_make_tile("t_01")).is_valuable is True
        assert model.infer(_make_tile("t_02")).is_valuable is False

    def test_registry_builtins_and_custom(self) -> None:
        assert "reference_lookup" in list_models()
        assert "mock_heavy" in list_models()

        m = build_model("mock_heavy", valuable_tile_ids={"t_01"})
        assert isinstance(m, MockHeavyModel)

        class CustomModel:
            name = "custom_heavy"

            def infer(self, tile: Tile) -> InferenceResult:
                return InferenceResult(label="custom", confidence=0.75, is_valuable=True)

        register_model("custom_heavy", CustomModel)
        built = build_model("custom_heavy")
        assert built.infer(_make_tile("t_01")).label == "custom"

        with pytest.raises(KeyError, match="Unknown heavy model"):
            build_model("missing_model")
