"""Contracts for the segmentation side branch over input channels the backbone does not see."""

import pytest
import torch

from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import SegmentationConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.main import split_side_bands
from geo_eval_harness.models.segmentation_heads import SideFusedNeck
from geo_eval_harness.segmentation_probe import SegmentationProbe
from tests.support.numerical import isolated_torch_rng as isolated_torch_rng
from tests.test_segmentation import _VIT_LAYERS, NUM_CLASSES, FourBlockViT

pytestmark = pytest.mark.usefixtures("isolated_torch_rng")

_FLAIR2 = get_bench_dataset_class("flair2")


def _probe(side_branch: str, bands: list[str]) -> SegmentationProbe:
    return SegmentationProbe(
        FourBlockViT(),
        _VIT_LAYERS,
        NUM_CLASSES,
        head_type="upernet",
        hidden_dim=8,
        neck="vit",
        side_branch=side_branch,
        side_bands=_FLAIR2.resolve_band_specs(bands),
    ).eval()


def test_side_branch_starts_as_the_rgb_model_and_learns_from_the_extra_channels() -> None:
    probe = _probe("extra", ["nir", "elevation"])
    assert isinstance(probe.head.neck, SideFusedNeck)
    x = torch.rand(2, 5, 64, 64) * 255
    other = x.clone()
    other[:, 3:] = torch.rand(2, 2, 64, 64) * 255

    with torch.no_grad():
        assert torch.equal(probe(x), probe(other))
        assert torch.equal(probe.head.neck.side_input, other[:, 3:])
        for proj in probe.head.neck.proj:
            proj.weight.normal_()
        assert not torch.allclose(probe(x), probe(other))


def test_rgb_side_branch_copies_the_backbone_channels() -> None:
    probe = _probe("rgb", ["red", "green", "blue"])
    x = torch.rand(2, 3, 64, 64)
    assert probe(x).shape == (2, NUM_CLASSES, 64, 64)
    assert torch.equal(probe.head.neck.side_input, x)


def _run(bands: list[str], side_branch: str) -> RunConfig:
    return RunConfig.model_validate(
        {
            "model": {"name": "timm/vit/vit_large_patch16_dinov3"},
            "datasets": ["flair2"],
            "input": {"bands": bands},
            "segmentation": {
                "head": "upernet",
                "neck": "vit",
                "cache_features": False,
                "side_branch": side_branch,
            },
        }
    )


def test_split_side_bands_gives_the_backbone_rgb_and_the_side_branch_the_rest() -> None:
    cfg = _run(["red", "green", "blue", "nir", "elevation"], "extra")
    backbone, side = split_side_bands(cfg, _FLAIR2())
    assert [b.name for b in backbone] == ["red", "green", "blue"]
    assert [b.name for b in side] == ["nir", "elevation"]
    assert cfg.segmentation.method == "seg-upernet-side"
    with pytest.raises(ValueError, match="start with"):
        split_side_bands(_run(["nir", "red", "green", "blue"], "extra"), _FLAIR2())
    with pytest.raises(ValueError, match="RGB bands only"):
        split_side_bands(_run(["red", "green", "blue", "nir"], "rgb"), _FLAIR2())


def test_side_branch_config_needs_a_neck_and_input_images() -> None:
    with pytest.raises(ValueError, match="side_branch needs a neck"):
        SegmentationConfig(head="upernet", neck="vit", side_branch="extra")
    with pytest.raises(ValueError, match="side_branch needs a neck"):
        SegmentationConfig(head="upernet", cache_features=False, side_branch="extra")
