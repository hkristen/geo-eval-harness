"""Per-image test confusions are written next to the result CSVs."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.main import _save_confusions


def test_confusions_are_saved_by_config_hash(tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(
        {"model": {"name": "rcf"}, "datasets": ["flair2"], "output": {"directory": str(tmp_path)}}
    )
    confusions = torch.randint(0, 50, (4, 3, 3))
    _save_confusions(cfg, "abc123", confusions)
    saved = load_file(str(tmp_path / "confusions" / "abc123.safetensors"))["confusions"]
    assert torch.equal(saved, confusions.to(torch.int64))
