"""Check on real weights and real FLAIR 2 tiles that the height channel changes UniverSat features.

Run from the repository root: python experiments_hm/check_dem_sensitivity.py [cuda:0]
"""

import logging
import sys

import torch

from geo_eval_harness.config.presets import NORMALIZATIONS, build_model, resolve_run_config
from geo_eval_harness.config.run import load_run_config
from geo_eval_harness.datasets.flair2 import FLAIR2

logger = logging.getLogger("check_dem_sensitivity")


def _block14(config: str, images: torch.Tensor, device: str) -> torch.Tensor:
    eff, preset = resolve_run_config(load_run_config(config), "flair2")
    bands = FLAIR2.resolve_band_specs(eff.input.bands)
    model = build_model(
        preset,
        native_image_size=512,
        resized_from=None,
        bands=bands,
        normalization=NORMALIZATIONS[eff.input.normalization],
    ).to(device)
    model.eval()
    captured: list[torch.Tensor] = []
    hook = model.get_submodule("model.model.blocks.14").register_forward_hook(
        lambda _m, _i, out: captured.append(
            (out[0] if isinstance(out, tuple) else out).float().cpu()
        )
    )
    with torch.no_grad():
        model(images[:, : len(bands)].to(device))
    hook.remove()
    return captured[-1]


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def main() -> None:
    """Compare block 14 features for real, zeroed and rolled height."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    dataset = FLAIR2().get_dataset("val", bands=("red", "green", "blue", "nir", "elevation"))
    images = torch.stack([dataset[i]["image"] for i in range(0, 400, 100)]).float()
    logger.info(
        "batch %s, raw height mean %.2f max %.0f",
        tuple(images.shape),
        images[:, 4].mean(),
        images[:, 4].max(),
    )
    with_h = "experiments_hm/usat_rgbn_h_p16.yaml"
    real = _block14(with_h, images, device)
    zeroed = images.clone()
    zeroed[:, 4] = 0
    rolled = images.clone()
    rolled[:, 4] = images[:, 4].roll(1, 0)
    results = {
        "height zeroed": _rel(_block14(with_h, zeroed, device), real),
        "height rolled across the batch": _rel(_block14(with_h, rolled, device), real),
        "repeat of the same input": _rel(_block14(with_h, images, device), real),
    }
    no_h = _block14("experiments_hm/usat_rgbn_p16.yaml", images, device)
    if no_h.shape == real.shape:
        results["without the height modality"] = _rel(no_h, real)
    for name, value in results.items():
        logger.info("relative L2 change of block 14 output, %s: %.5f", name, value)
    ok = results["height zeroed"] > 1e-3 and results["height rolled across the batch"] > 1e-3
    ok = ok and results["repeat of the same input"] < 1e-4
    logger.info("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
