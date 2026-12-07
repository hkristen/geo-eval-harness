"""Contracts for the fixed band derangement control."""

import pytest
import torch

from geo_eval_harness.datasets import loading
from geo_eval_harness.datasets.derangement import BandDerangedDataset, sattolo_derangement


@pytest.mark.parametrize("size", [2, 3, 50])
def test_derangement_is_one_cycle_without_fixed_points(size: int) -> None:
    perm = sattolo_derangement(size, seed=0)
    assert all(perm[i] != i for i in range(size))
    visited, current = 0, 0
    while True:
        current = perm[current]
        visited += 1
        if current == 0:
            break
    assert visited == size


def test_derangement_is_deterministic_and_seeded() -> None:
    assert sattolo_derangement(50, seed=3) == sattolo_derangement(50, seed=3)
    assert sattolo_derangement(50, seed=3) != sattolo_derangement(50, seed=4)
    with pytest.raises(ValueError, match="at least 2"):
        sattolo_derangement(1, seed=0)


class _Samples:
    def __init__(self, images: torch.Tensor) -> None:
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"image": self.images[index].clone(), "mask": torch.tensor(index)}


@pytest.mark.parametrize("shape", [(5, 3, 4, 4), (5, 2, 3, 4, 4)])
def test_only_the_named_channel_is_taken_from_the_partner(shape: tuple[int, ...]) -> None:
    channels = shape[-3]
    images = torch.rand(*shape)
    samples = _Samples(images)
    deranged = BandDerangedDataset(samples, channel=1, seed=0)
    assert len(deranged) == 5
    for i in range(5):
        image = deranged[i]["image"].movedim(-3, 0)
        own = images[i].movedim(-3, 0)
        partner = images[deranged.partners[i]].movedim(-3, 0)
        assert deranged.partners[i] != i
        torch.testing.assert_close(image[[c for c in range(channels) if c != 1]], own[[0, 2]])
        torch.testing.assert_close(image[1], partner[1])
        assert deranged[i]["mask"] == i
    torch.testing.assert_close(samples[0]["image"], images[0])


def test_get_datasets_deranges_every_split_and_checks_the_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Bench:
        rgb_bands = ("red", "green", "blue")
        supports_partitions = False

        @classmethod
        def resolve_band_specs(cls, selection: object) -> list[object]:
            names = ["red", "green", "blue", "elevation"] if selection == "all" else selection
            return [type("Spec", (), {"name": n}) for n in names]

        def get_dataset(self, split: str, **_kwargs: object) -> _Samples:
            return _Samples(torch.rand(4, 4, 2, 2))

    monkeypatch.setattr(loading, "get_bench_dataset_class", lambda _name: _Bench)
    bands = ["red", "blue", "elevation"]
    train, _, val_loader, test_loader = loading.get_datasets(
        "flair2", return_val=True, num_workers=0, bands=bands, shuffle_band="elevation"
    )
    for split in (train, val_loader.dataset, test_loader.dataset):
        assert isinstance(split, BandDerangedDataset)
        assert split.channel == 2
    with pytest.raises(ValueError, match="not among the selected bands"):
        loading.get_datasets("flair2", num_workers=0, bands=bands, shuffle_band="green")
