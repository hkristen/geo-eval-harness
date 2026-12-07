"""Control that swaps one input band between samples of the same split."""

import random

from torch.utils.data import Dataset


def sattolo_derangement(size: int, seed: int) -> list[int]:
    """Return a seeded permutation of ``range(size)`` that is one cycle and has no fixed point.

    Args:
        size: Number of samples, at least 2.
        seed: Seed of the shuffle.

    Returns:
        ``perm`` where ``perm[i]`` is the index whose band replaces sample ``i``'s.

    Raises:
        ValueError: If ``size`` is below 2.
    """
    if size < 2:
        raise ValueError(f"A derangement needs at least 2 samples, got {size}.")
    rng = random.Random(seed)
    perm = list(range(size))
    for i in range(size - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


class BandDerangedDataset(Dataset):
    """Replace one channel of each sample with that channel of another sample of the split.

    The partner of sample ``i`` is fixed by a seeded Sattolo derangement over the whole split, so
    no sample keeps its own band and the pairing does not depend on batching or epoch.

    Args:
        dataset: Split whose samples are dicts with an ``image`` tensor of shape ``(..., C, H, W)``.
        channel: Index of the channel to replace.
        seed: Seed of the derangement.
    """

    def __init__(self, dataset: Dataset, channel: int, seed: int) -> None:
        self.dataset = dataset
        self.channel = channel
        self.partners = sattolo_derangement(len(dataset), seed)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return len(self.partners)

    def __getitem__(self, index: int) -> dict:
        sample = dict(self.dataset[index])
        donor = self.dataset[self.partners[index]]["image"]
        image = sample["image"].clone()
        image[..., self.channel, :, :] = donor[..., self.channel, :, :]
        sample["image"] = image
        return sample
