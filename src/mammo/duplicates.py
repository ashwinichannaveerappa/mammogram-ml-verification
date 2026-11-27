"""Find near-duplicate images by pixel content.

Images are shrunk to 64 x 64 and compared by correlation. Pairs at or above 0.99 are the same image.
"""
import numpy as np
from skimage.transform import resize

THUMB_SIZE = 64


def thumbnail(img: np.ndarray, size: int = THUMB_SIZE) -> np.ndarray:
    return resize(img, (size, size), anti_aliasing=True)


def near_duplicate_pairs(thumbs: dict[str, np.ndarray], threshold: float) -> list[tuple[str, str, float]]:
    """All pairs (a, b, correlation) with correlation >= threshold, a < b."""
    ids = sorted(thumbs)
    if len(ids) < 2:
        return []
    x = np.stack([thumbs[i].ravel() for i in ids]).astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x /= np.where(norms == 0, 1, norms)
    corr = x @ x.T
    a, b = np.nonzero(np.triu(corr >= threshold, k=1))
    return [(ids[i], ids[j], float(corr[i, j])) for i, j in zip(a, b, strict=True)]


def duplicate_groups(ids: list[str], pairs: list[tuple[str, str, float]]) -> dict[str, str]:
    """Union-find: map every id to a group name (the smallest id in its group)."""
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}
