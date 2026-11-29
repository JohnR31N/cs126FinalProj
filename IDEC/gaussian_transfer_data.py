"""Official full-frame CUB-200 images and paired external background evaluations."""
import hashlib
import io
import math
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from PIL import Image
from scipy.ndimage import maximum_filter

from background_probe_study import eligible
from geometry_study import SIZE, placements
from varied_backgrounds import render, template_bank


CUB_RECORD = "https://data.caltech.edu/records/65de6-vp158"
CUB_URL = "https://data.caltech.edu/api/records/65de6-vp158/files/CUB_200_2011.tgz/content"
CUB_NAME = "CUB_200_2011.tgz"
CUB_MD5 = "97eceeb196236b17998738112f37df78"
CUB_BYTES = 1150585339


def cub_archive(cache):
    folder = cache / "cub200_gray"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / CUB_NAME
    if path.is_file() and path.stat().st_size == CUB_BYTES:
        with path.open("rb") as src:
            if hashlib.file_digest(src, "md5").hexdigest() == CUB_MD5:
                return path
    with NamedTemporaryFile(dir=folder, delete=False) as dst:
        pending = Path(dst.name)
    try:
        digest = hashlib.md5()
        with requests.get(CUB_URL, params={"download": "1"}, stream=True, timeout=(20, 120)) as res:
            res.raise_for_status()
            with pending.open("wb") as dst:
                for piece in res.iter_content(1024 * 1024):
                    dst.write(piece)
                    digest.update(piece)
        if pending.stat().st_size != CUB_BYTES or digest.hexdigest() != CUB_MD5:
            raise ValueError("Incomplete CUB archive or incorrect CaltechDATA checksum")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def protected_rectangle(box, width, height):
    """Integer half-open region on the 28x28 grid, with a one-pixel guard."""
    x, y, w, h = box
    return (max(0, math.floor(28 * x / width) - 1), max(0, math.floor(28 * y / height) - 1),
            min(28, math.ceil(28 * (x + w) / width) + 1), min(28, math.ceil(28 * (y + h) / height) + 1))


def load_cub(cache, cfg):
    keys = ("images.txt", "image_class_labels.txt", "train_test_split.txt", "bounding_boxes.txt")
    metadata, records = {}, {}
    prefix = "CUB_200_2011/"
    with tarfile.open(cub_archive(cache), mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if name in keys:
                lines = tar.extractfile(member).read().decode("utf-8").splitlines()
                metadata[name] = {int(k): value for k, value in (line.split(maxsplit=1) for line in lines)}
            elif name.startswith("images/") and name.lower().endswith(".jpg") and "/._" not in name:
                with Image.open(io.BytesIO(tar.extractfile(member).read())) as original:
                    pixels = original.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
                    records[name[7:]] = np.asarray(pixels).reshape(-1), original.size
    expected_ids = set(range(1, 11789))
    if set(metadata) != set(keys) or any(set(m) != expected_ids for m in metadata.values()):
        raise ValueError("Incomplete CUB split or annotations")
    if set(records) != set(metadata["images.txt"].values()) or len(records) != len(expected_ids):
        raise ValueError("Incorrect CUB image membership")
    ids = np.arange(1, 11789)
    train_mask = np.array([int(metadata["train_test_split.txt"][i]) for i in ids])
    assert set(train_mask) == {0, 1}
    train_ids = np.random.default_rng(cfg["split_seed"]).permutation(ids[train_mask == 1])
    test_ids = ids[train_mask == 0]
    assert (len(train_ids), len(test_ids)) == (5994, 5794)
    images, evaluation = {}, {"train_ids": train_ids, "test_ids": test_ids}
    for domain, subset in (("train", train_ids), ("test", test_ids)):
        files = [records[metadata["images.txt"][i]] for i in subset]
        images[domain] = np.stack([pixels for pixels, _ in files]).astype(np.float32) / 255
        labels = [int(metadata["image_class_labels.txt"][i]) - 1 for i in subset]
        assert set(labels) == set(range(200))
        evaluation[domain + "_class"] = np.asarray(labels, dtype=np.uint8)
        if domain == "test":
            boxes = [tuple(map(float, metadata["bounding_boxes.txt"][i].split())) for i in subset]
            evaluation["guarded_boxes"] = np.asarray(
                [protected_rectangle(box, *size) for box, (_, size) in zip(boxes, files, strict=True)], dtype=np.uint8)
    return images, evaluation


def symbol_test(clean):
    ids = np.flatnonzero(eligible(clean))
    subset = clean[ids]
    if not len(ids):
        return subset, dict(eligible_ids=ids, boxes=np.empty((0, 2, 2), dtype=np.uint8),
                            types=np.empty((0, 2), dtype=np.uint8))
    boxes = placements(subset, 9201)
    bank = template_bank()[0]
    rng = np.random.default_rng(9202)
    types = rng.permutation(np.arange(2 * len(ids)) % len(bank)).reshape(-1, 2)
    marked = render(subset, boxes, types, bank)
    guard = maximum_filter(subset.reshape(-1, 28, 28) > 0, size=(1, 3, 3), mode="constant").reshape(subset.shape)
    assert not ((marked != subset) & guard).any() and np.all((marked != subset).any(1))
    return marked, dict(eligible_ids=ids, boxes=boxes.astype(np.uint8), types=types.astype(np.uint8))


def bird_test(clean, boxes):
    pixels = clean.reshape(-1, 28, 28)
    y, x = np.indices((28, 28))
    l, t, r, b = boxes.astype(int).T[:, :, None, None]
    assert np.all(l < r) and np.all(t < b) and max(r.max(), b.max()) <= 28
    protected = (x >= l) & (x < r) & (y >= t) & (y < b)
    dimmed = np.where(protected, pixels, np.float32(0.5) * pixels)
    np.testing.assert_array_equal(dimmed[protected], pixels[protected])
    return dimmed.reshape(clean.shape)
