"""Teste pentru pregătirea datelor - aici apar cele mai periculoase bug-uri în ML."""
import pandas as pd
import pytest
import torch

from busi.config import CLASSES, Config
from busi.data import (
    BUSIDataset,
    build_index,
    class_weights,
    clean_index,
    get_transforms,
    split_index,
)


@pytest.fixture(scope="module")
def index(synthetic_root):
    return build_index(synthetic_root)


def test_masks_are_not_indexed_as_images(index):
    """Regresie pentru capcana BUSI: măștile stau lângă imagini în același folder."""
    assert not index["filename"].str.contains("_mask").any()
    assert (index[index["label"] != "normal"]["n_masks"] >= 1).all()


def test_all_classes_present_with_correct_ids(index):
    assert set(index["label"]) == set(CLASSES)
    for cls, lid in index[["label", "label_id"]].drop_duplicates().itertuples(index=False):
        assert CLASSES[lid] == cls


def test_duplicates_are_removed(index):
    cleaned, report = clean_index(index)
    assert report["exact_duplicates_removed"] == 1
    assert cleaned["md5"].is_unique
    assert report["final"] == len(cleaned) == len(index) - 1


def test_conflicting_labels_are_dropped():
    df = pd.DataFrame({"md5": ["a", "a", "b"], "label": ["benign", "malignant", "normal"]})
    cleaned, report = clean_index(df)
    assert report["conflicting_labels_removed"] == 1
    assert list(cleaned["md5"]) == ["b"]


def test_split_is_disjoint_stratified_and_reproducible(index):
    cfg = Config()
    cleaned, _ = clean_index(index)
    a, b = split_index(cleaned, cfg), split_index(cleaned, cfg)
    assert (a["split"] == b["split"]).all(), "același seed => același split"
    assert set(a["split"]) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        assert set(a[a["split"] == split]["label"]) == set(CLASSES)
    assert a.groupby("md5")["split"].nunique().max() == 1, "nicio imagine în 2 seturi"


@pytest.mark.parametrize("train", [True, False])
def test_transforms_output_shape_and_normalization(index, train):
    ds = BUSIDataset(index.head(4), get_transforms(64, train=train), cache_size=80)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert x.dtype == torch.float32
    assert -3.5 < x.min() and x.max() < 3.5  # normalizat ImageNet, nu 0-255
    assert y in range(len(CLASSES))


def test_class_weights_favor_rare_classes():
    df = pd.DataFrame({"label_id": [0] * 10 + [1] * 30 + [2] * 20, "split": "train"})
    w = class_weights(df)
    assert w[0] > w[2] > w[1]
