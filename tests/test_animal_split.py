"""Tests for cross-validation by animal on the species data: build_metadata.animal_id,
split_indices with group_of, and shortcut_baseline.py --split_by animal."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from build_metadata import animal_id  # noqa: E402
from saffron.data.datasets import split_indices, split_indices_by_sample  # noqa: E402

QUADRANTS = ["TL", "TR", "BL", "BR"]


# --- animal IDs from file names -----------------------------------------------------------------

@pytest.mark.parametrize("relative, expected", [
    ("mice/20230327_mouse_saline_p12_female_fs3_60x_cc1_TR.npy", "mouse_p12_fs3"),
    ("mice/20230327_mouse_saline_p45_ms2_60x_cc1_TL.npy", "mouse_p45_ms2"),        # no sex in the name
    ("rat/20230417_rat_nontreated_p70_male_m3_60x_cc1_TR.npy", "rat_p70_m3"),
    ("rat/20230417_rat_nontreated_p13_male_m3_60x_cc1_BL.npy", "rat_p13_m3"),     # same ID, other age
    ("rat/20230417_rat_nontreated_p13_female_f1_60x_cc1.npy", "rat_p13_f1"),      # no quadrant ending
])
def test_animal_id(tmp_path, relative, expected):
    assert animal_id(tmp_path / relative, tmp_path) == expected


def test_quadrants_of_one_image_share_the_animal(tmp_path):
    names = [tmp_path / "mice" / f"20230327_mouse_saline_p12_female_fs3_60x_cc1_{q}.npy" for q in QUADRANTS]
    assert {animal_id(n, tmp_path) for n in names} == {"mouse_p12_fs3"}


def test_animal_id_without_id_raises(tmp_path):
    # extract_animal_id would fall back to the first three name pieces (date-based); animal_id refuses
    with pytest.raises(ValueError, match="no animal ID"):
        animal_id(tmp_path / "mice" / "20230327_mouse_saline_p12_60x_cc1_TR.npy", tmp_path)


# --- the split -------------------------------------------------------------------------------

def species_names(n_mice=12, n_rats=12, images=3):
    """File paths relative to the data folder: half the animals of each species at each age."""
    names = []
    for i in range(n_mice):
        age = "p12" if i % 2 else "p45"
        for image in range(images):
            names += [f"mice/2023032{image}_mouse_saline_{age}_female_fs{i}_60x_cc{image}_{q}.npy" for q in QUADRANTS]
    for i in range(n_rats):
        age = "p13" if i % 2 else "p70"
        for image in range(images):
            names += [f"rat/2023041{image}_rat_nontreated_{age}_male_m{i}_60x_cc{image}_{q}.npy" for q in QUADRANTS]
    return names


def fake_dataset(tmp_path, **kwargs):
    rows = [(str(tmp_path / n), 0 if n.startswith("mice") else 1) for n in species_names(**kwargs)]
    return SimpleNamespace(samples=rows, data_dir=tmp_path)


def animals_of(dataset, indices):
    return {animal_id(dataset.samples[i][0], dataset.data_dir) for i in indices}


def test_every_animal_validated_exactly_once(tmp_path):
    dataset = fake_dataset(tmp_path)
    group_of = lambda path: animal_id(path, tmp_path)  # noqa: E731
    seen = []
    for fold in range(4):
        train, val = split_indices(dataset, split="animal", n_folds=4, fold=fold, group_of=group_of)
        assert not animals_of(dataset, train) & animals_of(dataset, val)       # no animal on both sides
        assert sorted(train + list(val)) == list(range(len(dataset.samples)))  # every file used once
        val_animals = animals_of(dataset, val)
        assert sum(a.startswith("mouse") for a in val_animals) == 3            # 12 mice / 4 folds
        assert sum(a.startswith("rat") for a in val_animals) == 3
        seen += sorted(val_animals)
    assert sorted(seen) == sorted(animals_of(dataset, range(len(dataset.samples))))
    assert len(seen) == 24


def test_animal_split_is_repeatable(tmp_path):
    dataset = fake_dataset(tmp_path)
    group_of = lambda path: animal_id(path, tmp_path)  # noqa: E731
    first = split_indices(dataset, split="animal", n_folds=4, fold=1, group_of=group_of)
    second = split_indices_by_sample(dataset, n_folds=4, fold=1, group_of=group_of)
    assert first[0] == second[0] and list(first[1]) == list(second[1])


def test_unknown_split_without_group_function_raises(tmp_path):
    with pytest.raises(ValueError, match="split must be"):
        split_indices(fake_dataset(tmp_path), split="animal", n_folds=4, fold=0)


def test_animal_split_with_unreadable_name_raises(tmp_path):
    dataset = fake_dataset(tmp_path, n_mice=4, n_rats=4)
    dataset.samples.append((str(tmp_path / "mice" / "20230327_mouse_saline_p12_60x_cc1_TR.npy"), 0))
    with pytest.raises(ValueError, match="no animal ID"):
        split_indices(dataset, split="animal", n_folds=4, fold=0, group_of=lambda p: animal_id(p, tmp_path))


# --- shortcut_baseline.py --split_by animal, end to end ----------------------------------------

def test_shortcut_baseline_by_animal(tmp_path):
    # Small images: rats brighter than mice, so brightness separates them
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    for name in species_names(n_mice=8, n_rats=8, images=1):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        level = 0.6 if name.startswith("rat") else 0.3
        np.save(path, np.clip(rng.normal(level, 0.1, (32, 32)), 0, 1).astype(np.float32))
    out_txt = tmp_path / "out.txt"
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "shortcut_baseline.py"), "--data_dir", str(data), "--classes", "rodent",
         "--split_by", "animal", "--n_folds", "4", "--out_txt", str(out_txt)],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    text = out_txt.read_text()
    assert "4-fold cross-validation by animal" in text
    for fold in range(4):
        assert f"fold {fold}: train 48 images, validation 16 images" in text   # 2 mice + 2 rats x 4 pieces
    assert "validation images" not in text.split("split:")[0]                  # pooled, not one split
    assert "mouse_p12_fs1" in text and "rat_p70_m0" in text                    # per-animal lines
