"""Tests for scripts/review_images.py (no screen needed: the Agg backend is used)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import review_images as ri  # noqa: E402


@pytest.fixture
def data_dir(tmp_path):
    """control/ and ogd/ with three image layouts, plus files that must be skipped."""
    (tmp_path / "control").mkdir()
    (tmp_path / "ogd").mkdir()
    (tmp_path / "li_thresh" / "ogd").mkdir(parents=True)
    tifffile.imwrite(tmp_path / "control" / "a.tif", np.arange(64 * 64, dtype=np.uint16).reshape(64, 64))
    tifffile.imwrite(tmp_path / "control" / "b.tif", np.zeros((3, 32, 32), dtype=np.uint16))
    np.save(tmp_path / "ogd" / "c.npy", np.random.default_rng(0).random((32, 32, 3)))
    np.save(tmp_path / "li_thresh" / "ogd" / "c_li_thresh.npy", np.zeros((32, 32)))   # excluded folder
    (tmp_path / "ogd" / "._c.tif").write_bytes(b"macOS resource fork")                  # hidden file
    (tmp_path / "ogd" / "notes.txt").write_text("not an image")
    return tmp_path


def test_find_images_skips_excluded_hidden_and_non_images(data_dir):
    found = [p.as_posix() for p in ri.find_images(data_dir, {"li_thresh"})]
    assert found == ["control/a.tif", "control/b.tif", "ogd/c.npy"]


@pytest.mark.parametrize("shape, expected", [
    ((32, 32), (1, 32, 32)),            # 2-D
    ((3, 32, 32), (3, 32, 32)),         # channels first
    ((32, 32, 3), (3, 32, 32)),         # channels last
    ((5, 32, 32), (1, 32, 32)),         # z-stack -> one maximum projection
    ((4, 3, 32, 32), (3, 32, 32)),      # (Z, C, H, W) -> projection over Z
    ((1, 32, 32), (1, 32, 32)),         # singleton axis squeezed, then back to one channel
])
def test_load_channels_layouts(tmp_path, shape, expected):
    path = tmp_path / "x.npy"
    np.save(path, np.ones(shape, dtype=np.float32))
    assert ri.load_channels(path).shape == expected


def test_for_display_range_flat_and_downsampling():
    image = np.arange(100 * 100, dtype=np.uint16).reshape(100, 100)
    for stretched in (True, False):
        shown = ri.for_display(image, stretched)
        assert shown.min() >= 0 and shown.max() <= 1
    assert ri.for_display(image, stretched=False).max() < 0.2        # 9999 of 65535: dim, not stretched
    assert not ri.for_display(np.full((10, 10), 7, np.uint8), True).any()   # flat image -> all zeros
    big = np.zeros((5000, 3000), dtype=np.uint8)
    assert max(ri.for_display(big, True).shape) <= ri.MAX_DISPLAY_SIDE


def test_channel_summary_reports_saturation_for_integers_only():
    image = np.array([[0, 255], [255, 255]], dtype=np.uint8)
    assert "at type max 75.00%" in ri.channel_summary(image)
    assert "at type max" not in ri.channel_summary(image.astype(np.float32))


def test_labels_round_trip(tmp_path):
    csv_path = tmp_path / "labels.csv"
    labels = {"control/a.tif": ("good", "2026-11-05T10:00:00"), "top.tif": ("bad", "2026-11-05T10:01:00")}
    ri.save_labels(csv_path, labels)
    assert ri.load_labels(csv_path) == labels
    assert "control/a.tif,control,good" in csv_path.read_text()
    assert "top.tif,,bad" in csv_path.read_text()         # image directly in data_dir: no folder
    assert not csv_path.with_name("labels.csv.tmp").exists()
    assert ri.load_labels(tmp_path / "missing.csv") == {}


def press(reviewer, key):
    reviewer.on_key(SimpleNamespace(key=key))


def test_reviewer_keys_save_and_resume(data_dir, tmp_path):
    files = ri.find_images(data_dir, {"li_thresh"})
    csv_path = tmp_path / "labels.csv"
    reviewer = ri.Reviewer(data_dir, files, csv_path)
    reviewer.show()
    assert reviewer.index == 0

    press(reviewer, "g")                          # label a.tif, move on
    assert reviewer.index == 1
    press(reviewer, "x")                          # unknown key: nothing happens
    assert reviewer.index == 1
    press(reviewer, "left")
    press(reviewer, "b")                          # relabel a.tif as bad
    assert ri.load_labels(csv_path)["control/a.tif"][0] == "bad"
    press(reviewer, "c")
    assert reviewer.stretched is False
    press(reviewer, "right")
    press(reviewer, "right")                      # stops at the last image
    assert reviewer.index == 2
    press(reviewer, "u")
    assert reviewer.index == 2

    # A new session starts at the first image without a label
    resumed = ri.Reviewer(data_dir, files, csv_path)
    assert resumed.index == 1
    assert "labelled 2 / 3" in resumed.counts_text()
    press(resumed, "g")
    assert resumed.next_unlabelled(0) == 0        # all labelled: stays at the start instead of looping
    press(resumed, "q")


def test_matplotlib_shortcuts_are_disabled(data_dir, tmp_path):
    ri.Reviewer(data_dir, ri.find_images(data_dir, set()), tmp_path / "l.csv")
    assert matplotlib.rcParams["keymap.grid"] == []
    assert matplotlib.rcParams["keymap.quit"] == []


# --- species mode: quadrants put back together, one label per original ------------------------

MOUSE = "20230327_mouse_saline_p12_female_fs{n}_60x_cc1"
RAT = "20230417_rat_nontreated_p70_male_m{n}_60x_cc1.5"          # a dot in the name


@pytest.fixture
def species_dir(tmp_path):
    """mice/ (2 animals x 3 originals) and rat/ (1 animal x 2 originals), each original as 4
    quadrant files whose pixels say which quadrant they are (TL=1, TR=2, BL=3, BR=4)."""
    for folder, pattern, animals, images in (("mice", MOUSE, 2, 3), ("rat", RAT, 1, 2)):
        for a in range(animals):
            for i in range(images):
                (tmp_path / folder / f"s{i}").mkdir(parents=True, exist_ok=True)
                for value, q in enumerate(ri.QUADRANTS, start=1):
                    np.save(tmp_path / folder / f"s{i}" / f"{pattern.format(n=a)}_{q}.npy",
                            np.full((8, 8), value, dtype=np.float32))
    return tmp_path


def test_group_quadrants(species_dir):
    groups = ri.group_quadrants(ri.find_images(species_dir, set()))
    assert len(groups) == 8                                         # 6 mouse + 2 rat originals
    rat = Path("rat/s0") / RAT.format(n=0)                          # dot kept, no extension, no _TL
    assert set(groups[rat]) == set(ri.QUADRANTS)
    assert groups[rat]["BR"] == Path("rat/s0") / f"{RAT.format(n=0)}_BR.npy"


def test_file_without_quadrant_is_its_own_original():
    groups = ri.group_quadrants([Path("pig/whole_image.npy"), Path("pig/name_XX.npy")])
    assert groups == {Path("pig/whole_image"): {"": Path("pig/whole_image.npy")},
                      Path("pig/name_XX"): {"": Path("pig/name_XX.npy")}}


def test_load_stitched_puts_quadrants_in_reading_order(species_dir):
    groups = ri.group_quadrants(ri.find_images(species_dir, set()))
    image = ri.load_stitched(species_dir, groups[Path("mice/s0") / MOUSE.format(n=0)])
    assert image.shape == (1, 16, 16)
    assert image[0, 0, 0] == 1 and image[0, 0, 15] == 2 and image[0, 15, 0] == 3 and image[0, 15, 15] == 4


def test_load_stitched_missing_and_unequal_quadrants(tmp_path):
    np.save(tmp_path / "a_TL.npy", np.ones((8, 8), dtype=np.float32))
    np.save(tmp_path / "a_BR.npy", np.full((6, 4), 4, dtype=np.float32))      # smaller; TR, BL missing
    image = ri.load_stitched(tmp_path, {"TL": Path("a_TL.npy"), "BR": Path("a_BR.npy")})
    assert image.shape == (1, 16, 16)
    assert image[0, 0, 15] == 0 and image[0, 15, 0] == 0                       # missing = black
    assert image[0, 8, 8] == 4 and image[0, 15, 15] == 0                        # padded to the largest


def test_sample_per_animal(species_dir):
    originals = sorted(ri.group_quadrants(ri.find_images(species_dir, set())))
    chosen, sizes = ri.sample_per_animal(species_dir, originals, 2)
    assert sizes == {"mouse_p12_fs0": 3, "mouse_p12_fs1": 3, "rat_p70_m0": 2}
    animals = [ri.animal_of(species_dir, o) for o in chosen]
    assert sorted(animals) == ["mouse_p12_fs0"] * 2 + ["mouse_p12_fs1"] * 2 + ["rat_p70_m0"] * 2
    assert ri.sample_per_animal(species_dir, originals, 2)[0] == chosen         # same sample every session


def test_original_without_animal_id_is_grouped_not_dropped(tmp_path):
    chosen, sizes = ri.sample_per_animal(tmp_path, [Path("mice/20230327_mouse_saline_p12_60x_cc1")], 5)
    assert sizes == {ri.NO_ANIMAL: 1} and len(chosen) == 1


def test_species_reviewer_labels_originals_and_summary(species_dir, tmp_path):
    groups = ri.group_quadrants(ri.find_images(species_dir, set()))
    originals = sorted(groups)
    csv_path = tmp_path / "species.csv"
    reviewer = ri.Reviewer(species_dir, originals, csv_path, load=lambda o: ri.load_stitched(species_dir, groups[o]))
    reviewer.show()
    assert reviewer.image.shape == (1, 16, 16)
    press(reviewer, "b")
    press(reviewer, "u")
    press(reviewer, "g")
    saved = ri.load_labels(csv_path)
    assert saved[(Path("mice/s0") / MOUSE.format(n=0)).as_posix()][0] == "bad"
    with open(csv_path) as f:
        assert "mice," in f.read()                                             # folder column
    text = "\n".join(ri.species_summary(species_dir, reviewer.labels))
    assert "mouse_p12_fs0" in text and "mice" in text
