"""
Go through every image in a folder and label each one good, bad or unsure, by eye.

Shows one image at a time (every channel side by side, contrast-stretched), you press a key,
and it moves on. Every label is written to a CSV straight away, so you can quit at any point
and pick up where you left off by running the same command again.

Keys:
    g  good        b  bad        u  unsure        (labels the image and moves to the next one)
    right / space  next image    left  previous image    n  next image without a label
    c  contrast: stretched (1st-99.5th percentile, default) <-> as stored (0 to the type's max)
    q  quit (labels are already saved)
Zoom and pan with the buttons in the window's toolbar.

Usage (on a computer with a screen, e.g. your Mac, not a Hyak batch job):
    python scripts/review_images.py /path/to/fluorescent_micro_images
    python scripts/review_images.py ~/Projects/Nance_Lab/Data/Training --blind
    python scripts/review_images.py DATA_DIR --channel 1 -o my_labels.csv

--blind shuffles the order and hides folder and file names, so knowing the condition
cannot sway the label. The CSV still records the folder of each image.

Species mode (--species), for preprocessed_data, whose images are stored as four quadrant
files (<name>_TL/_TR/_BL/_BR.npy): the four quadrants are put back together and labelled as one
original image, so ~1,400 originals are reviewed instead of ~5,500 quadrants. The CSV's file
column then holds the original's name without the quadrant ending and extension
(mice/<subfolder>/<name>), and the labels apply to all four of its quadrant files.
    python scripts/review_images.py /path/to/preprocessed_data --species --folders mice rat \
        --per_animal 5 --blind -o species_review_sample.csv
--per_animal N reviews a random N originals of each animal (animal read from the file name,
as build_metadata.py does; seed 0, so the same sample every session). On quitting, species
mode prints the bad / unsure counts per folder and per animal.

Reads .tif, .tiff and .npy files in DATA_DIR and every folder below it; folders named
li_thresh are skipped (change with --exclude). Image layouts handled: (H, W), (C, H, W),
(H, W, C) and stacks with more leading axes (shown as a maximum projection).

Output CSV (default image_review_<DATA_DIR name>.csv in the current folder), one row per image:
    file, folder, label, labelled_at
file is relative to DATA_DIR, so the same CSV works for a copy of the data on another computer.
"""

import argparse
import csv
import datetime
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".tif", ".tiff", ".npy"}
LABEL_KEYS = {"g": "good", "b": "bad", "u": "unsure"}
LABEL_COLORS = {"good": "#1baf7a", "bad": "#e34948", "unsure": "#eda100", None: "#52514e"}
LOW_PERCENTILE, HIGH_PERCENTILE = 1, 99.5     # same stretch as li_panels.py
MAX_DISPLAY_SIDE = 2048                       # larger images (tile scans) are shown downsampled
QUADRANTS = ("TL", "TR", "BL", "BR")          # species quadrant endings, in reading order
NO_ANIMAL = "(no animal ID)"


def find_images(data_dir, exclude):
    """Image paths relative to data_dir, sorted, skipping excluded folders and hidden/._ files."""
    found = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or path.name.startswith(".") or not path.is_file():
            continue
        relative = path.relative_to(data_dir)
        if any(part in exclude for part in relative.parts[:-1]):
            continue
        found.append(relative)
    return found


def load_channels(path):
    """The image as a (C, H, W) array, whatever layout it was stored in."""
    if path.suffix.lower() == ".npy":
        image = np.load(path)
    else:
        import tifffile
        image = tifffile.imread(path)
    image = np.squeeze(image)
    while image.ndim > 3:                       # e.g. (Z, C, H, W): maximum projection over Z
        image = image.max(axis=0)
    if image.ndim == 2:
        return image[None]
    if image.shape[0] <= 4:                     # (C, H, W)
        return image
    if image.shape[-1] <= 4:                    # (H, W, C)
        return np.moveaxis(image, -1, 0)
    return image.max(axis=0)[None]              # (Z, H, W): one maximum projection


def for_display(channel, stretched):
    """2-D float array in 0-1 for imshow, downsampled if very large."""
    step = int(np.ceil(max(channel.shape) / MAX_DISPLAY_SIDE))
    type_max = np.iinfo(channel.dtype).max if np.issubdtype(channel.dtype, np.integer) else None
    channel = channel[::step, ::step].astype(np.float64)    # after reading the type's max
    if stretched:
        low, high = np.percentile(channel, [LOW_PERCENTILE, HIGH_PERCENTILE])
    else:
        low, high = 0.0, (type_max if type_max is not None else max(channel.max(), 1e-12))
    if high <= low:
        return np.zeros_like(channel)           # flat image: nothing to stretch
    return np.clip((channel - low) / (high - low), 0, 1)


def channel_summary(channel):
    """'min 0  max 4095  mean 312  at type max 0.00%' for the info line."""
    text = f"min {channel.min():g}  max {channel.max():g}  mean {channel.mean():.4g}"
    if np.issubdtype(channel.dtype, np.integer):
        saturated = np.mean(channel == np.iinfo(channel.dtype).max)
        text += f"  at type max {saturated:.2%}"
    return text


def group_quadrants(files):
    """
    Species mode: {original: {quadrant: file}} for files named <name>_TL/_TR/_BL/_BR.<ext>.
    original = the relative path without quadrant ending or extension, as a Path. A file
    without a quadrant ending is an original of its own, stored under the quadrant "".
    """
    groups = {}
    for file in files:
        stem, _, ending = file.stem.rpartition("_")
        quadrant = ending if stem and ending in QUADRANTS else ""
        original = file.with_name(stem if quadrant else file.stem)   # file.stem has no extension already
        groups.setdefault(original, {})[quadrant] = file
    return groups


def load_stitched(data_dir, quadrants):
    """
    The original image as (C, H, W): TL TR on top, BL BR below. A missing quadrant is shown
    black; quadrants of different sizes are padded with black to the largest.
    """
    if "" in quadrants:
        return load_channels(data_dir / quadrants[""])
    parts = {q: load_channels(data_dir / f) for q, f in quadrants.items()}
    c = max(p.shape[0] for p in parts.values())
    h = max(p.shape[1] for p in parts.values())
    w = max(p.shape[2] for p in parts.values())
    out = np.zeros((c, 2 * h, 2 * w), dtype=np.result_type(*parts.values()))
    for i, q in enumerate(QUADRANTS):
        if q in parts:
            part = parts[q]
            row, col = divmod(i, 2)
            out[:part.shape[0], row * h:row * h + part.shape[1], col * w:col * w + part.shape[2]] = part
    return out


def animal_of(data_dir, original):
    """The animal of one species original (build_metadata.animal_id), or NO_ANIMAL."""
    from build_metadata import animal_id
    try:
        return animal_id(data_dir / original.with_name(original.name + ".npy"), data_dir)   # not with_suffix: names can hold dots
    except ValueError:
        return NO_ANIMAL


def sample_per_animal(data_dir, originals, n, seed=0):
    """A random n originals of every animal (all of them if it has fewer), sorted by name."""
    by_animal = {}
    for original in originals:
        by_animal.setdefault(animal_of(data_dir, original), []).append(original)
    rng = random.Random(seed)
    chosen = []
    for animal in sorted(by_animal):
        group = sorted(by_animal[animal])
        chosen += rng.sample(group, min(n, len(group)))
    return sorted(chosen), {animal: len(group) for animal, group in by_animal.items()}


def species_summary(data_dir, labels):
    """Lines: bad and unsure counts per top folder and per animal, among labelled originals."""
    per_folder, per_animal = {}, {}
    for file, (label, _) in labels.items():
        original = Path(file)
        for table, key in ((per_folder, original.parts[0]), (per_animal, animal_of(data_dir, original))):
            table.setdefault(key, Counter())[label] += 1
    lines = []
    for title, table in (("per folder", per_folder), ("per animal", per_animal)):
        lines.append(f"\n{title}:            labelled   bad  unsure")
        for key in sorted(table):
            counts = table[key]
            lines.append(f"  {key:<20}{sum(counts.values()):>8}{counts['bad']:>6}{counts['unsure']:>8}")
    return lines


def load_labels(csv_path):
    """{relative file: (label, labelled_at)} from an earlier session, or {}."""
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="") as f:
        return {row["file"]: (row["label"], row["labelled_at"]) for row in csv.DictReader(f)}


def save_labels(csv_path, labels):
    """Rewrite the whole CSV via a temporary file, so a crash never leaves it half written."""
    temporary = csv_path.with_name(csv_path.name + ".tmp")
    with open(temporary, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "folder", "label", "labelled_at"])
        for file in sorted(labels):
            label, when = labels[file]
            writer.writerow([file, Path(file).parts[0] if len(Path(file).parts) > 1 else "", label, when])
    os.replace(temporary, csv_path)


class Reviewer:
    def __init__(self, data_dir, files, csv_path, channel=None, blind=False, load=None):
        """files: relative Paths, one per item to label. load(file) -> (C, H, W) array; default
        reads data_dir / file (species mode passes one that stitches the quadrants)."""
        import matplotlib.pyplot as plt
        self.load = load or (lambda file: load_channels(data_dir / file))
        self.plt = plt
        self.data_dir = data_dir
        self.files = files
        self.csv_path = csv_path
        self.channel = channel
        self.blind = blind
        self.stretched = True
        self.labels = load_labels(csv_path)
        self.index = self.next_unlabelled(start=0)
        self.image = None
        self.loaded_index = None

        # Matplotlib's own key shortcuts ('g' grid, 'b'... 'left' back, 'q' quit, ...) would
        # fire alongside ours, so switch them all off. The toolbar buttons still work.
        for key in plt.rcParams:
            if key.startswith("keymap."):
                plt.rcParams[key] = []
        self.figure = plt.figure(figsize=(12, 7))
        try:
            self.figure.canvas.manager.set_window_title(f"Image review: {data_dir.name}")
        except AttributeError:
            pass
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)

    def key(self, i):
        return self.files[i].as_posix()

    def next_unlabelled(self, start):
        """Index of the first image at or after start (wrapping around) without a label."""
        for offset in range(len(self.files)):
            i = (start + offset) % len(self.files)
            if self.key(i) not in self.labels:
                return i
        return min(start, len(self.files) - 1)    # everything is labelled: stay put

    def counts_text(self):
        counts = Counter(label for label, _ in self.labels.values())
        done = sum(self.key(i) in self.labels for i in range(len(self.files)))
        return (f"labelled {done} / {len(self.files)}   (good {counts['good']}, bad {counts['bad']}, "
                f"unsure {counts['unsure']})")

    def show(self):
        if self.loaded_index != self.index:
            self.image = self.load(self.files[self.index])
            self.loaded_index = self.index
        channels = range(len(self.image)) if self.channel is None else [self.channel]
        label = self.labels.get(self.key(self.index), (None, ""))[0]

        self.figure.clf()
        axes = self.figure.subplots(1, len(channels), squeeze=False)[0]
        for ax, c in zip(axes, channels):
            ax.imshow(for_display(self.image[c], self.stretched), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_title(f"channel {c}" if len(self.image) > 1 else "", fontsize=10)
            ax.set_xlabel(channel_summary(self.image[c]), fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

        name = f"image {self.index + 1} / {len(self.files)}" if self.blind else \
            f"{self.index + 1} / {len(self.files)}   {self.files[self.index].as_posix()}"
        shape = "x".join(str(n) for n in self.image.shape)
        self.figure.suptitle(f"{name}\n{shape} {self.image.dtype}   contrast: "
                             f"{'stretched' if self.stretched else 'as stored'}", fontsize=11)
        self.figure.text(0.99, 0.95, (label or "no label").upper(), ha="right", va="top", fontsize=16,
                         fontweight="bold", color=LABEL_COLORS[label])
        self.figure.text(0.01, 0.01, "g good   b bad   u unsure   |   ← → / space move   "
                         "n next unlabelled   c contrast   q quit", fontsize=9, color="#52514e")
        self.figure.text(0.99, 0.01, self.counts_text(), ha="right", fontsize=9, color="#52514e")
        self.figure.canvas.draw_idle()

    def on_key(self, event):
        key = event.key
        if key in LABEL_KEYS:
            when = datetime.datetime.now().isoformat(timespec="seconds")
            self.labels[self.key(self.index)] = (LABEL_KEYS[key], when)
            save_labels(self.csv_path, self.labels)
            self.index = min(self.index + 1, len(self.files) - 1)
        elif key in ("right", " "):
            self.index = min(self.index + 1, len(self.files) - 1)
        elif key == "left":
            self.index = max(self.index - 1, 0)
        elif key == "n":
            self.index = self.next_unlabelled(self.index + 1)
        elif key == "c":
            self.stretched = not self.stretched
        elif key == "q":
            self.plt.close(self.figure)
            return
        else:
            return
        self.show()

    def run(self):
        self.show()
        self.plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="folder holding the images (searched with all its subfolders)")
    parser.add_argument("-o", "--output", help="labels CSV (default: image_review_<data_dir name>.csv here)")
    parser.add_argument("--channel", type=int, help="show only this channel (default: every channel)")
    parser.add_argument("--blind", action="store_true",
                        help="shuffle the order and hide folder/file names while labelling")
    parser.add_argument("--exclude", nargs="*", default=["li_thresh"],
                        help="folder names to skip (default: li_thresh)")
    parser.add_argument("--species", action="store_true",
                        help="species data: put each image's _TL/_TR/_BL/_BR quadrant files back together "
                             "and label the original once")
    parser.add_argument("--folders", nargs="*",
                        help="only these top-level folders, e.g. --folders mice rat (default: all)")
    parser.add_argument("--per_animal", type=int,
                        help="with --species: review a random N originals of each animal (seed 0)")
    args = parser.parse_args()
    if args.per_animal is not None and not args.species:
        parser.error("--per_animal needs --species")
    if args.per_animal is not None and args.per_animal < 1:
        parser.error("--per_animal must be at least 1")

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"not a folder: {data_dir}")
    files = find_images(data_dir, set(args.exclude))
    if args.folders:
        files = [f for f in files if len(f.parts) > 1 and f.parts[0] in args.folders]
    if not files:
        raise SystemExit(f"no .tif/.tiff/.npy images found in {data_dir}"
                         + (f" under {', '.join(args.folders)}" if args.folders else ""))
    load = None
    if args.species:
        groups = group_quadrants(files)
        incomplete = sum(1 for parts in groups.values() if "" not in parts and len(parts) < 4)
        print(f"{len(files)} files = {len(groups)} original images"
              + (f" ({incomplete} with missing quadrants, shown black)" if incomplete else ""))
        files = sorted(groups)
        if args.per_animal:
            files, sizes = sample_per_animal(data_dir, files, args.per_animal)
            print(f"sample: {len(files)} originals, up to {args.per_animal} from each of {len(sizes)} animals")
            if NO_ANIMAL in sizes:
                print(f"WARNING: {sizes[NO_ANIMAL]} originals have no animal ID in their name; "
                      f"they are sampled as one group")
        load = lambda original: load_stitched(data_dir, groups[original])  # noqa: E731
    if args.blind:
        random.Random(0).shuffle(files)         # fixed seed: the same order every session
    csv_path = Path(args.output or f"image_review_{data_dir.name}.csv")

    reviewer = Reviewer(data_dir, files, csv_path, channel=args.channel, blind=args.blind, load=load)
    print(f"{len(files)} images in {data_dir}\nlabels go to {csv_path.resolve()}\n{reviewer.counts_text()}")
    reviewer.run()

    print(reviewer.counts_text())
    bad = sorted(file for file, (label, _) in reviewer.labels.items() if label == "bad")
    if args.species:
        print("\n".join(species_summary(data_dir, reviewer.labels)))
    if bad:
        print(f"\nlabelled bad ({len(bad)}):\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
