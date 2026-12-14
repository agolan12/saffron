"""
Shortcut test: how well can the classes be told apart from brightness alone?

Every image is reduced to a few numbers that describe how bright its pixels are and
nothing about where they are. Cell shape cannot survive that: scrambling the pixels of
an image leaves all of these numbers unchanged. A simple classifier is then trained on
those numbers, using the same classes and the same train/validation split as
supconloss_test_old.py, so its validation accuracy can be set directly beside the CNN's.

Three versions, from least to most information:
    mean            1 number:  the average pixel value
    mean + spread   2 numbers: average and standard deviation
    histogram       40 numbers: the share of pixels in each of 32 brightness bands,
                    plus 8 percentiles. This is everything brightness can tell you.

Usage (on Hyak, from the saffron folder; no GPU needed, a few minutes):
    python scripts/shortcut_baseline.py
Writes shortcut_baseline.txt (the same text that is printed).

Cross-validation by animal, the same folds as supconloss_test_old.py --split_by animal
(every animal validated once, predictions of all folds pooled):
    python scripts/shortcut_baseline.py --classes rodent --split_by animal --n_folds 4
Writes shortcut_baseline_rodent_animal4fold.txt.

How to read it (use the "balanced" column: the average of the three per-class recalls):
    near 0.33                    brightness carries no class information (pure guessing)
    well above 0.33              that much of the task needs no cell shape at all
    close to the CNN's result    the CNN may be doing little more than this
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

# Add src to path so we can import saffron (script lives in scripts/, package in src/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from image_prep import li_mask, LI_BACKGROUND_SIGMA, LI_MIN_SIZE, LI_MAX_HOLE
from build_metadata import animal_id
from pool_folds import summarize
from saffron.data.datasets import MicrogliaDataset, split_indices

DEFAULT_DATA_DIR = "/gscratch/cheme/agolan/data/preprocessed_data"
# Same class sets as --classes in supconloss_test_old.py
CLASS_SETS = {
    "all": (["mice", "rat", "gyrified"], {"human": "gyrified", "ferret": "gyrified", "pig": "gyrified"}),
    "rodent": (["mice", "rat"], {}),
}
BINS = 32
PERCENTILES = [1, 5, 25, 50, 75, 95, 99, 99.9]


def equalize(image, power=4.0):
    """
    Same operation as EqualizeHistogram in supconloss_test_old.py: each pixel becomes
    (its position in the dark-to-bright order, 0..1) ** power. Ties are split by the 5x5
    neighbourhood average, then by a fixed pseudo-random pattern.
    """
    flat = image.ravel()
    neighbourhood = uniform_filter(image, size=5, mode="nearest").ravel()
    pattern = np.random.default_rng(0).random(flat.size)
    order = np.lexsort((pattern, neighbourhood, flat))   # last key is the most important
    rank = np.empty(flat.size)
    rank[order] = (np.arange(flat.size) + 0.5) / flat.size
    return rank ** power


def brightness_numbers(path, equalized=False, thresholded=False, li_settings=()):
    """All the brightness-only numbers for one image: [mean, std, 32 histogram shares, 8 percentiles]."""
    image = np.load(path).astype(np.float64).squeeze()
    if equalized:
        image = equalize(image)
    elif thresholded:
        # for a mask the mean is simply the share of the image marked as cell
        image = li_mask(image, *li_settings).astype(np.float64).ravel()
    else:
        image = image.ravel()
    histogram = np.histogram(image, bins=BINS, range=(0.0, 1.0))[0] / image.size
    return np.concatenate([[image.mean(), image.std()], histogram, np.percentile(image, PERCENTILES)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="folder that holds the species folders")
    parser.add_argument("--out_txt", default=None,
                        help="results text file to write (default: shortcut_baseline.txt, or "
                             "shortcut_baseline_equalized.txt with --equalize)")
    parser.add_argument("--classes", default="all", choices=sorted(CLASS_SETS),
                        help="all = mice, rat, gyrified; rodent = mice and rat only (as in the training script)")
    parser.add_argument("--li_threshold", action="store_true",
                        help="turn each image into a Li-threshold mask first, exactly as the training script does "
                             "with --li_threshold. The only number left is the share of the image marked as cell.")
    parser.add_argument("--li_background_sigma", default=LI_BACKGROUND_SIGMA, type=float,
                        help="with --li_threshold: same meaning as in the training script")
    parser.add_argument("--li_min_size", default=LI_MIN_SIZE, type=int,
                        help="with --li_threshold: same meaning as in the training script")
    parser.add_argument("--li_max_hole", default=LI_MAX_HOLE, type=int,
                        help="with --li_threshold: same meaning as in the training script")
    parser.add_argument("--equalize", action="store_true",
                        help="equalise each image's brightness distribution first, exactly as the training "
                             "script does with --equalize. Shows how much of the brightness shortcut is left.")
    parser.add_argument("--split_by", default="image", choices=["image", "animal"],
                        help="image: one 80/20 split by image (the original); animal: cross-validation by "
                             "animal, as supconloss_test_old.py --split_by animal (all folds, results pooled)")
    parser.add_argument("--n_folds", default=4, type=int, help="--split_by animal: number of folds")
    args = parser.parse_args()
    if args.equalize and args.li_threshold:
        parser.error("--equalize and --li_threshold cannot be combined")
    if args.out_txt is None:
        suffix = ("_rodent" if args.classes == "rodent" else "") + ("_equalized" if args.equalize else "") \
                 + ("_li" if args.li_threshold else "") \
                 + (f"_animal{args.n_folds}fold" if args.split_by == "animal" else "")
        args.out_txt = f"shortcut_baseline{suffix}.txt"
    LABELS, MERGE_MAP = CLASS_SETS[args.classes]
    li_settings = (args.li_background_sigma, args.li_min_size, args.li_max_hole)

    lines = []

    def out(text=""):
        print(text)
        lines.append(text)

    # Same classes and same split as the training script
    dataset = MicrogliaDataset(args.data_dir, labels=LABELS, merge_map=MERGE_MAP)
    # One (train, validation) pair for --split_by image; one per fold for --split_by animal. Every
    # image is validated at most once, so the predictions of all folds are pooled and scored together.
    group_of = (lambda path: animal_id(path, dataset.data_dir)) if args.split_by == "animal" else None
    n_folds = args.n_folds if args.split_by == "animal" else 1
    folds = [split_indices(dataset, split=args.split_by, val_split=0.2, n_folds=args.n_folds, fold=k, seed=42,
                           group_of=group_of) for k in range(n_folds)]
    val_indices = np.concatenate([val for _, val in folds]).astype(int)

    print(f"reading {len(dataset.samples)} images ...", flush=True)
    features = np.stack([brightness_numbers(path, args.equalize, args.li_threshold, li_settings) for path, _ in dataset.samples])
    labels = np.array([label for _, label in dataset.samples])
    folders = np.array([Path(path).relative_to(dataset.data_dir).parts[0] for path, _ in dataset.samples])

    y_val = labels[val_indices]

    out("=" * 70)
    out("SHORTCUT TEST: classifying from brightness alone (no cell shape)"
        + ("   [images equalised first]" if args.equalize else "")
        + ("   [Li-threshold masks]" if args.li_threshold else "")
        + ("   [mice and rat only]" if args.classes == "rodent" else ""))
    out("=" * 70)
    if args.split_by == "animal":
        out(f"split: {n_folds}-fold cross-validation by animal; every image validated once, results pooled")
        for k, (train, val) in enumerate(folds):
            out(f"  fold {k}: train {len(train)} images, validation {len(val)} images, animals "
                + ", ".join(sorted({group_of(dataset.samples[i][0]) for i in val})))
    else:
        out(f"train images: {len(folds[0][0])}   validation images: {len(val_indices)}")
    majority = np.bincount(y_val).max() / len(y_val)
    out(f"always guessing the largest class: accuracy {majority:.3f}")
    chance = 1 / len(LABELS)

    versions = [
        ("mean", slice(0, 1)),
        ("mean + spread", slice(0, 2)),
        ("histogram", slice(2, None)),
    ]
    out(f"\n{'version':<16}{'numbers':>8}{'accuracy':>10}{'balanced':>10}   recall per class: "
        + "  ".join(LABELS))
    predictions = {}
    for name, columns in versions:
        print(f"training '{name}' ...", flush=True)
        # class_weight="balanced": each class counts equally, like the balanced sampler in the
        # training script. n_jobs=1 and a random forest (no OpenMP) on purpose: the gradient-boosting
        # classifier used here before hung on Hyak, where PyTorch is loaded in the same process.
        predicted = []
        for train, val in folds:
            model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                           n_jobs=1, random_state=0)
            model.fit(features[train][:, columns], labels[train])
            predicted.append(model.predict(features[val][:, columns]))
        predicted = np.concatenate(predicted)
        predictions[name] = predicted
        recall = [np.mean(predicted[y_val == c] == c) for c in range(len(LABELS))]
        out(f"{name:<16}{features[:, columns].shape[1]:>8}{np.mean(predicted == y_val):>10.3f}"
            f"{balanced_accuracy_score(y_val, predicted):>10.3f}   "
            + "  ".join(f"{r:>{max(len(label), 5)}.3f}" for r, label in zip(recall, LABELS)))
    out(f"\n'balanced' is the average of the per-class recalls; pure guessing gives {chance:.3f}.")

    predicted = predictions["histogram"]
    out("\nConfusion matrix, histogram version (rows = true class, columns = predicted class)")
    matrix = confusion_matrix(y_val, predicted, labels=range(len(LABELS)))
    out(f"{'':<10}" + "".join(f"{label:>10}" for label in LABELS))
    for label, row in zip(LABELS, matrix):
        out(f"{label:<10}" + "".join(f"{n:>10}" for n in row))

    if args.split_by == "animal":
        out("\nHistogram version, per fold and per animal ('sample' = animal):")
        fold_of = np.concatenate([[k] * len(val) for k, (_, val) in enumerate(folds)])
        rows = [{"file": dataset.samples[i][0], "sample": group_of(dataset.samples[i][0]), "folder": folders[i],
                 "true": LABELS[labels[i]], "predicted": LABELS[p], "fold": str(k)}
                for i, p, k in zip(val_indices, predictions["histogram"], fold_of)]
        summary = summarize(rows, LABELS)
        start = next(n for n, line in enumerate(summary) if "per fold:" in line or "per sample" in line)
        for line in summary[start:]:          # the overall numbers and matrix are already above
            out(line.strip("\n") if line.startswith("\n") else line)

    out("\nBy species folder, histogram version (share of validation images given the right class)")
    val_folders = folders[val_indices]
    for folder in sorted(set(val_folders)):
        mask = val_folders == folder
        out(f"  {folder:<8}{mask.sum():>6} images   correct {np.mean(predicted[mask] == y_val[mask]):.3f}")

    out("\nAverage brightness per species folder (all images)")
    for folder in sorted(set(folders)):
        means = features[folders == folder, 0]
        out(f"  {folder:<8} mean {means.mean():.3f}   middle half of images {np.percentile(means, 25):.3f}"
            f" to {np.percentile(means, 75):.3f}")

    Path(args.out_txt).write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.out_txt}")


if __name__ == "__main__":
    main()
