import os
import argparse
import logging
import torch
import sys
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tqdm
import umap

# Add src to path so we can import saffron (script lives in scripts/, package in src/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from image_prep import li_mask, LI_BACKGROUND_SIGMA, LI_MIN_SIZE, LI_MAX_HOLE
from shortcut_baseline_fluorescent import FLUORESCENT_CLASS_SETS
from saffron.io import data_io
from saffron.data.datasets import (MicrogliaDataset, generate_dataloaders, load_image, image_shape, IMAGE_SUFFIXES,
                                   sample_id)
from pool_folds import summarize, write_predictions, balanced_accuracy
from build_metadata import animal_id
from saffron.data import data_processing
from saffron.models.torch_models import MicrogliaCNN
from saffron.models.loss_functions import SupConLoss
from torchvision.transforms import v2
import torch.nn as nn
import torch.nn.functional as F

# fc1[0] is Linear(flattened_size, 500) and holds almost all of the weights. Above this
# many inputs it (plus its gradient and Adam state) no longer fits on an 11 GB GPU.
MAX_FLATTENED_SIZE = 600_000

DEFAULT_DATA_DIR = "/gscratch/cheme/agolan/data/preprocessed_data"

# What --classes can be: name -> (class names in label order, folders merged into a class)
CLASS_SETS = {
    "all": (["mice", "rat", "gyrified"], {"human": "gyrified", "ferret": "gyrified", "pig": "gyrified"}),
    "rodent": (["mice", "rat"], {}),
    # Injury conditions: folders HC, OGD and ROT holding already-processed TIFFs (use with --data_dir)
    "condition": (["HC", "OGD", "ROT"], {}),
    # fluorescent_micro_images conditions, as written by export_fluorescent.py (use with --data_dir):
    # fluorescent (all six folders), fluorescent_ogd_vs_control, fluorescent_ogd_3_vs_control.
    # Defined in shortcut_baseline_fluorescent.py so the brightness-only test uses the same classes.
    **FLUORESCENT_CLASS_SETS,
}
SPECIES = ["mice", "rat", "human", "ferret", "pig"]


class ConfigurableMicrogliaCNN(MicrogliaCNN):
    """
    MicrogliaCNN with its convolution and pooling settings exposed, for architecture sweeps.

    The defaults rebuild MicrogliaCNN exactly: 12x12 convolutions with stride 2, average
    pooling after the first convolution and max pooling after the second ("mixed").

    kernel_size, stride: used by both convolutions (padding stays 2, as in MicrogliaCNN)
    pool: "mixed" (avg then max), "avg" (both average) or "max" (both max)
    pool_size: pooling window, used by both pooling layers (pooling stride stays 2)
    """

    def __init__(self, kernel_size=12, stride=2, pool="mixed", pool_size=12, input_size=512, num_classes=6):
        nn.Module.__init__(self)  # the layers are built here instead of in MicrogliaCNN.__init__

        pool_padding = min(2, pool_size // 2)  # PyTorch requires pooling padding <= half the window

        def pool_layer(kind):
            layer = nn.AvgPool2d if kind == "avg" else nn.MaxPool2d
            return layer(kernel_size=pool_size, stride=2, padding=pool_padding)

        first_pool, second_pool = ("avg", "max") if pool == "mixed" else (pool, pool)

        self.cnn1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=kernel_size, stride=stride, padding=2),
            nn.ReLU(),
            pool_layer(first_pool),
        )
        self.cnn2 = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=128, kernel_size=kernel_size, stride=stride, padding=2),
            nn.ReLU(),
            pool_layer(second_pool),
        )

        try:
            self.flattened_size = self._get_flattened_size(input_size)
        except RuntimeError as error:
            raise SystemExit(
                f"kernel_size={kernel_size}, stride={stride}, pool_size={pool_size} shrink a "
                f"{input_size}x{input_size} image to nothing ({error}). Use a smaller kernel, stride or pool size."
            )
        if self.flattened_size > MAX_FLATTENED_SIZE:
            raise SystemExit(
                f"kernel_size={kernel_size}, stride={stride}, pool_size={pool_size} leave {self.flattened_size:,} "
                f"features after the convolutions (limit {MAX_FLATTENED_SIZE:,}); the next layer would not fit "
                f"in GPU memory. Use a larger stride or pool size."
            )

        self.fc1 = nn.Sequential(
            nn.Linear(self.flattened_size, 500),
            nn.ReLU(),
            nn.Linear(500, num_classes),
        )


class EqualizeHistogram(nn.Module):
    """
    Gives every image exactly the same brightness distribution, so brightness cannot
    identify the class.

    Step 1 (ranking): the pixels of one image are put in order from darkest to brightest,
    and each pixel is replaced by its position in that order, scaled to 0..1.
    Step 2 (target shape): the position is raised to `power`.
        power=1  classic histogram equalisation: all brightness levels equally common.
                 On these images that turns the dark background into bright blotches.
        power=4  (default) most pixels stay dark and only the top positions are bright,
                 like the original microscope images. The mean becomes 1 / (power + 1)
                 = 0.2, about the average brightness of the dataset.

    Ties: the files are 8-bit, so thousands of pixels share each value. If tied pixels
    were given the same output, the sizes of those groups (which are the original
    histogram) would still be readable from the result. So ties are split: first by the
    average of the 5x5 neighbourhood (a pixel next to something bright ranks above one in
    empty background), then by a fixed pseudo-random pattern. Every pixel gets its own
    position, and every image ends up with the identical set of output values.

    What it removes: how bright the image is and how its brightness is spread.
    What it keeps: which pixels are brighter than which, so cell shape, texture and
    background pattern are still there.

    Nothing is fitted, and the same image always gives the same result.
    """
    def __init__(self, power=4.0):
        super().__init__()
        self.power = power
        self._patterns = {}

    def _pattern(self, n):
        # one fixed shuffle of the pixel positions per image size, the same in every run
        if n not in self._patterns:
            self._patterns[n] = torch.randperm(n, generator=torch.Generator().manual_seed(0))
        return self._patterns[n]

    def forward(self, image):
        height, width = image.shape[-2:]
        flat = image.reshape(-1).to(torch.float32)
        n = flat.numel()
        neighbourhood = F.avg_pool2d(flat.reshape(1, 1, height, width), kernel_size=5, stride=1,
                                     padding=2, count_include_pad=False).reshape(-1)
        # Sort by the least important key first; later stable sorts keep earlier order within ties.
        order = self._pattern(n)
        order = order[torch.argsort(neighbourhood[order], stable=True)]
        order = order[torch.argsort(flat[order], stable=True)]
        rank = torch.empty(n)
        rank[order] = (torch.arange(n, dtype=torch.float32) + 0.5) / n
        return (rank ** self.power).reshape(image.shape).to(image.dtype)


class LiThreshold(nn.Module):
    """
    Turns one image into a black-and-white cell mask: 1 = cell, 0 = background.
    The steps (background removal, Li's threshold, clean-up) are in image_prep.li_mask.

    What it removes: all brightness levels, the background, and texture inside cells.
    What it keeps: the outlines of whatever passed the cutoff, and how much of the image
    that is.
    """
    def __init__(self, background_sigma=LI_BACKGROUND_SIGMA, min_size=LI_MIN_SIZE, max_hole=LI_MAX_HOLE):
        super().__init__()
        self.background_sigma = background_sigma
        self.min_size = min_size
        self.max_hole = max_hole

    def forward(self, image):
        height, width = image.shape[-2:]
        mask = li_mask(image.detach().cpu().numpy().reshape(height, width),
                       self.background_sigma, self.min_size, self.max_hole)
        return torch.from_numpy(mask).reshape(image.shape).to(image.dtype)


class Binarize(nn.Module):
    """
    For images that are already label masks (each cell stored as its own object number,
    background 0): every pixel above 0 becomes 1 = cell, the rest 0 = background.

    Without this the object numbers would be read as brightness, so a cell's gray level
    would depend only on the order in which the segmentation numbered it.
    """
    def forward(self, image):
        return (image > 0).to(image.dtype)


class MicrogliaEmbeddingWrapper(nn.Module):
    """Wraps MicrogliaCNN to return L2-normalized 500-d embeddings for SupConLoss (penultimate layer)."""
    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn

    def forward(self, x):
        out = self.cnn.cnn1(x)
        out = self.cnn.cnn2(out)
        out = out.view(out.size(0), -1)
        out = self.cnn.fc1[0](out)
        out = self.cnn.fc1[1](out)
        return F.normalize(out, p=2, dim=1)


def device_check(req_dev):
	"""
	Decides the device being used for training.
	Returns:
		req_dev: [None, "cpu", "cuda", "mps"]
	"""
	device = None

	if req_dev:
		# Attempt manual device selection
		if req_dev == "mps" and torch.backends.mps.is_available():
			device = torch.device("mps")  # Apple Silicon GPU
		elif req_dev == "cuda" and torch.cuda.is_available():
			device = torch.device("cuda")  # NVIDIA GPU
		else:
			device = torch.device("cpu")  # Defaults to CPU
	else:
		# Automatic device detection
		if torch.backends.mps.is_available():
			# Check and use Apple Silicon GPU
			# https://pytorch.org/docs/stable/notes/mps.html
			device = torch.device("mps")
		elif torch.cuda.is_available():
			# The provided code for CUDA
			device = torch.device("cuda")
		else:
			# Default to CPU if no accelerator available
			device = torch.device("cpu")

	return device


def make_dataloaders(batch_size=32, equalize=False, li_threshold=False, classes="all",
                     data_dir=DEFAULT_DATA_DIR, li_settings=None, binarize=False, image_size=512,
                     split="image", n_folds=4, fold=0):
    group_of = group_function(split, data_dir)

    # Optional first step for both training and validation, applied to the image as stored
    # (before resizing and augmentation), so the brightness shortcut is removed at the source.
    first_steps = []
    if equalize:
        first_steps.append(EqualizeHistogram())
    if li_threshold:
        first_steps.append(LiThreshold(**(li_settings or {})))
    if binarize:
        first_steps.append(Binarize())
    labels, merge_map = CLASS_SETS[classes]

    # Training: random augmentation
    train_transforms = v2.Compose(first_steps + [
        v2.Resize(size=(image_size, image_size)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomRotation(degrees=15),
        v2.Grayscale(num_output_channels=1),  # ensure single channel
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5], std=[0.5]),  # 1-channel grayscale
        ])

    # Validation: same preprocessing, nothing random, so metrics and UMAPs are repeatable
    val_transforms = v2.Compose(first_steps + [
        v2.Resize(size=(image_size, image_size)),
        v2.Grayscale(num_output_channels=1),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5], std=[0.5]),
        ])
    
    images_path = Path(data_dir)
    # images = data_io.load_images_from_directory(images_path)
    
    # DEBUG: Check directory structure
    print(f"\n{'='*60}")
    print(f"DEBUG: Checking directory structure")
    print(f"{'='*60}")
    print(f"Base path: {images_path}")
    print(f"Path exists: {images_path.exists()}")
    print(f"Is directory: {images_path.is_dir()}")
    
    # Check the folders this run reads
    sizes_by_folder = {}
    for label in list(labels) + list(merge_map):
        subdir = images_path / label
        print(f"\n{label} directory:")
        print(f"  Path: {subdir}")
        print(f"  Exists: {subdir.exists()}")
        if subdir.exists():
            image_files = [f for f in subdir.rglob("*")
                           if f.suffix.lower() in IMAGE_SUFFIXES and not f.name.startswith("._")]
            print(f"  Image files found (.npy/.tif/.tiff): {len(image_files)}")
            if image_files:
                print(f"  Example files: {[f.name for f in image_files[:3]]}")
                example = load_image(image_files[0])
                print(f"  First file as loaded: shape {example.shape}, "
                      f"range {example.min():.3f}..{example.max():.3f}, mean {example.mean():.3f}")
                sizes = Counter(image_shape(f)[-2:] for f in image_files)
                sizes_by_folder[label] = sizes
                print(f"  Image sizes: " + ", ".join(f"{h}x{w}: {n}" for (h, w), n in sorted(sizes.items())))
    # Every image is resized to image_size, so files of different sizes end up with cells at
    # different scales. If the mix differs between folders, size alone can identify the class.
    if len({frozenset(sizes) for sizes in sizes_by_folder.values()}) > 1:
        print("\n  WARNING: the folders do not hold the same image sizes. Each image is resized to "
              f"{image_size}x{image_size}, so cell size and edge blur differ by folder and can identify "
              "the class. Bring every file to one size first (scripts/match_image_size.py).")
    print(f"{'='*60}\n")

    microglia_dataset = MicrogliaDataset(images_path, labels=labels, merge_map=merge_map)

    # Dataset with every species folder that is in use as its own class — used only for the species UMAP.
    # Runs on non-species folders (--classes condition) have none, so that UMAP is skipped.
    species_labels = [name for name in SPECIES if name in labels or name in merge_map]
    species_val = None
    if species_labels:
        species_dataset = MicrogliaDataset(images_path, labels=species_labels)

    print(microglia_dataset.length)

    # Transforms are applied after the split, so only the training half is augmented
    data_train, data_val = generate_dataloaders(
        microglia_dataset, num_workers=2, batch_size=batch_size,
        train_transform=train_transforms, val_transform=val_transforms,
        split=split, n_folds=n_folds, fold=fold, group_of=group_of,
    )
    if species_labels:
        _, species_val = generate_dataloaders(
            species_dataset, num_workers=2, batch_size=batch_size,
            train_transform=train_transforms, val_transform=val_transforms,
            split=split, n_folds=n_folds, fold=fold, group_of=group_of,
        )

    return data_train, data_val, species_val


def group_function(split, data_dir):
    """
    What keeps files together in cross-validation: sample_id for --split_by sample (fluorescent
    names), the animal from the file name for --split_by animal (species data, build_metadata.py),
    None for --split_by image.
    """
    if split == "animal":
        return lambda filepath: animal_id(filepath, data_dir)
    if split == "sample":
        return sample_id
    return None


def visualize_embeddings(
    embedding_model, dataloader, species_dataloader, device, epoch, job_id="local", task_id="0"
):
    """
    Produces two UMAPs saved to fig/:
      1. Gyrified vs non-gyrified (merged labels: mice, rat, gyrified)
      2. All 5 species separately (human, ferret, pig, rat, mice)

    Filenames include the SLURM job/task ID.
    """
    embedding_model.eval()
    Path("fig").mkdir(exist_ok=True)

    def collect_embeddings(loader):
        all_embs, all_lbls = [], []
        with torch.no_grad():
            for _, (images, labels) in enumerate(loader):
                images = images.to(device)
                embs = embedding_model(images).cpu().numpy()
                all_embs.append(embs)
                if isinstance(labels, torch.Tensor):
                    lbl = labels.detach().cpu().numpy()
                else:
                    lbl = np.asarray(labels)
                all_lbls.extend(lbl)
        return np.concatenate(all_embs, axis=0), np.array(all_lbls)

    def run_umap(embeddings):
        reducer = umap.UMAP(n_components=2, random_state=42)
        return reducer.fit_transform(embeddings)

    def scatter(reduced, labels_arr, label_names, colors, title, filepath):
        plt.figure(figsize=(7, 6))
        for cls_idx, cls_name in label_names.items():
            mask = labels_arr == cls_idx
            if not mask.any():
                continue                               # class not part of this run (--classes)
            plt.scatter(
                reduced[mask, 0],
                reduced[mask, 1],
                label=cls_name,
                alpha=0.6,
                s=18,
                color=colors[cls_idx],
            )
        plt.title(f"{title} — Epoch {epoch}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(filepath, dpi=150)
        plt.close()
        print(f"[+] Saved {filepath}")

    # UMAP 1: the classes being trained on (dataloader.dataset is a TransformedSubset of a MicrogliaDataset)
    class_names = dataloader.dataset.dataset.labels
    palette = ["steelblue", "tomato", "gold", "mediumseagreen", "mediumpurple", "gray"]
    embs_merged, lbls_merged = collect_embeddings(dataloader)
    reduced_merged = run_umap(embs_merged)
    scatter(
        reduced_merged,
        lbls_merged,
        label_names=dict(enumerate(class_names)),
        colors={i: palette[i % len(palette)] for i in range(len(class_names))},
        title="UMAP — " + " vs ".join(class_names),
        filepath=f"fig/umap_gyrified_job{job_id}_task{task_id}_epoch{epoch:03d}.png",
    )

    if species_dataloader is None:
        return                                         # no species folders in this run (--classes condition)

    # UMAP 2: all 5 species
    embs_species, lbls_species = collect_embeddings(species_dataloader)
    reduced_species = run_umap(embs_species)
    scatter(
        reduced_species,
        lbls_species,
        label_names={0: "mice", 1: "rat", 2: "human", 3: "ferret", 4: "pig"},
        colors={
            0: "steelblue",
            1: "tomato",
            2: "gold",
            3: "mediumseagreen",
            4: "mediumpurple",
        },
        title="UMAP — All Species",
        filepath=f"fig/umap_species_job{job_id}_task{task_id}_epoch{epoch:03d}.png",
    )


def freeze_backbone(model, head_only=False):
    """
    Freeze the convolutions for stage 2.

    head_only=False: both FC layers stay trainable. fc1[0] produces the 500-d embedding,
    so stage 2 keeps changing the embedding that stage 1 learned.
    head_only=True: fc1[0] is frozen too and only the last layer (500 -> classes) trains.
    Stage 2 accuracy then measures the stage 1 embedding as it is (a linear probe).
    """
    for param in model.cnn1.parameters():
        param.requires_grad = False
    for param in model.cnn2.parameters():
        param.requires_grad = False
    if head_only:
        for param in model.fc1[0].parameters():
            param.requires_grad = False
        print("[+] Backbone and embedding layer frozen. Only the last layer (500 -> classes) stays trainable.")
    else:
        print("[+] Backbone frozen. Only fc stays trainable.")

def evaluate(model, embedding_model, data_val, loss_func, device):
    """
    Validation in one pass over data_val. Returns a dict with
        loss               SupCon loss of all validation embeddings together, not a mean of batch
                           losses, so it does not depend on the batch size or on a small last batch
        accuracy           share of pieces predicted correctly
        balanced_accuracy  mean recall over the classes (1 / number of classes for guessing)
        true, predicted    label indices per piece, in the order of data_val
    """
    model.eval()
    embedding_model.eval()
    embeddings, predicted, true = [], [], []
    with torch.no_grad():
        for images, labels in data_val:
            images = images.to(device)
            embeddings.append(embedding_model(images).cpu())
            predicted.append(model(images).argmax(dim=1).cpu())
            true.append(labels.cpu())
    embeddings = torch.cat(embeddings)
    predicted = torch.cat(predicted).numpy()
    true = torch.cat(true).numpy()
    return {
        "loss": loss_func(embeddings, torch.from_numpy(true)).item(),
        "accuracy": float((predicted == true).mean()),
        "balanced_accuracy": balanced_accuracy(true, predicted),
        "true": true,
        "predicted": predicted,
    }


def report_validation(result, data_val, class_names, stage, run_name, classes, data_dir, fold, split="image"):
    """Print the validation result of the last epoch of a stage and save it to predictions/<run>_stage<n>.csv."""
    subset = data_val.dataset                    # TransformedSubset: its indices are in data_val order
    dataset = subset.dataset
    rows = []
    for index, true, predicted in zip(subset.indices, result["true"], result["predicted"]):
        path = Path(dataset.samples[index][0])
        # The "sample" column holds the group kept together: the animal with --split_by animal
        try:
            sample = animal_id(path, dataset.data_dir) if split == "animal" else sample_id(path)
        except ValueError:                       # file names without a sample ID (species data)
            sample = "(none)"
        rows.append({"file": str(path.relative_to(dataset.data_dir)), "sample": sample,
                     "folder": path.relative_to(dataset.data_dir).parts[0],
                     "true": class_names[true], "predicted": class_names[predicted], "fold": str(fold),
                     "stage": stage, "classes": classes, "data_dir": str(data_dir), "run": run_name})
    print(f"\n[+] Validation at the end of stage {stage} (last epoch):")
    for line in summarize(rows, class_names):
        print(("\n" if line.startswith("\n") else "") + "    " + line.lstrip("\n"))
    out = Path("predictions") / f"{run_name}_stage{stage}.csv"
    write_predictions(out, rows)
    print(f"[+] Validation predictions saved to {out}\n")


def train(
    model,
    embedding_model,
    weights,
    epochs,
    data,
    species_val,
    device,
    loss_func,
    optimizer,
    ce_weight=0.5,
    stage=1,
    job_id="local",
    task_id="0",
    scheduler=None,
):
    """Train with SupConLoss on embeddings + CrossEntropy on logits to train classifier head.
    ce_weight controls the blend: total_loss = (1 - ce_weight) * supcon + ce_weight * ce
    """
    ce_loss_func = nn.CrossEntropyLoss()
    train_loss_epoch = []
    val_loss_epoch = []
    val_accuracy_epoch = []
    val_balanced_epoch = []
    result = None

    model.to(device)
    embedding_model.to(device)
    data_train, data_val = data

    pbar_epoch = tqdm.tqdm(iterable=range(epochs), colour="green", desc="Epoch")
    for epoch in pbar_epoch:
        train_loss_batch = []
        model.train()
        embedding_model.train()

        pbar_batch = tqdm.tqdm(total=len(data_train), colour="blue", desc="Batch", leave=False)
        for _, (images, labels) in enumerate(data_train):
            images = images.to(device)
            labels = labels.to(device)

            # CrossEntropy on logits trains the classifier head
            logits = model(images)
            ce_loss = ce_loss_func(logits, labels)

            # Stage 1: SupCon + CE. Stage 2: CE only
            if stage == 1:
                embeddings = embedding_model(images)
                supcon_loss = loss_func(embeddings, labels)
                loss = (1 - ce_weight) * supcon_loss + ce_weight * ce_loss
            else:
                loss = ce_loss
                
            train_loss_batch.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar_batch.set_postfix({"Loss": train_loss_batch[-1]})
            pbar_batch.update(1)

        pbar_batch.close()

        # Save weights once per epoch, not every batch
        if weights:
            torch.save(model.state_dict(), weights)

        # Validation once per epoch (not every batch)
        result = evaluate(model, embedding_model, data_val, loss_func, device)
        val_accuracy_epoch.append(result["accuracy"])
        val_balanced_epoch.append(result["balanced_accuracy"])
        val_loss_epoch.append(result["loss"])
        train_loss_epoch.append(np.mean(train_loss_batch))

        # Learning-rate schedule (if any) advances once per epoch
        if scheduler is not None:
            scheduler.step()
        
        # Visualize embeddings every 5 epochs (or every epoch if you prefer)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            visualize_embeddings(
                embedding_model,
                data_val,
                species_val,
                device,
                epoch=epoch + 1,
                job_id=job_id,
                task_id=task_id,
            )

        # plot_runs.py reads these three from the .err file, in this order
        pbar_epoch.set_postfix({
            "Loss": val_loss_epoch[-1],
            "Acc": val_accuracy_epoch[-1],
            "BalAcc": val_balanced_epoch[-1],
        })

        # Plot training curves
        Path("fig").mkdir(exist_ok=True)
        epoch_axis = range(1, len(val_accuracy_epoch) + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(epoch_axis, val_accuracy_epoch, marker='o', color='blue', label='Validation Accuracy')
        plt.title('Validation Accuracy per Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Validation Accuracy')
        plt.grid(True)
        plt.legend()
        plt.savefig('fig/validation.png')
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(epoch_axis, val_loss_epoch, marker='o', color='blue', label='Validation Loss')
        plt.plot(epoch_axis, train_loss_epoch, marker='o', color='red', label='Training Loss')
        plt.title('Loss per Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.legend()
        plt.savefig('fig/training.png')
        plt.close()

    return val_accuracy_epoch, val_loss_epoch, train_loss_epoch, val_balanced_epoch, result


if __name__ == "__main__":

    msg = "Microglia CNN training script"
    parser = argparse.ArgumentParser(description=msg)

    # Adding arguments
    parser.add_argument("-d", "--dev", "--device", 
					default=None, 
					choices=["cpu", "cuda", "mps"],
					type=str,
					help="Device to use for training [cpu, gpu, mps], defaults to automatic detection.")
    parser.add_argument("-e", "--epochs",
					default=10, 
					type=int, 
					help="Number of epochs to train the model.")
    parser.add_argument("--split",
					default=0.8,
					type=float,
					help="Train-test split ratio, defaults to 0.8 (80%% train, 20%% validation).")
    parser.add_argument("-b", "--batch_size",
					default=64, 
					type=int, 
					help="Batch size for training.")
    parser.add_argument("-l", "--learning_rate",
					default=0.0003, 
					type=float, 
					help="Learning rate for the optimizer.")
    parser.add_argument("--decay",
					default=0.0001, 
					type=float, 
					help="Weight decay for the optimizer.")
    parser.add_argument("-w", "--weights",
					default=None, 
					type=str, 
					help="Path to store or load the model weights file, if any.")
    parser.add_argument('-v', '--verbose', action='store_true')
    # training recipe
    parser.add_argument("--stage1_epochs",
					default=30,
					type=int,
					help="Number of epochs for stage 1 (--epochs sets stage 2).")
    parser.add_argument("--ce_weight",
					default=0.3,
					type=float,
					help="Stage 1 loss = (1 - ce_weight) * SupCon + ce_weight * cross-entropy. "
					     "0 trains stage 1 on SupCon only; accuracy is then meaningless until stage 2.")
    parser.add_argument("--classes",
					default="all",
					choices=sorted(CLASS_SETS),
					help="all = mice, rat, gyrified (human + ferret + pig); rodent = mice and rat only; "
					     "condition = HC, OGD, ROT folders (point --data_dir at the folder that holds them); "
					     "fluorescent* = export_fluorescent.py folders: all six conditions, OGD 0.5/1.5/3 merged "
					     "vs nt_control, or ogd_3 vs nt_control.")
    parser.add_argument("--li_threshold",
					action="store_true",
					help="Turn every image into a black-and-white cell mask first: background removal, "
					     "Li's threshold, clean-up (see image_prep.li_mask). Cannot be combined with --equalize.")
    parser.add_argument("--li_background_sigma",
					default=LI_BACKGROUND_SIGMA,
					type=float,
					help="With --li_threshold: width in pixels of the blur used to remove background "
					     "before thresholding. 0 = no background removal.")
    parser.add_argument("--li_min_size",
					default=LI_MIN_SIZE,
					type=int,
					help="With --li_threshold: white specks smaller than this many pixels are removed.")
    parser.add_argument("--li_max_hole",
					default=LI_MAX_HOLE,
					type=int,
					help="With --li_threshold: black holes smaller than this many pixels are filled.")
    parser.add_argument("--image_size",
					default=512,
					type=int,
					help="Every image is resized to image_size x image_size before the CNN. Set it to the size "
					     "the files already have to skip resizing (e.g. 128 for 128x128 files).")
    parser.add_argument("--binarize",
					action="store_true",
					help="For images that are already label masks (background 0, each cell its own number): "
					     "every pixel above 0 becomes 1 = cell. Cannot be combined with --equalize or --li_threshold.")
    parser.add_argument("--data_dir",
					default=DEFAULT_DATA_DIR,
					type=str,
					help="Folder that holds the class folders (species folders, or HC/OGD/ROT). "
					     "Files can be .npy or .tif/.tiff.")
    parser.add_argument("--equalize",
					action="store_true",
					help="Give every image the same brightness distribution first (see EqualizeHistogram), "
					     "so the model cannot classify from brightness alone.")
    parser.add_argument("--lr_drop_epoch",
					default=0,
					type=int,
					help="Stage 1: multiply the learning rate by 0.1 after this many epochs. 0 = never (the original).")
    parser.add_argument("--stage2_head_only",
					action="store_true",
					help="Stage 2 trains only the last layer (500 -> classes) and leaves the embedding layer "
					     "frozen. Default: both FC layers train (the original).")
    parser.add_argument("--split_by",
					default="image",
					choices=["image", "sample", "animal"],
					help="image: 20%% of each folder's images for validation (the original). sample: "
					     "cross-validation by sample (all fields of a sample on one side); use with "
					     "--n_folds and --fold. animal: the same for the species data, by the animal "
					     "named in the file (build_metadata.animal_id), e.g. mice vs rat.")
    parser.add_argument("--n_folds",
					default=4,
					type=int,
					help="--split_by sample: number of cross-validation folds (at most the fewest samples in a folder).")
    parser.add_argument("--fold",
					default=0,
					type=int,
					help="--split_by sample: which fold (0..n_folds-1) is the validation set.")
    parser.add_argument("--stage2_lr",
					default=None,
					type=float,
					help="Learning rate for stage 2. Default: learning_rate / 10 (the original).")
    # architecture (defaults are the original MicrogliaCNN)
    parser.add_argument("--kernel_size",
					default=12,
					type=int,
					help="Kernel size of both convolutions.")
    parser.add_argument("--stride",
					default=2,
					type=int,
					help="Stride of both convolutions.")
    parser.add_argument("--pool",
					default="mixed",
					choices=["mixed", "avg", "max"],
					help="Pooling after the convolutions: mixed = average then max (the original), "
					     "avg = both average, max = both max.")
    parser.add_argument("--pool_size",
					default=12,
					type=int,
					help="Window size of both pooling layers.")

    args = parser.parse_args()
    if args.equalize and args.li_threshold:
        parser.error("--equalize and --li_threshold cannot be combined: a mask has no brightness left to equalise")
    if args.binarize and (args.equalize or args.li_threshold):
        parser.error("--binarize is for images that are already masks; it cannot be combined with "
                     "--equalize or --li_threshold")

    # Print all parameters to stdout (shows up in .out file)
    print("=" * 60)
    print("RUN PARAMETERS")
    print("=" * 60)
    for arg, val in vars(args).items():
        print(f"  {arg:<20} = {val}")
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID", "local")
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    print(f"  {'slurm_job_id':<20} = {job_id}")
    print(f"  {'slurm_task_id':<20} = {task_id}")
    print("=" * 60)

    # Set up logging
    logging.basicConfig(format="[+] %(message)s")
    logger = logging.getLogger()
    logger.setLevel(logging.NOTSET if args.verbose else logging.WARNING)

    ### Figure out the device to use for training
    device = device_check(args.dev)
    logger.info(f"Using device: {device}")
	

    model = ConfigurableMicrogliaCNN(
        kernel_size=args.kernel_size,
        stride=args.stride,
        pool=args.pool,
        pool_size=args.pool_size,
        input_size=args.image_size,
        num_classes=len(CLASS_SETS[args.classes][0]),
    )
    print(f"[+] Model: {model.flattened_size:,} features after the convolutions, "
          f"{sum(p.numel() for p in model.parameters()):,} weights")

    data_train, data_val, species_val = make_dataloaders(
        batch_size=args.batch_size, equalize=args.equalize, li_threshold=args.li_threshold,
        classes=args.classes, data_dir=args.data_dir, binarize=args.binarize, image_size=args.image_size,
        li_settings={"background_sigma": args.li_background_sigma, "min_size": args.li_min_size,
                     "max_hole": args.li_max_hole},
        split=args.split_by, n_folds=args.n_folds, fold=args.fold,
    )
    class_names = CLASS_SETS[args.classes][0]
    embedding_model = MicrogliaEmbeddingWrapper(model)  # 500-d normalized embeddings for SupConLoss
    if SupConLoss is None:
        raise ImportError("Install pytorch-metric-learning for SupConLoss: pip install -e '.[torch]'")
    loss_func = SupConLoss(temperature=0.07)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.decay
    )

    scheduler = None
    if args.lr_drop_epoch > 0:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.lr_drop_epoch], gamma=0.1)
        print(f"[+] Learning rate drops to {args.learning_rate * 0.1:g} after stage 1 epoch {args.lr_drop_epoch}")

    # Weights are saved per run, so array tasks do not overwrite each other
    weights_dir = Path("weights")
    weights_dir.mkdir(exist_ok=True)
    run_name = f"job{job_id}_task{task_id}"

    # --- Stage 1: SupCon + CE, all layers trainable ---
    print(f"[+] Stage 1: Supervised contrastive learning ({args.stage1_epochs} epochs, ce_weight={args.ce_weight})")
    val_accuracy, val_loss, train_loss, val_balanced, last_result = train(
        model=model,
        embedding_model=embedding_model,
        weights=args.weights,
        epochs=args.stage1_epochs,
        device=device,
        data=[data_train, data_val],
        species_val=species_val,
        loss_func=loss_func,
        optimizer=optimizer,
        ce_weight=args.ce_weight,
        stage=1,
        job_id=job_id,
        task_id=task_id,
        scheduler=scheduler,
    )
    stage1_path = weights_dir / f"{run_name}_stage1.pt"
    torch.save(model.state_dict(), stage1_path)
    print(f"[+] Stage 1 weights saved to {stage1_path}")
    if last_result is not None:
        report_validation(last_result, data_val, class_names, 1, run_name, args.classes, args.data_dir, args.fold,
                          args.split_by)

    # --- Stage 2: Freeze backbone, fine-tune head ---
    print("[+] Stage 2: Fine-tuning classifier head")
    freeze_backbone(model, head_only=args.stage2_head_only)

    stage2_lr = args.stage2_lr if args.stage2_lr is not None else args.learning_rate / 10
    print(f"[+] Stage 2 learning rate: {stage2_lr:g}")
    optimizer_ft = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=stage2_lr,
        weight_decay=args.decay
    )

    val_accuracy_ft, val_loss_ft, train_loss_ft, val_balanced_ft, last_result = train(
        model=model,
        embedding_model=embedding_model,
        weights=args.weights,
        epochs=args.epochs,
        device=device,
        data=[data_train, data_val],
        species_val=species_val,
        loss_func=loss_func,
        optimizer=optimizer_ft,
        ce_weight=1.0,
        stage=2,
        job_id=job_id,
        task_id=task_id,
    )

    final_path = weights_dir / f"{run_name}_final.pt"
    torch.save(model.state_dict(), final_path)
    print(f"[+] Final weights saved to {final_path}")
    if last_result is not None:
        report_validation(last_result, data_val, class_names, 2, run_name, args.classes, args.data_dir, args.fold,
                          args.split_by)

    # --- Final embeddings ---
    print("[+] Generating final embeddings")
    visualize_embeddings(
        embedding_model,
        data_val,
        species_val,
        device,
        epoch=999,
        job_id=job_id,
        task_id=task_id,
    )