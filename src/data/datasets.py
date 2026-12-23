"""Unified dataset loading and transforms for RepWave-Stem ViT-Tiny."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets as tv_datasets
from torchvision import transforms

SUPPORTED_DATASETS = ("neu_det", "gc10_det", "dermamnist", "cifar100")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IGNORED_DIR_NAMES = {
    "annotations",
    "annotation",
    "labels",
    "label",
    "xml",
    "xmls",
    "masks",
    "mask",
    "__macosx",
}
SPLIT_DIR_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}
CONTAINER_DIR_NAMES = {"images", "image", "img", "imgs", "data", "dataset"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NEU_PREFIX_MAP = {
    "cr": "crazing",
    "crazing": "crazing",
    "in": "inclusion",
    "inclusion": "inclusion",
    "pa": "patches",
    "patches": "patches",
    "ps": "pitted_surface",
    "pitted_surface": "pitted_surface",
    "rs": "rolled-in_scale",
    "rolled-in_scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "sc": "scratches",
    "scratches": "scratches",
}

EXPECTED_LAYOUT_MSG = (
    "Dataset '{dataset}' not found or empty under '{data_dir}'.\n"
    "Expected one of:\n"
    "  1. ImageFolder: <data_dir>/<class_name>/*.{{jpg,png,bmp}}\n"
    "  2. Nested split/images: <data_dir>/{{train,validation,images}}/<class_name>/*.{{jpg,png,bmp}}\n"
    "  3. Flat class-prefix files: <data_dir>/[images/]<class_prefix>_<id>.{{jpg,png,bmp}}\n"
    "     (e.g., NEU-DET: Cr_1.bmp, In_1.bmp, Pa_1.bmp, PS_1.bmp, RS_1.bmp, Sc_1.bmp)"
)


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def _child_dirs(path: Path) -> List[Path]:
    return sorted(
        d for d in path.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in IGNORED_DIR_NAMES
    )


def _infer_prefix_class(stem: str, dataset: str) -> str:
    """Infer class name from a flat filename like 'Cr_1', 'crazing-12', or 'silk_spot_03'."""
    parts = re.split(r"[\s_-]+", stem.strip())
    raw = parts[0].lower() if parts else stem.lower()
    if dataset == "neu_det":
        if raw in NEU_PREFIX_MAP:
            return NEU_PREFIX_MAP[raw]
        full_alpha = re.sub(r"\d+$", "", stem.lower()).strip("_- ")
        if full_alpha in NEU_PREFIX_MAP:
            return NEU_PREFIX_MAP[full_alpha]
    # Remove trailing digits from single-token prefixes like 'punching01' -> 'punching'
    if len(parts) == 1:
        cleaned = re.sub(r"\d+$", "", raw).strip("_- ")
        return cleaned or raw
    # Keep alphabetic prefix tokens before the first numeric/id token
    alpha_tokens = []
    for tok in parts:
        if re.fullmatch(r"\d+", tok) or re.search(r"\d", tok) and alpha_tokens:
            break
        alpha_tokens.append(tok.lower())
    return "_".join(alpha_tokens) if alpha_tokens else raw


def _collect_imagefolder_dir(root: Path) -> List[Tuple[Path, str]]:
    """Collect (image_path, class_name) if root directly contains class subdirs with images."""
    samples: List[Tuple[Path, str]] = []
    for cls_dir in _child_dirs(root):
        if cls_dir.name.lower() in SPLIT_DIR_NAMES or cls_dir.name.lower() in CONTAINER_DIR_NAMES:
            continue
        imgs = sorted(p for p in cls_dir.iterdir() if _is_image_file(p))
        for img in imgs:
            samples.append((img, cls_dir.name))
    return samples


def _collect_nested_split_or_container(root: Path) -> List[Tuple[Path, str]]:
    """Collect from nested train/val/test/images dirs if they hold class subdirs."""
    samples: List[Tuple[Path, str]] = []
    for sub in _child_dirs(root):
        name = sub.name.lower()
        if name not in SPLIT_DIR_NAMES and name not in CONTAINER_DIR_NAMES:
            continue
        direct = _collect_imagefolder_dir(sub)
        if direct:
            samples.extend(direct)
            continue
        # e.g., NEU-DET/train/images/<class_name>/*.jpg
        for inner in _child_dirs(sub):
            if inner.name.lower() in CONTAINER_DIR_NAMES:
                samples.extend(_collect_imagefolder_dir(inner))
    return samples


def _collect_flat_prefixed(root: Path, dataset: str) -> List[Tuple[Path, str]]:
    """Collect images directly in root or root/images using filename prefix as class."""
    candidates = [root]
    for sub in _child_dirs(root):
        if sub.name.lower() in CONTAINER_DIR_NAMES or sub.name.lower() in SPLIT_DIR_NAMES:
            candidates.append(sub)
            for inner in _child_dirs(sub):
                if inner.name.lower() in CONTAINER_DIR_NAMES:
                    candidates.append(inner)
    samples: List[Tuple[Path, str]] = []
    for cand in candidates:
        imgs = sorted(p for p in cand.iterdir() if _is_image_file(p))
        for img in imgs:
            cls_name = _infer_prefix_class(img.stem, dataset)
            samples.append((img, cls_name))
    return samples


def _resolve_search_roots(root: Path) -> List[Path]:
    """Handle common Kaggle/archive extra single wrapper directory."""
    roots = [root]
    subdirs = _child_dirs(root)
    if len(subdirs) == 1 and not any(_is_image_file(p) for p in root.iterdir()):
        roots.append(subdirs[0])
    return roots


def discover_image_samples(
    data_dir: str | Path,
    dataset: str,
) -> Tuple[List[Path], List[int], List[str]]:
    """Auto-detect ImageFolder, nested split/images, or flat prefix layout.

    Returns (image_paths, labels, class_names). Raises FileNotFoundError if missing/empty.
    """
    dataset = dataset.lower()
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(EXPECTED_LAYOUT_MSG.format(dataset=dataset, data_dir=root))

    raw_samples: List[Tuple[Path, str]] = []
    for search_root in _resolve_search_roots(root):
        raw_samples = _collect_imagefolder_dir(search_root)
        if not raw_samples:
            raw_samples = _collect_nested_split_or_container(search_root)
        if not raw_samples:
            raw_samples = _collect_flat_prefixed(search_root, dataset)
        if raw_samples:
            break

    if not raw_samples:
        raise FileNotFoundError(EXPECTED_LAYOUT_MSG.format(dataset=dataset, data_dir=root))

    # Deduplicate resolved paths while preserving deterministic sorted order.
    seen = set()
    unique_samples: List[Tuple[Path, str]] = []
    for path, cls_name in sorted(raw_samples, key=lambda x: str(x[0])):
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique_samples.append((path, cls_name))

    class_names = sorted({cls_name for _, cls_name in unique_samples})
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    paths = [p for p, _ in unique_samples]
    labels = [class_to_idx[c] for _, c in unique_samples]
    return paths, labels, class_names


def build_transforms(
    img_size: int = 224,
    is_train: bool = True,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Domain-safe augmentations for surface defects & deterministic eval pipeline."""
    if is_train:
        rot90 = transforms.RandomChoice(
            [
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270)),
            ]
        )
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                rot90,
                transforms.RandAugment(num_ops=2, magnitude=5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class DefectImageDataset(Dataset):
    """Lightweight RGB-converting image dataset backed by explicit file paths."""

    def __init__(
        self,
        paths: Sequence[Path],
        labels: Sequence[int],
        classes: Sequence[str],
        transform: Optional[Callable] = None,
    ) -> None:
        if len(paths) != len(labels):
            raise ValueError(f"paths ({len(paths)}) and labels ({len(labels)}) length mismatch.")
        self.paths = [Path(p) for p in paths]
        self.labels = [int(y) for y in labels]
        self.targets = self.labels
        self.classes = list(classes)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


class _TargetSqueezeWrapper(Dataset):
    """Wrap medmnist dataset to return (RGB tensor, scalar int label)."""

    def __init__(self, base: Dataset) -> None:
        self.base = base
        self.targets = [int(lbl[0]) if hasattr(lbl, "__len__") else int(lbl) for lbl in base.labels]
        self.classes = [str(i) for i in sorted(set(self.targets))]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, target = self.base[idx]
        if hasattr(target, "__len__"):
            target = int(target[0])
        return img, int(target)


def _load_dermamnist(
    data_dir: str | Path,
    split: str,
    transform: Callable,
    download: bool,
) -> Dataset:
    try:
        from medmnist import DermaMNIST
    except ImportError as exc:
        raise ImportError(
            "medmnist is required for --dataset dermamnist. Install via `pip install medmnist`."
        ) from exc

    root = Path(data_dir)
    if not download and not root.exists():
        raise FileNotFoundError(
            f"DermaMNIST directory '{root}' does not exist and download=False."
        )
    root.mkdir(parents=True, exist_ok=True)

    if split == "all":
        parts = [
            _TargetSqueezeWrapper(
                DermaMNIST(split=s, transform=transform, download=download, root=str(root), as_rgb=True)
            )
            for s in ("train", "val", "test")
        ]
        ds = ConcatDataset(parts)
        ds.targets = [y for p in parts for y in p.targets]  # type: ignore[attr-defined]
        ds.classes = parts[0].classes  # type: ignore[attr-defined]
        return ds

    if split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported DermaMNIST split '{split}'. Use train|val|test|all.")
    return _TargetSqueezeWrapper(
        DermaMNIST(split=split, transform=transform, download=download, root=str(root), as_rgb=True)
    )


def _load_cifar100(
    data_dir: str | Path,
    split: str,
    transform: Callable,
    download: bool,
) -> Dataset:
    root = Path(data_dir)
    if not download and not root.exists():
        raise FileNotFoundError(
            f"CIFAR-100 directory '{root}' does not exist and download=False."
        )
    root.mkdir(parents=True, exist_ok=True)

    if split == "all":
        train_ds = tv_datasets.CIFAR100(root=str(root), train=True, transform=transform, download=download)
        test_ds = tv_datasets.CIFAR100(root=str(root), train=False, transform=transform, download=download)
        ds = ConcatDataset([train_ds, test_ds])
        ds.targets = list(train_ds.targets) + list(test_ds.targets)  # type: ignore[attr-defined]
        ds.classes = list(train_ds.classes)  # type: ignore[attr-defined]
        return ds

    if split not in ("train", "test", "val"):
        raise ValueError(f"Unsupported CIFAR-100 split '{split}'. Use train|test|all.")
    is_train = split == "train"
    return tv_datasets.CIFAR100(root=str(root), train=is_train, transform=transform, download=download)


def build_dataset(
    dataset: str,
    data_dir: str | Path,
    img_size: int = 224,
    is_train: bool = True,
    split: str = "all",
    download: bool = False,
) -> Dataset:
    """Build a unified PyTorch Dataset yielding (3xHxW float tensor, int label)."""
    name = dataset.lower()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {SUPPORTED_DATASETS}.")

    tfm = build_transforms(img_size=img_size, is_train=is_train)

    if name in ("neu_det", "gc10_det"):
        paths, labels, classes = discover_image_samples(data_dir, name)
        return DefectImageDataset(paths=paths, labels=labels, classes=classes, transform=tfm)
    if name == "dermamnist":
        return _load_dermamnist(data_dir=data_dir, split=split, transform=tfm, download=download)
    return _load_cifar100(data_dir=data_dir, split=split, transform=tfm, download=download)


def extract_metadata(
    dataset: str,
    data_dir: str | Path,
    split: str = "all",
    download: bool = False,
) -> Tuple[List[int], List[str], Optional[List[str]]]:
    """Return (labels, class_names, relative_paths_or_none) without decoding images."""
    name = dataset.lower()
    root = Path(data_dir).resolve()
    if name in ("neu_det", "gc10_det"):
        paths, labels, classes = discover_image_samples(root, name)
        rel_paths = [str(p.resolve().relative_to(root)).replace("\\", "/") for p in paths]
        return labels, classes, rel_paths

    ds = build_dataset(name, data_dir=root, img_size=224, is_train=False, split=split, download=download)
    labels = [int(y) for y in ds.targets]  # type: ignore[attr-defined]
    classes = list(ds.classes)  # type: ignore[attr-defined]
    return labels, classes, None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect unified dataset loader.")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--data_dir", required=True, help="Root directory of dataset.")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--split", default="all", choices=("all", "train", "val", "test"))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--eval", action="store_true", help="Use deterministic eval transforms.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ds = build_dataset(
        dataset=args.dataset,
        data_dir=args.data_dir,
        img_size=args.img_size,
        is_train=not args.eval,
        split=args.split,
        download=args.download,
    )
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=False)
    images, labels = next(iter(loader))
    classes = getattr(ds, "classes", [])
    print(
        f"dataset={args.dataset} samples={len(ds)} classes={len(classes)} "
        f"batch_shape={tuple(images.shape)} label_range=({int(labels.min())},{int(labels.max())})"
    )


if __name__ == "__main__":
    main()
