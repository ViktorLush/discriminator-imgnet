"""Read-only Kaggle ImageNet discovery and flat validation ground truth."""
import csv
import os
from pathlib import Path
import re

from .common import read_json, sha256

IMAGENET_URL = "https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data"
CLASS_INDEX_URL = "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"


def standard_class_index():
    """Bundled small reference; IDs are sorted WNIDs, as in official U-ViT."""
    return Path(__file__).parent / "assets/imagenet_class_index.json"


def official_wnids():
    index = read_json(standard_class_index())
    return [index[str(i)][0] for i in range(1000)]


def walk_inputs(root, max_depth=8):
    """Never recurse through ImageNet image trees or cache shards."""
    root = Path(root)
    if not root.is_dir():
        return
    for directory, dirs, files in os.walk(root, followlinks=False):
        path = Path(directory)
        yield path, files
        if len(path.relative_to(root).parts) >= max_depth:
            dirs[:] = []
        else:
            dirs[:] = sorted(d for d in dirs if d not in
                {"train", "val", "test", "Annotations", "ImageSets", "uint8_cache", "transactions", ".git"}
                and not re.fullmatch(r"n\d{8}", d))


def ancillary_file(root, filename):
    for parent in [Path(root), *list(Path(root).parents)[:5]]:
        candidate = parent / filename
        if candidate.is_file():
            return candidate
    return None


def resolve_imagenet_source(root=None, val_solution_csv=None, input_root="/kaggle/input"):
    if root is not None:
        base = Path(root).expanduser().resolve()
        probes = [base, base / "ILSVRC/Data/CLS-LOC", base / "Data/CLS-LOC"]
        candidates = [p for p in probes if (p / "train").is_dir() and (p / "val").is_dir()]
    else:
        candidates = [p for p, _ in walk_inputs(input_root)
                      if (p / "train").is_dir() and (p / "val").is_dir()]
    candidates = sorted(set(p.resolve() for p in candidates))
    if not candidates:
        raise FileNotFoundError("ImageNet not found. Accept competition access and Add Input: "
            + IMAGENET_URL + "; or set IMAGENET_ROOT to ILSVRC/Data/CLS-LOC. No full dataset is copied/unpacked.")
    if len(candidates) != 1:
        raise ValueError(f"Multiple ImageNet roots found: {candidates}; set IMAGENET_ROOT explicitly")
    root = candidates[0]
    flat = not any(p.is_dir() for p in (root / "val").iterdir())
    csv_path = Path(val_solution_csv).expanduser().resolve() if val_solution_csv else ancillary_file(root, "LOC_val_solution.csv")
    if csv_path is not None and not csv_path.is_file():
        raise FileNotFoundError(f"LOC_val_solution.csv not found: {csv_path}")
    if flat and csv_path is None:
        raise FileNotFoundError("Flat ImageNet validation requires LOC_val_solution.csv; attach the competition CSV or set VAL_SOLUTION_CSV")
    return {"root": str(root), "validation_layout": "flat_csv" if flat else "class_folders",
            "val_solution_csv": str(csv_path) if csv_path else None}


def validation_labels(csv_path, wnids):
    """CSV contains WNID plus box coordinates; multiple boxes must share a class."""
    valid = set(wnids)
    labels = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"ImageId", "PredictionString"} <= set(reader.fieldnames or []):
            raise ValueError("LOC_val_solution.csv needs ImageId and PredictionString columns")
        for row in reader:
            image_id = row["ImageId"]
            tokens = (row["PredictionString"] or "").split()
            if not re.fullmatch(r"ILSVRC2012_val_\d{8}", image_id or ""):
                raise ValueError(f"Invalid validation ImageId: {image_id}")
            if image_id in labels:
                raise ValueError(f"Duplicate validation ImageId: {image_id}")
            if not tokens or len(tokens) % 5:
                raise ValueError(f"Malformed validation labels/boxes: {image_id}")
            classes = set(tokens[::5])
            if len(classes) != 1 or not classes <= valid:
                raise ValueError(f"Unknown/ambiguous validation WNID: {image_id}: {classes}")
            for i in range(0, len(tokens), 5):
                try:
                    x1, y1, x2, y2 = map(int, tokens[i + 1:i + 5])
                except ValueError as error:
                    raise ValueError(f"Invalid validation bounding box: {image_id}") from error
                if min(x1, y1) < 0 or x2 < x1 or y2 < y1:
                    raise ValueError(f"Invalid validation bounding box: {image_id}")
            labels[image_id] = next(iter(classes))
    return labels


def flat_validation_files(root, csv_path, mapping):
    wnids = [r["wnid"] for r in mapping]
    if wnids != official_wnids():
        raise ValueError("Kaggle class mapping must match all 1000 original U-ViT sorted WNIDs")
    labels = validation_labels(csv_path, wnids)
    files = {}
    for path in (Path(root) / "val").iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif"}:
            if path.stem in files:
                raise ValueError(f"Duplicate validation image stem: {path.stem}")
            files[path.stem] = path
    if set(files) != set(labels):
        raise ValueError("Validation JPEG IDs and LOC_val_solution.csv differ (missing/extra images or labels)")
    if set(labels.values()) != set(wnids):
        raise ValueError("Validation CSV must cover all 1000 ImageNet classes")
    groups = {w: [] for w in wnids}
    for image_id, path in files.items():
        groups[labels[image_id]].append(path)
    return groups
