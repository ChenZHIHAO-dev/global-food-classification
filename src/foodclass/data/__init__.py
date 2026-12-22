"""Dataset schemas, reproducible folds, and aspect-preserving TTA."""
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedKFold


def validate_ids(frame, expected=None):
    if "id" not in frame.columns:
        raise ValueError("Missing id column")
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("Missing or duplicate image IDs")
    if not frame.id.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("IDs must be nonempty strings")
    if expected is not None and frame.id.tolist() != list(expected):
        raise ValueError("Image ID order differs from expected order")


def load_tables(zip_path):
    with ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        template_name = next((name for name in ("submission_example.csv", "sample_submission.csv") if name in names), None)
        if template_name is None:
            raise ValueError("Missing submission template")
        tables = [pd.read_csv(archive.open(name), dtype={"id": str}) for name in ("train.csv", "test.csv", template_name)]
    train, test, template = tables
    for frame, columns in zip(tables, (["id", "label"], ["id"], ["id", "label"])):
        if frame.columns.tolist() != columns:
            raise ValueError(f"Expected columns {columns}, received {frame.columns.tolist()}")
        validate_ids(frame)
    validate_ids(template, test.id)
    if train.label.isna().any() or not train.label.map(lambda label: isinstance(label, str) and bool(label)).all():
        raise ValueError("Training labels must be nonempty strings")
    if set(train.id) & set(test.id):
        raise ValueError("Train and test IDs overlap")
    return train, test, template


def make_folds(labels, n_splits=5, seed=42):
    labels = np.asarray(labels)
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(labels)), labels))


def four_views(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    crop_width, crop_height = max(1, round(width * .85)), max(1, round(height * .85))
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    crop = image.crop((left, top, left + crop_width, top + crop_height))
    return image, ImageOps.mirror(image), crop, ImageOps.mirror(crop)


class ImageDataset:
    """One image per index. ZIP handles open lazily inside each worker."""

    def __init__(self, zip_path, split, ids):
        self.zip_path = str(Path(zip_path))
        self.split = split
        self.ids = list(ids)
        self._archive = None

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        return {**self.__dict__, "_archive": None}

    def __getitem__(self, index):
        if self._archive is None:
            self._archive = ZipFile(self.zip_path)
        image_id = self.ids[index]
        if Path(image_id).name != image_id:
            raise ValueError("Image IDs must be filenames")
        with Image.open(io.BytesIO(self._archive.read(f"{self.split}_images/{image_id}"))) as image:
            return image_id, four_views(image)

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = None


def image_collate(batch):
    return [item[0] for item in batch], [view for item in batch for view in item[1]]
