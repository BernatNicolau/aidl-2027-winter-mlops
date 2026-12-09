"""Chinese MNIST: a custom `Dataset` and a factory that builds the train/val/test loaders.

Convention followed here: the data module owns everything about the data (dataset class
+ loader creation) and never imports `main`; `main` passes in the values it wants to tune
(`batch_size`, `seed`) as function arguments.
"""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split
from torchvision.io import read_image


class MyDataset(torch.utils.data.Dataset):
    """One sample = (image, label).

    - image: float32 tensor `[1, 64, 64]` with values in 0..1 (grayscale, 1 channel)
    - label: long (int64) scalar tensor in 0..14 (15 classes)

    A map-style `Dataset` only needs `__len__` and `__getitem__`; the `DataLoader` does
    the batching, shuffling and parallel loading on top of it.
    """

    def __init__(self, images_path: Path, labels_path: str | Path):
        super().__init__()  # always call the parent constructor
        # Accept str or Path but store Path: the `/` join operator only works on Path.
        self.images_path = Path(images_path)
        self.labels_path = Path(labels_path)
        # Only the small CSV table (suite_id, sample_id, code) is loaded here. The images
        # are NOT loaded now: they are read one by one in __getitem__ (lazy loading), so
        # memory stays small and DataLoader workers can read them in parallel.
        self.labels = pd.read_csv(self.labels_path)

    def __len__(self):
        # One row per image. DataLoader and random_split use this to know the size.
        return len(self.labels)

    def __getitem__(self, idx):
        thislabel = self.labels.iloc[idx]  # CSV row `idx`
        # The file name is built from three CSV columns: input_<suite>_<sample>_<code>.jpg
        image_path = (
            self.images_path
            / f"input_{thislabel['suite_id']}_{thislabel['sample_id']}_{thislabel['code']}.jpg"
        )
        # read_image returns uint8 `[C, H, W]` in 0..255; the model needs float32, and
        # dividing by 255 normalizes the pixels to 0..1.
        image = read_image(str(image_path)).float() / 255.0
        # `code` goes 1..15 but CrossEntropyLoss expects class indices 0..14
        # (a label outside that range raises "Target N is out of bounds").
        label = thislabel["code"] - 1
        # Class indices must be dtype long (int64), unlike the float inputs.
        label_tensor = torch.tensor(label, dtype=torch.long)
        return image, label_tensor


def get_dataloaders(
    images_path: Path, labels_path: str | Path, batch_size: int = 64, seed=0
):
    """Build `(train_loader, val_loader, test_loader)` with a 75/15/10 split.

    Order matters: split the *dataset* first, then make one loader per subset. Splitting
    after batching (or shuffling the whole dataset) would leak validation samples into
    training.

    - `batch_size` is a hyperparameter, so it comes in as an argument (from `config`).
    - `seed` makes the split reproducible. A local `torch.Generator` is used instead of
      the global RNG, so the same seed always gives the same split; this keeps every
      Ray trial on the same validation set, which makes trials comparable.
    - The test loader is for one final evaluation only, never for choosing settings.
    """
    dataset = MyDataset(images_path, labels_path)
    generator = torch.Generator().manual_seed(seed)
    # random_split returns `Subset` objects (views of the same dataset, no data copied).
    # Fractions must sum to 1.
    dataset_train, dataset_validate, dataset_test = random_split(
        dataset, [0.75, 0.15, 0.1], generator=generator
    )
    # Positional args are (dataset, batch_size, shuffle). Only train is shuffled: a new
    # order every epoch helps SGD; evaluation does not update weights, so order is
    # irrelevant and a fixed order keeps results comparable.
    dl_train = DataLoader(dataset_train, batch_size, True)
    dl_val = DataLoader(dataset_validate, batch_size, False)
    dl_test = DataLoader(dataset_test, batch_size, False)

    return dl_train, dl_val, dl_test
