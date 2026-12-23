"""MHIST dataset and splits, copied from notebooks/load_data_and_embeddings.ipynb."""
import os

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

DATA_DIR = "/Users/maylingchen/Downloads/MHISTDataset"
IMAGES_DIR = f"{DATA_DIR}/images"
ANNOT_PATH = f"{DATA_DIR}/annotations.csv"

LABEL_MAP = {"HP": 0, "SSA": 1}
C_COL = "Number of Annotators who Selected SSA (Out of 7)"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_tf = transforms.Compose([
    transforms.ToTensor(),             # PIL -> float tensor in [0,1], shape (3,224,224)
    transforms.Normalize(MEAN, STD),   # ImageNet stats the pretrained weights expect
])


def load_splits(annot_path=ANNOT_PATH):
    """Return (train_df, val_df, test_df): MHIST's test set, plus a stratified 80/20 train/val split."""
    df = pd.read_csv(annot_path)
    train_full = df[df["Partition"] == "train"]
    test_df = df[df["Partition"] == "test"]
    train_df, val_df = train_test_split(
        train_full, test_size=0.2,
        stratify=train_full["Majority Vote Label"], random_state=42)
    return train_df, val_df, test_df


class MHISTDataset(Dataset):
    """Yields (image, y, c, idx).

    shift_fn: optional callable (img, idx) -> img, applied to the [0,1] float
    tensor right after ToTensor and before the rest of `transform` (Normalize).
    It receives idx, the row position in this split, so it can seed itself per
    image. It requires `transform` to be a Compose containing one ToTensor.
    """

    def __init__(self, df, img_dir, transform=None, shift_fn=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.shift_fn = shift_fn
        if shift_fn is not None:
            steps = getattr(transform, "transforms", [])
            if sum(isinstance(t, transforms.ToTensor) for t in steps) != 1:
                raise ValueError("shift_fn needs a Compose transform with exactly one ToTensor")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.img_dir, row["Image Name"])
        image = Image.open(path).convert("RGB")
        if self.shift_fn is not None:
            for t in self.transform.transforms:
                image = t(image)
                if isinstance(t, transforms.ToTensor):
                    image = self.shift_fn(image, idx)
        elif self.transform:
            image = self.transform(image)
        y = LABEL_MAP[row["Majority Vote Label"]]   # 0 = HP, 1 = SSA
        c = int(row[C_COL])                          # number of SSA votes, 0..7
        return image, y, c, idx
