import torch
from torch.utils.data import Dataset
from common import pixels


class Scans(Dataset):
    def __init__(self, rows, labels, views, size):
        self.rows = rows
        self.labels = labels
        self.views = views
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        a = pixels(row)
        if a.shape != (self.size, self.size):
            raise ValueError("Prepared size differs from model configuration")
        image = torch.from_numpy(a.astype("float32") / 32767.5 - 1)[None]
        return image, self.labels[row["label"]], self.views[row["view"]]


def vocabulary(rows, field):
    return {v: i + 1 for i, v in enumerate(sorted({r[field] for r in rows}))}


def choose_device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)
