# Load Cora and build train/val/test link splits (shared by every model).
from pathlib import Path
import random

import numpy as np
import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid

ROOT = Path(__file__).resolve().parent


def load_splits(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds = Planetoid(root=str(ROOT / "data" / "Planetoid"), name="Cora")
    split = T.RandomLinkSplit(
        num_val=0.05,
        num_test=0.10,
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0,
    )
    return split(ds[0])