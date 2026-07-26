import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import TensorDataset, DataLoader


def load_data(split, batch_size=64):
    """
    split = "train" أو "test"
    """

    base_path = rf"D:\desktop\UCI-HAR\UCI-HAR Dataset\{split}\Inertial Signals"

    files = [
        f"body_acc_x_{split}.txt",
        f"body_acc_y_{split}.txt",
        f"body_acc_z_{split}.txt",
        f"body_gyro_x_{split}.txt",
        f"body_gyro_y_{split}.txt",
        f"body_gyro_z_{split}.txt",
        f"total_acc_x_{split}.txt",
        f"total_acc_y_{split}.txt",
        f"total_acc_z_{split}.txt",
    ]

    arrays = []

    for file in files:

        full_path = os.path.join(base_path, file)

        df = pd.read_csv(
            full_path,
            sep=r"\s+",
            header=None
        )

        arrays.append(df.to_numpy())

    X = np.stack(arrays, axis=-1)

    label_path = rf"D:\desktop\UCI-HAR\UCI-HAR Dataset\{split}\y_{split}.txt"

    y = pd.read_csv(
        label_path,
        header=None
    ).to_numpy() - 1

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long).squeeze()

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train")
    )

    return loader