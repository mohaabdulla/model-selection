#!/usr/bin/env python3

import numpy as np
from sklearn.model_selection import KFold


def main() -> None:
    X = np.array(np.arange(1, 21).reshape(10, -1))
    y = np.array(np.arange(1, 11))

    kf = KFold(n_splits=5)

    for fold_number, (train_index, test_index) in enumerate(kf.split(X, y), start=1):
        print(f"Fold:  {fold_number}")
        print(f"TRAIN: {train_index} TEST: {test_index}")
        print()


if __name__ == "__main__":
    main()
