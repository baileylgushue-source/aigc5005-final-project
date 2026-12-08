from sklearn.model_selection import GroupShuffleSplit

from pii_detector.features import GROUP


def split_data(df, seed=42):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.4,
        random_state=seed,
    )

    train_idx, remaining_idx = next(splitter.split(df, groups=df[GROUP]))

    train = df.iloc[train_idx].copy()
    remaining = df.iloc[remaining_idx].copy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=seed,
    )

    val_idx, test_idx = next(splitter.split(remaining, groups=remaining[GROUP]))

    validation = remaining.iloc[val_idx].copy()
    test = remaining.iloc[test_idx].copy()

    return train, validation, test
