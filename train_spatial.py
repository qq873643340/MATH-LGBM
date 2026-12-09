"""Train and evaluate MATH-LGBM with repeated spatially grouped five-fold validation."""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from model import draw_random_state, has_all_classes, run_experiment


def spatial_groups(data):
    return np.array([
        f"{block}:{index // 50}" for block, index in zip(data.block, data.source_cycle_index)
    ])


def purge_neighbors(data, train, test):
    test_positions = set(zip(data.block[test], data.source_cycle_index[test]))
    keep = [
        all((data.block[i], data.source_cycle_index[i] + offset) not in test_positions for offset in (-1, 0, 1))
        for i in train
    ]
    return train[keep]


def inner_split(data, outer_train, groups, rng):
    splitter = GroupShuffleSplit(n_splits=200, test_size=0.2, random_state=draw_random_state(rng))
    for train_position, dev_position in splitter.split(outer_train, groups=groups[outer_train]):
        train, dev = outer_train[train_position], outer_train[dev_position]
        if has_all_classes(data.targets[train]) and len(np.unique(data.targets[dev, 0])) >= 4:
            return train, dev
    return None


def split_folds(data, rng, seen):
    groups = spatial_groups(data)
    for _ in range(300):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=draw_random_state(rng))
        splits = list(outer.split(data.cycle_id, data.targets[:, 0], groups))
        signature = tuple(sorted(tuple(test.tolist()) for _, test in splits))
        if signature in seen:
            continue
        folds = []
        for outer_train, test in splits:
            outer_train = purge_neighbors(data, outer_train, test)
            if not has_all_classes(data.targets[outer_train]):
                break
            validation = inner_split(data, outer_train, groups, rng)
            if validation is None:
                break
            train, dev = validation
            folds.append((outer_train, train, dev, test))
        if len(folds) == 5:
            seen.add(signature)
            return folds
    raise RuntimeError("Could not form a new spatial partition with complete training-class coverage.")


if __name__ == "__main__":
    run_experiment(__doc__, "spatial", "feature_hybrid", split_folds)
