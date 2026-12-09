"""Train and evaluate MATH-LGBM with repeated shuffled stratified five-fold validation."""

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from model import draw_random_state, has_all_classes, run_experiment


def inner_split(data, outer_train, rng):
    splitter = StratifiedShuffleSplit(n_splits=200, test_size=0.2, random_state=draw_random_state(rng))
    for train_position, dev_position in splitter.split(outer_train, data.targets[outer_train, 0]):
        train, dev = outer_train[train_position], outer_train[dev_position]
        if has_all_classes(data.targets[train]) and has_all_classes(data.targets[dev]):
            return train, dev
    return None


def split_folds(data, rng, seen):
    for _ in range(300):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=draw_random_state(rng))
        splits = list(outer.split(data.cycle_id, data.targets[:, 0]))
        signature = tuple(sorted(tuple(test.tolist()) for _, test in splits))
        if signature in seen:
            continue
        folds = []
        for outer_train, test in splits:
            if not (has_all_classes(data.targets[outer_train]) and has_all_classes(data.targets[test])):
                break
            validation = inner_split(data, outer_train, rng)
            if validation is None:
                break
            train, dev = validation
            folds.append((outer_train, train, dev, test))
        if len(folds) == 5:
            seen.add(signature)
            return folds
    raise RuntimeError("Could not form a new stratified partition with complete class coverage.")


if __name__ == "__main__":
    run_experiment(__doc__, "stratified", "probability_fusion", split_folds)
