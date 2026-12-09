"""MATH-LGBM and shared training routines for dual-horizon TBM support prediction."""

from __future__ import annotations

import argparse
import json
import os
import secrets
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


CLASSES = np.arange(10)
HORIZONS = ("current", "next")
RISING_CHANNELS = (
    "rising_torque", "rising_rpm", "rising_thrust", "rising_advance", "rising_tpi", "rising_fpi",
)
STABLE_FEATURES = tuple(
    f"param{i:03d}_mean"
    for i in (11, 18, 30, 31, 33, 49, 72, 79, 107, 114, 115, 195, 196, 198, 214, 232, 233, 238, 252, 253)
)
GEOLOGY_FEATURES = (
    "rock_mass_class", "adverse_geology", "hydrogeology", "joint_development",
    "rock_mass_integrity", "rqd", "face_water", "rock_strength_class", "joint_aperture_class",
)
NUMERIC_FEATURES = (*STABLE_FEATURES, "rock_mass_integrity", "rqd")
CATEGORICAL_FEATURES = tuple(name for name in GEOLOGY_FEATURES if name not in NUMERIC_FEATURES)
TSP_FEATURES = ("tsp_vs", "tsp_poisson_ratio")

NETWORK_GRID = {
    "optimizer": ("SGD", "Adam", "AdamW"),
    "learning_rate": (0.0003, 0.001, 0.003),
    "weight_decay": (0.00001, 0.0001, 0.001),
    "batch_size": (8, 16, 32, 64, 128),
}
LIGHTGBM_GRID = {
    "learning_rate": (0.005, 0.01, 0.02, 0.05),
    "num_leaves": (15, 31, 63),
    "max_depth": (6, 8),
    "min_child_samples": (10, 20, 50, 100),
    "colsample_bytree": (0.7, 0.85, 1.0),
    "reg_lambda": (0, 5),
}
ADOPTED_NETWORK = dict(optimizer="AdamW", learning_rate=0.001, weight_decay=0.0001, batch_size=128)
ADOPTED_LIGHTGBM = dict(
    learning_rate=0.02, num_leaves=31, max_depth=8, min_child_samples=50,
    colsample_bytree=0.85, reg_lambda=5,
)
FUSION_WEIGHTS = np.linspace(0.0, 1.0, 21)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.layers = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        weights = self.layers(values.mean(dim=-1))
        return values * weights.unsqueeze(-1)


class TemporalAttention(nn.Module):
    def __init__(self, channels: int, late_phase_bias: float = 0.0) -> None:
        super().__init__()
        self.score = nn.Linear(channels, 1, bias=False)
        self.late_phase_bias = late_phase_bias

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        scores = self.score(hidden.transpose(1, 2)).squeeze(-1)
        ramp = torch.linspace(0.0, 1.0, hidden.shape[-1], device=hidden.device)
        attention = (scores + self.late_phase_bias * ramp).softmax(dim=-1)
        return torch.einsum("bct,bt->bc", hidden, attention)


class SparseTSPGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 32))
        self.gate = nn.Sequential(nn.Linear(3, 32), nn.Sigmoid())

    def forward(self, tsp: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat((tsp, available), dim=1)) * available
        return self.feature(tsp) * gate


class InteractionGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context = nn.Linear(64, 64)
        self.gate = nn.Sequential(nn.Linear(128, 64), nn.Sigmoid())

    def forward(self, sequence: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        weight = self.gate(torch.cat((sequence, context), dim=1))
        return sequence + weight * self.context(context)


class MATHEncoder(nn.Module):
    def __init__(self, tabular_dim: int) -> None:
        super().__init__()
        self.sequence_encoder = nn.Sequential(
            nn.Conv1d(6, 64, kernel_size=5, padding=2),
            nn.ReLU(), nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(), nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(), nn.BatchNorm1d(128),
            SqueezeExcitation(128),
        )
        self.attention = nn.ModuleList((TemporalAttention(128), TemporalAttention(128, 0.2)))
        self.sequence_projection = nn.Linear(128, 64)
        self.tabular_encoder = nn.Sequential(nn.Linear(tabular_dim, 128), nn.ReLU(), nn.Linear(128, 32))
        self.tsp_encoder = SparseTSPGate()
        self.interaction = InteractionGate()
        self.fusion = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.heads = nn.ModuleList(nn.Linear(64, len(CLASSES)) for _ in HORIZONS)

    def forward(self, sequence, tabular, tsp, available):
        hidden = self.sequence_encoder(sequence)
        context = torch.cat((self.tabular_encoder(tabular), self.tsp_encoder(tsp, available)), dim=1)
        embeddings = tuple(
            torch.cat((self.interaction(self.sequence_projection(pool(hidden)), context), context), dim=1)
            for pool in self.attention
        )
        logits = tuple(head(self.fusion(embedding)) for head, embedding in zip(self.heads, embeddings))
        return logits, embeddings


@dataclass(frozen=True)
class CycleData:
    cycle_id: np.ndarray
    block: np.ndarray
    cycle_index: np.ndarray
    source_cycle_index: np.ndarray
    sequence: np.ndarray
    sequence_summary: np.ndarray
    tabular: pd.DataFrame
    tsp: np.ndarray
    available: np.ndarray
    targets: np.ndarray


def load_cycles(path: Path) -> CycleData:
    table = pq.read_table(path)
    required = {
        "cycle_id", "block", "cycle_index", "support_current", "support_next", "has_tsp",
        *RISING_CHANNELS, *STABLE_FEATURES, *GEOLOGY_FEATURES, *TSP_FEATURES,
    }
    if missing := required.difference(table.column_names):
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    sequence_columns = []
    for name in RISING_CHANNELS:
        column = table[name].combine_chunks()
        if (
            not pa.types.is_fixed_size_list(column.type) or column.type.list_size != 128
            or column.null_count or column.values.null_count
        ):
            raise ValueError(f"{name} must contain 128 finite values per cycle")
        sequence_columns.append(column.values.to_numpy().reshape(len(table), 128))
    sequence = np.stack(sequence_columns, axis=1).astype(np.float32)
    frame = table.drop_columns(list(RISING_CHANNELS)).to_pandas()
    source_index = frame.get("source_cycle_index", frame["cycle_index"])
    keys = frame[["cycle_id", "block", "cycle_index"]].assign(source_cycle_index=source_index)
    if (
        keys.isna().any().any() or not frame.cycle_id.is_unique
        or any(keys.duplicated(["block", position]).any() for position in ("cycle_index", "source_cycle_index"))
    ):
        raise ValueError("Cycle identifiers and block positions must be unique and complete")
    label_columns = ("support_current", "support_next")
    if any(not pa.types.is_integer(table[name].type) or table[name].null_count for name in label_columns):
        raise ValueError("Support labels must be non-missing integers")
    targets = frame[list(label_columns)].to_numpy(dtype=np.int64) - 1
    if any(not np.array_equal(np.unique(y), CLASSES) for y in targets.T):
        raise ValueError("Both targets must cover support classes 1 through 10")
    tsp = frame[list(TSP_FEATURES)].to_numpy(dtype=np.float32)
    available = frame.has_tsp.to_numpy(dtype=bool)
    if not np.array_equal(np.isfinite(tsp).all(axis=1), available) or np.isfinite(tsp[~available]).any():
        raise ValueError("TSP availability disagrees with the TSP measurements")
    tabular = frame[[*STABLE_FEATURES, *GEOLOGY_FEATURES]]
    if not np.isfinite(sequence).all() or not np.isfinite(frame[list(STABLE_FEATURES)].to_numpy()).all():
        raise ValueError("Non-finite operating measurements in the cycle data")
    summary = np.hstack((
        sequence.mean(axis=2), sequence.std(axis=2), sequence.min(axis=2), sequence.max(axis=2),
    ))
    return CycleData(
        frame.cycle_id.to_numpy(), frame.block.to_numpy(), frame.cycle_index.to_numpy(),
        source_index.to_numpy(),
        sequence, summary, tabular, tsp, available.reshape(-1, 1).astype(np.float32), targets,
    )


class FoldFeatures:
    def __init__(self, data: CycleData, train: np.ndarray) -> None:
        self.data = data
        self.tabular = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(NUMERIC_FEATURES)),
            ("categorical", make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), list(CATEGORICAL_FEATURES)),
        ]).fit(data.tabular.iloc[train])
        self.sequence_scaler = StandardScaler().fit(data.sequence_summary[train])
        valid = train[data.available[train, 0] > 0]
        self.tsp_scaler = StandardScaler().fit(data.tsp[valid] if len(valid) else np.zeros((1, 2)))

    def prepare(self, rows: np.ndarray):
        data = self.data
        tabular = self.tabular.transform(data.tabular.iloc[rows]).astype(np.float32)
        available = data.available[rows]
        valid = available[:, 0] > 0
        tsp = np.zeros((len(rows), 2), dtype=np.float32)
        if valid.any():
            tsp[valid] = self.tsp_scaler.transform(data.tsp[rows[valid]])
        summary = self.sequence_scaler.transform(data.sequence_summary[rows])
        raw = np.hstack((summary, tabular, available, tsp)).astype(np.float32)
        inputs = TensorDataset(*(torch.from_numpy(values) for values in (
            data.sequence[rows], tabular, tsp, available,
        )))
        return inputs, raw


def validation_f1(targets, probabilities):
    return tuple(
        float(f1_score(y, prob.argmax(axis=1), labels=CLASSES, average="macro", zero_division=0))
        for y, prob in zip(targets.T, probabilities)
    )


@torch.inference_mode()
def predict_network(network, inputs, batch_size, device, embeddings=False):
    network.eval()
    probabilities = ([], [])
    features = ([], [])
    for batch in DataLoader(inputs, batch_size=batch_size):
        logits, learned = network(*(value.to(device) for value in batch))
        for h in range(len(HORIZONS)):
            probabilities[h].append(logits[h].softmax(dim=1).cpu().numpy())
            if embeddings:
                features[h].append(learned[h].cpu().numpy())
    return tuple(np.vstack(values) for values in probabilities), (
        tuple(np.vstack(values) for values in features) if embeddings else ()
    )


def class_weighted_focal_loss(logits, targets, weights, gamma):
    log_probability = F.log_softmax(logits, dim=1).gather(1, targets[:, None]).squeeze(1)
    return (-weights[targets] * (1.0 - log_probability.exp()).pow(gamma) * log_probability).mean()


def fit_network(train_inputs, dev_inputs, y_train, y_dev, params, run_seed, epochs, smoke, device):
    torch.manual_seed(run_seed)
    network = MATHEncoder(train_inputs.tensors[1].shape[1]).to(device)
    optimizer = getattr(torch.optim, params["optimizer"])(
        network.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6,
    )
    counts = np.bincount(y_train.ravel(), minlength=len(CLASSES))
    weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    weights = torch.as_tensor(np.clip(weights / weights.mean(), 0.25, 5.0), dtype=torch.float32, device=device)
    current = y_train[:, 0]
    frequencies = np.bincount(current, minlength=len(CLASSES))
    sampler = WeightedRandomSampler(
        1.0 / frequencies[current], len(current), replacement=True,
        generator=torch.Generator().manual_seed(run_seed),
    )
    data = TensorDataset(*train_inputs.tensors, torch.from_numpy(np.ascontiguousarray(y_train)))
    loader = DataLoader(data, batch_size=params["batch_size"], sampler=sampler)
    best_score, best_epoch = -np.inf, 0
    best_state = None
    stale = 0
    for epoch in range(1, epochs + 1):
        network.train()
        gamma = 0.0 if epoch <= max(1, int(epochs * 0.4)) else 1.5
        for *inputs, targets in loader:
            targets = targets.to(device)
            logits, _ = network(*(value.to(device) for value in inputs))
            loss = class_weighted_focal_loss(logits[0], targets[:, 0], weights, gamma)
            loss = loss + 1.2 * class_weighted_focal_loss(logits[1], targets[:, 1], weights, gamma)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
        probabilities, _ = predict_network(network, dev_inputs, params["batch_size"], device)
        scores = validation_f1(y_dev, probabilities)
        objective = float(np.mean(scores))
        schedule.step(objective)
        if epoch < (1 if smoke else 20):
            continue
        if objective > best_score + 1e-5:
            best_score, best_epoch, best_scores = objective, epoch, scores
            best_state = deepcopy(network.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 12:
            break
    network.load_state_dict(best_state)
    network.eval().requires_grad_(False)
    return network, best_epoch, best_scores


def fit_trees(features, targets, params, run_seed, threads, smoke):
    return tuple(
        lgb.LGBMClassifier(
            objective="multiclass", num_class=len(CLASSES), n_estimators=12 if smoke else 600,
            subsample=0.8, subsample_freq=1, class_weight="balanced", random_state=run_seed + horizon,
            n_jobs=threads, verbosity=-1, **params,
        ).fit(features, y)
        for horizon, y in enumerate(targets.T)
    )


def predict_trees(models, features):
    return tuple(
        tree.booster_.predict(features)[:, np.argsort(tree.classes_)]
        for tree in models
    )


def fuse(neural, trees, weight):
    return tuple(weight * a + (1.0 - weight) * b for a, b in zip(neural, trees))


def score_record(params, scores):
    return dict(params, current_macro_f1=scores[0], next_macro_f1=scores[1], mean_macro_f1=float(np.mean(scores)))


def fit_fold(data, outer_train, train, dev, test, rng, args, device, output):
    output.mkdir()
    fit_features = FoldFeatures(data, train)
    train_inputs, train_raw = fit_features.prepare(train)
    dev_inputs, dev_raw = fit_features.prepare(dev)
    y_train, y_dev = data.targets[train], data.targets[dev]
    network_seed = draw_random_state(rng)
    tree_seed = draw_random_state(rng)
    if args.smoke:
        network_candidates = (ADOPTED_NETWORK, dict(ADOPTED_NETWORK, optimizer="Adam"))
        tree_candidates = (ADOPTED_LIGHTGBM, dict(ADOPTED_LIGHTGBM, num_leaves=15))
    elif args.search == "adopted":
        network_candidates, tree_candidates = (ADOPTED_NETWORK,), (ADOPTED_LIGHTGBM,)
    else:
        network_candidates = ParameterGrid(NETWORK_GRID)
        tree_candidates = ParameterGrid(LIGHTGBM_GRID)

    network_scores = []
    best_network_score = -np.inf
    for candidate in network_candidates:
        fitted, epoch, scores = fit_network(
            train_inputs, dev_inputs, y_train, y_dev, candidate, network_seed,
            2 if args.smoke else 80, args.smoke, device,
        )
        record = score_record(dict(candidate, best_epoch=epoch), scores)
        network_scores.append(record)
        if record["mean_macro_f1"] > best_network_score:
            network, network_config, best_network_score = fitted, record, record["mean_macro_f1"]
    pd.DataFrame(network_scores).to_csv(output / "network_grid.csv", index=False)
    batch_size = network_config["batch_size"]
    _, train_embedding = predict_network(network, train_inputs, batch_size, device, embeddings=True)
    dev_neural, dev_embedding = predict_network(network, dev_inputs, batch_size, device, embeddings=True)
    hybrid_train = np.hstack((*train_embedding, train_raw))
    hybrid_dev = np.hstack((*dev_embedding, dev_raw))

    tree_scores = []
    best_tree_score = -np.inf
    for candidate in tree_candidates:
        fitted = fit_trees(hybrid_train, y_train, candidate, tree_seed, args.threads, args.smoke)
        probabilities = predict_trees(fitted, hybrid_dev)
        record = score_record(candidate, validation_f1(y_dev, probabilities))
        tree_scores.append(record)
        if record["mean_macro_f1"] > best_tree_score:
            tree_config, dev_trees, best_tree_score = candidate, probabilities, record["mean_macro_f1"]
    pd.DataFrame(tree_scores).to_csv(output / "lightgbm_grid.csv", index=False)

    fusion_grid = [
        score_record({"neural_weight": float(weight)}, validation_f1(y_dev, fuse(dev_neural, dev_trees, weight)))
        for weight in FUSION_WEIGHTS
    ]
    selected_fusion = max(fusion_grid, key=lambda row: (row["mean_macro_f1"], -abs(row["neural_weight"] - 0.5)))
    weight = selected_fusion["neural_weight"]
    pd.DataFrame(fusion_grid).to_csv(output / "fusion_grid.csv", index=False)

    outer_inputs, outer_raw = fit_features.prepare(outer_train)
    _, outer_embedding = predict_network(network, outer_inputs, batch_size, device, embeddings=True)
    models = fit_trees(
        np.hstack((*outer_embedding, outer_raw)), data.targets[outer_train], tree_config,
        draw_random_state(rng), args.threads, args.smoke,
    )
    test_inputs, test_raw = fit_features.prepare(test)
    test_neural, test_embedding = predict_network(network, test_inputs, batch_size, device, embeddings=True)
    feature_hybrid = predict_trees(models, np.hstack((*test_embedding, test_raw)))
    return {"feature_hybrid": feature_hybrid, "probability_fusion": fuse(test_neural, feature_hybrid, weight)}, {
        "network": network_config, "lightgbm": tree_config, "neural_weight": weight,
        "outer_train_cycles": len(outer_train), "inner_train_cycles": len(train),
        "validation_cycles": len(dev), "test_cycles": len(test),
    }


def draw_random_state(rng: np.random.Generator) -> int:
    return int(rng.integers(0, np.iinfo(np.int32).max - 1))


def has_all_classes(targets: np.ndarray) -> bool:
    return all(np.array_equal(np.unique(y), CLASSES) for y in targets.T)


def evaluate(y, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_precision": float(precision_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "macro_auc_ovr": float(roc_auc_score(y, probabilities, labels=CLASSES, average="macro", multi_class="ovr")),
    }


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_experiment(description: str, protocol: str, readout: str, split_folds: Callable) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("cycle_data.parquet"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--search", choices=("grid", "adopted"), default="grid")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, help="Use a recorded run seed to repeat the random draws.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Exercise both grids with a short training run.")
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.smoke else 10
    if args.repeats < 1 or args.threads < 1 or (args.seed is not None and args.seed < 0):
        parser.error("Use positive repeat and thread counts and a non-negative seed.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    run_seed = secrets.randbits(64) if args.seed is None else args.seed
    rng = np.random.default_rng(run_seed)
    data = load_cycles(args.data)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or Path("results") / f"{protocol}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", {
        "protocol": protocol, "main_readout": readout, "run_seed": run_seed, "device": device,
        "records": len(data.targets), "folds": 5, "repeats": args.repeats,
        "search": "smoke" if args.smoke else args.search, "threads": args.threads,
    })
    seen = set()
    repetition_metrics = []
    for repetition in range(1, args.repeats + 1):
        partition = split_folds(data, rng, seen)
        repeat_dir = output / f"repeat_{repetition:02d}"
        repeat_dir.mkdir()
        fold_ids = np.zeros(len(data.targets), dtype=int)
        oof = {
            name: np.full((2, len(data.targets), len(CLASSES)), np.nan)
            for name in ("feature_hybrid", "probability_fusion")
        }
        split_rows = []
        for fold, (outer_train, train, dev, test) in enumerate(partition, start=1):
            if fold_ids[test].any() or np.intersect1d(outer_train, test).size:
                raise RuntimeError("Outer-fold overlap")
            if np.intersect1d(train, dev).size or not np.array_equal(
                np.union1d(train, dev), np.sort(outer_train),
            ):
                raise RuntimeError("The inner split does not partition the outer training data")
            fold_ids[test] = fold
            fold_dir = repeat_dir / f"fold_{fold}"
            predictions, info = fit_fold(data, outer_train, train, dev, test, rng, args, device, fold_dir)
            write_json(fold_dir / "selected_configuration.json", info)
            for name, probabilities in predictions.items():
                oof[name][:, test] = probabilities
            for role, rows in (("training", train), ("validation", dev), ("test", test)):
                split_rows.extend((fold, role, cycle) for cycle in data.cycle_id[rows])
            print(f"{protocol}, repeat {repetition}/{args.repeats}, fold {fold}/5 complete", flush=True)
        if not fold_ids.all() or any(not np.isfinite(values).all() for values in oof.values()):
            raise RuntimeError("Incomplete out-of-fold predictions")
        pd.DataFrame(split_rows, columns=["fold", "role", "cycle_id"]).to_csv(repeat_dir / "splits.csv", index=False)
        prediction_columns = {"cycle_id": data.cycle_id, "fold": fold_ids}
        for i, horizon in enumerate(HORIZONS):
            prediction_columns[f"support_{horizon}"] = data.targets[:, i] + 1
            for name, probabilities in oof.items():
                p = probabilities[i]
                prediction_columns[f"{name}_{horizon}_prediction"] = p.argmax(axis=1) + 1
                for cls in CLASSES:
                    prediction_columns[f"{name}_{horizon}_p{cls + 1}"] = p[:, cls]
                repetition_metrics.append(dict(
                    repetition=repetition, output=name, horizon=horizon, **evaluate(data.targets[:, i], p),
                ))
        pd.DataFrame(prediction_columns).to_parquet(repeat_dir / "oof_predictions.parquet", index=False)
        pd.DataFrame(repetition_metrics).to_csv(output / "metrics_by_repeat.csv", index=False)
    metrics = pd.DataFrame(repetition_metrics)
    measures = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc_ovr"]
    summary = metrics.groupby(["output", "horizon"])[measures].agg(["mean", "std"])
    summary.columns = ["_".join(name) for name in summary.columns]
    summary.to_csv(output / "summary.csv")
    print(summary.loc[readout, ["macro_f1_mean", "macro_f1_std"]].to_string(), flush=True)
    print(f"Results: {output}", flush=True)
