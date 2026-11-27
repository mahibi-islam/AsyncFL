"""Data pipeline: loads the Western-Maharashtra crop & fertilizer dataset, partitions it
by district (each district = one FL client, giving a natural non-IID split), corrects
crop-class imbalance within each district via SMOTE, standardizes each client's local
dataset size via random oversampling/undersampling (report §4.1.1: "fixed partitions of
N = 1000 samples per client"), and reshapes tabular rows into the (N, T=1, F) 3D tensors
the LSTM architecture expects (single timestep — the dataset has no explicit temporal
sequence per row).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

NUMERIC_COLS = ["Nitrogen", "Phosphorus", "Potassium", "pH", "Rainfall", "Temperature"]
CATEGORICAL_COL = "Soil_color"
DISTRICT_COL = "District_Name"
TARGET_COL = "Crop"


@dataclass
class ClientData:
    district: str
    X: np.ndarray  # (N, 1, F)
    y: np.ndarray  # (N,)
    divergence: float = 0.0  # total-variation distance: this district's RAW (pre-SMOTE)
    # crop-label distribution vs. the global training-set label distribution. Quantifies
    # non-IID severity per client — used by the divergence-aware staleness weighting
    # (async_engine.py) to additionally down-weight updates from atypical districts,
    # independent of staleness.


@dataclass
class FederatedDataset:
    clients: List[ClientData]
    test_X: np.ndarray
    test_y: np.ndarray
    probe_X: np.ndarray  # server-held probe set for e-wealth payoff evaluation (ewealth.py) —
    probe_y: np.ndarray  # disjoint from both test_X/test_y and every client's local data.
    input_size: int
    num_classes: int
    class_names: List[str]
    feature_names: List[str]
    # Membership ground truth for the privacy-attack study (attacks.py): the original
    # (pre-SMOTE, scaled) training rows that actually survive into some client's final
    # local set, with the owning client's index. Rows dropped by the size-standardization
    # subsample are excluded, since no model ever trained on them.
    member_X: Optional[np.ndarray] = None  # (M, 1, F)
    member_y: Optional[np.ndarray] = None
    member_client: Optional[np.ndarray] = None
    scaler: Optional[StandardScaler] = None


def _build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    num_frame = df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    num_frame = num_frame.fillna(num_frame.median())
    cat_frame = pd.get_dummies(df[CATEGORICAL_COL].astype(str).str.strip(), prefix="soil", dtype="float32")
    feature_frame = pd.concat([num_frame, cat_frame], axis=1)
    return feature_frame, feature_frame.columns.tolist()


def _reshape(X: np.ndarray) -> np.ndarray:
    return X[:, None, :].astype("float32")


def load_federated_dataset(
    csv_path: str,
    samples_per_client: int = 1000,
    test_size: float = 0.2,
    seed: int = 42,
    probe_size: int = 150,
) -> FederatedDataset:
    df = pd.read_csv(Path(csv_path))
    df = df.dropna(subset=[TARGET_COL, DISTRICT_COL])

    feature_frame, feature_names = _build_features(df)
    X_all = feature_frame.to_numpy(dtype="float32")

    label_enc = LabelEncoder()
    y_all = label_enc.fit_transform(df[TARGET_COL].astype(str).str.strip()).astype("int64")

    districts = df[DISTRICT_COL].astype(str).str.strip().to_numpy()
    idx = np.arange(len(df))

    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y_all
    )

    # Carve a server-side probe set out of the training portion, disjoint from every
    # client's local data AND from test_idx — needed so the e-wealth payoff signal
    # (ewealth.py) is evaluated on data no client trained on, and so probing never
    # contaminates the final held-out test metrics. Falls back to an unstratified split
    # if probe_size is too small relative to the number of classes to stratify.
    try:
        train_idx, probe_idx = train_test_split(
            train_idx, test_size=probe_size, random_state=seed, stratify=y_all[train_idx]
        )
    except ValueError:
        train_idx, probe_idx = train_test_split(train_idx, test_size=probe_size, random_state=seed)

    scaler = StandardScaler().fit(X_all[train_idx])
    X_scaled = scaler.transform(X_all).astype("float32")

    test_X = _reshape(X_scaled[test_idx])
    test_y = y_all[test_idx]
    probe_X = _reshape(X_scaled[probe_idx])
    probe_y = y_all[probe_idx]

    num_classes = int(y_all.max() + 1)
    global_freq = np.bincount(y_all[train_idx], minlength=num_classes).astype("float64")
    global_freq /= global_freq.sum()

    rng = np.random.default_rng(seed)
    clients: List[ClientData] = []
    member_parts = []
    for district in sorted(set(districts[train_idx])):
        mask = (districts[train_idx] == district)
        local_idx = train_idx[mask]
        X_local, y_local = X_scaled[local_idx], y_all[local_idx]
        raw_X, raw_y = X_local, y_local

        # Divergence-aware weighting (novel contribution, §4.2.3 extension): total-variation
        # distance between this district's RAW label distribution and the global one, computed
        # BEFORE SMOTE rebalances it — SMOTE equalizes classes *within* a district, which would
        # hide exactly the cross-district skew this measure is meant to capture.
        local_freq = np.bincount(y_local, minlength=num_classes).astype("float64")
        local_freq /= local_freq.sum()
        divergence = float(0.5 * np.abs(local_freq - global_freq).sum())

        # Balance classes within the district first, via SMOTE (synthetic minority
        # oversampling — interpolates new samples between nearby minority-class points,
        # rather than duplicating existing rows).
        class_counts = np.bincount(y_local, minlength=y_all.max() + 1)
        if (class_counts[y_local].min() if len(y_local) else 0) > 0 and len(np.unique(y_local)) > 1:
            min_class_count = class_counts[np.unique(y_local)].min()
            if min_class_count >= 2:
                # SMOTE needs at least k_neighbors+1 samples in the smallest class;
                # shrink k for districts with very rare crops instead of crashing.
                k_neighbors = min(5, min_class_count - 1)
                smote = SMOTE(random_state=seed, k_neighbors=k_neighbors)
                X_local, y_local = smote.fit_resample(X_local, y_local)
            else:
                # A class with a single sample can't be interpolated by SMOTE at all;
                # fall back to plain duplication for just this district.
                ros = RandomOverSampler(random_state=seed)
                X_local, y_local = ros.fit_resample(X_local, y_local)

        # Standardize every client's local dataset size to samples_per_client (report §4.1.1).
        n_local = len(y_local)
        if n_local == 0:
            continue
        if n_local < samples_per_client:
            extra_idx = rng.integers(0, n_local, size=samples_per_client - n_local)
            X_local = np.concatenate([X_local, X_local[extra_idx]], axis=0)
            y_local = np.concatenate([y_local, y_local[extra_idx]], axis=0)
        elif n_local > samples_per_client:
            keep_idx = rng.choice(n_local, size=samples_per_client, replace=False)
            X_local, y_local = X_local[keep_idx], y_local[keep_idx]

        kept = {row.tobytes() for row in X_local}
        is_member = np.array([row.tobytes() in kept for row in raw_X], dtype=bool)
        member_parts.append((raw_X[is_member], raw_y[is_member], len(clients)))

        perm = rng.permutation(len(y_local))
        clients.append(ClientData(
            district=district, X=_reshape(X_local[perm]), y=y_local[perm], divergence=divergence,
        ))

    return FederatedDataset(
        clients=clients,
        test_X=test_X,
        test_y=test_y,
        probe_X=probe_X,
        probe_y=probe_y,
        input_size=X_scaled.shape[1],
        num_classes=int(y_all.max() + 1),
        class_names=label_enc.classes_.tolist(),
        feature_names=feature_names,
        member_X=_reshape(np.concatenate([m[0] for m in member_parts])),
        member_y=np.concatenate([m[1] for m in member_parts]),
        member_client=np.concatenate([np.full(len(m[1]), m[2]) for m in member_parts]),
        scaler=scaler,
    )
