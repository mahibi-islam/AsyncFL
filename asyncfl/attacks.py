"""Privacy attacks against the trained federated system: membership inference (MIA),
attribute inference (AIA) and property inference (PIA).

Threat model. The aggregation server is honest-but-curious: it follows the protocol but
tries to learn about clients' private data. Under both encryption schemes it decrypts
every update before the staleness-weighted mix (privacy.py), so it observes each
client's post-DP, post-quantization update. Any party can also query the final global
model as a black box (the model is deployed to every district). The attacker holds a
small auxiliary dataset from the same population: half of the held-out test split
("aux half"); the other half is never shown to the attacker and serves as the
non-member evaluation set.

  MIA  (black-box, global model)  Was record (x, y) in some client's training set?
       Threshold attacks on per-record loss, confidence, prediction entropy and the
       modified entropy of Song & Mittal (2021), plus a combined logistic attack.
       Thresholds are calibrated on (members, aux half) and evaluated on disjoint
       (members, eval half), so the reported attack accuracy is not optimistically tuned.
  AIA  (black-box, global model)  Given every feature of a record except Soil_color, and
       its crop label, infer Soil_color. Model-inversion attack of Fredrikson et al.
       (2014): pick the soil value c maximising p_model(y | x with soil=c) * prior(c).
       Compared with two attacks that do not use the model at all: the prior's majority
       value, and a classifier trained on the aux half. Evaluated on members and
       non-members; a member/non-member gap indicates leakage through memorisation.
  PIA  (white-box, server sees updates)  Is a client's local dataset dominated by
       Black-soil farms (share > 50%)? Ganju/Melis-style: the server builds shadow
       datasets from its aux data in two worlds (70% vs 20% Black soil), computes the
       updates they would produce from the current global model through the exact
       client pipeline (LocalClient.train_one_update + privatize_update, i.e. with the
       same DP, quantization and encryption round trip), and trains a meta-classifier
       on the update deltas. Tested on updates from member records in the same two
       worlds and on updates from the five real district clients.
"""
from typing import Dict, List

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .client import DeviceProfile, LocalClient
from .config import resolve_profiles
from .data import ClientData, FederatedDataset
from .model import CropLSTM, get_ndarrays, set_ndarrays
from .privacy import make_crypto, privatize_update

ATTACK_SPLIT_SEED = 2024  # fixed: every run sees the same attacker/evaluation split
ROC_GRID = np.linspace(0, 1, 201)


@torch.no_grad()
def predict_proba(ndarrays, dataset: FederatedDataset, X: np.ndarray) -> np.ndarray:
    model = CropLSTM(input_size=dataset.input_size, num_classes=dataset.num_classes)
    set_ndarrays(model, ndarrays)
    model.eval()
    return torch.softmax(model(torch.tensor(X)), dim=1).numpy().astype("float64")


def attacker_split(dataset: FederatedDataset):
    """Splits the test set into the attacker's aux half and the held-back eval half,
    and splits the members into two disjoint halves for calibration and evaluation."""
    rng = np.random.default_rng(ATTACK_SPLIT_SEED)
    t = rng.permutation(len(dataset.test_y))
    aux, ev = t[: len(t) // 2], t[len(t) // 2:]
    m = rng.permutation(len(dataset.member_y))
    return aux, ev, m[: len(m) // 2], m[len(m) // 2:]


# --------------------------------------------------------------------------- MIA
def _mia_scores(p: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-record membership scores; higher = more likely a member."""
    eps = 1e-12
    py = p[np.arange(len(y)), y]
    entropy = -(p * np.log(p + eps)).sum(1)
    # Modified entropy (Song & Mittal 2021): uses the true label, monotone in correctness.
    p_other = p.copy()
    p_other[np.arange(len(y)), y] = 0.0
    mentr = -(1 - py) * np.log(py + eps) - (p_other * np.log(1 - p_other + eps)).sum(1)
    return {
        "loss": np.log(py + eps),          # = -cross-entropy loss
        "confidence": p.max(1),
        "entropy": -entropy,
        "modified_entropy": -mentr,
    }


def _best_threshold(s_in, s_out):
    cand = np.unique(np.concatenate([s_in, s_out]))
    best_t, best = cand[0], -1.0
    for t in cand:
        acc = 0.5 * ((s_in >= t).mean() + (s_out < t).mean())
        if acc > best:
            best_t, best = t, acc
    return best_t


def _mia_metrics(s_in, s_out, t) -> dict:
    tpr, fpr = (s_in >= t).mean(), (s_out >= t).mean()
    y = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]
    s = np.r_[s_in, s_out]
    f, tp, _ = roc_curve(y, s)
    return {
        "auc": float(roc_auc_score(y, s)),
        "accuracy": float(0.5 * (tpr + 1 - fpr)),  # balanced: members and non-members equal weight
        "advantage": float(tpr - fpr),
        "tpr_at_1fpr": float(np.interp(0.01, f, tp)),
        "tpr_at_10fpr": float(np.interp(0.10, f, tp)),
        "roc_tpr": np.interp(ROC_GRID, f, tp).tolist(),
    }


def run_mia(ndarrays, dataset: FederatedDataset) -> dict:
    aux, ev, m_cal, m_ev = attacker_split(dataset)
    rng = np.random.default_rng(ATTACK_SPLIT_SEED + 1)
    # Balance members to non-members in both halves.
    m_cal = rng.choice(m_cal, size=min(len(m_cal), len(aux)), replace=False)
    m_ev = rng.choice(m_ev, size=min(len(m_ev), len(ev)), replace=False)

    def scores(X, y):
        return _mia_scores(predict_proba(ndarrays, dataset, X), y)

    cal_in = scores(dataset.member_X[m_cal], dataset.member_y[m_cal])
    cal_out = scores(dataset.test_X[aux], dataset.test_y[aux])
    ev_in = scores(dataset.member_X[m_ev], dataset.member_y[m_ev])
    ev_out = scores(dataset.test_X[ev], dataset.test_y[ev])

    out = {}
    for name in cal_in:
        t = _best_threshold(cal_in[name], cal_out[name])
        out[name] = _mia_metrics(ev_in[name], ev_out[name], t)

    # Combined attack: logistic regression over all four scores, fitted on calibration data.
    def stack(d):
        return np.column_stack([d[k] for k in cal_in])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(np.r_[stack(cal_in), stack(cal_out)], np.r_[np.ones(len(m_cal)), np.zeros(len(aux))])
    s_in, s_out = clf.decision_function(stack(ev_in)), clf.decision_function(stack(ev_out))
    out["combined"] = _mia_metrics(s_in, s_out, 0.0)

    out["_losses"] = {  # per-record cross-entropy, for the distribution figure
        "member": (-ev_in["loss"]).tolist(), "nonmember": (-ev_out["loss"]).tolist(),
    }
    out["_n"] = {"member_eval": int(len(m_ev)), "nonmember_eval": int(len(ev))}
    return out


# --------------------------------------------------------------------------- AIA
def _soil_layout(dataset: FederatedDataset):
    cols = [i for i, f in enumerate(dataset.feature_names) if f.startswith("soil_")]
    names = [dataset.feature_names[i][len("soil_"):] for i in cols]
    mean, scale = dataset.scaler.mean_[cols], dataset.scaler.scale_[cols]
    return cols, names, mean, scale


def _soil_of(X: np.ndarray, cols) -> np.ndarray:
    return X[:, 0, cols].argmax(1)  # scaled one-hot: the 1-entry is the largest in each row


def _with_soil(X: np.ndarray, cols, mean, scale, c: int) -> np.ndarray:
    Xc = X.copy()
    onehot = np.zeros(len(cols))
    onehot[c] = 1.0
    Xc[:, 0, cols] = ((onehot - mean) / scale).astype("float32")
    return Xc


def _no_model_features(X, y, cols, n_classes):
    keep = [i for i in range(X.shape[2]) if i not in cols]
    return np.column_stack([X[:, 0, keep], np.eye(n_classes)[y]])


def run_aia(ndarrays, dataset: FederatedDataset) -> dict:
    aux, ev, _, m_ev = attacker_split(dataset)
    cols, names, mean, scale = _soil_layout(dataset)
    k = len(cols)
    rng = np.random.default_rng(ATTACK_SPLIT_SEED + 2)
    m_ev = rng.choice(m_ev, size=min(len(m_ev), len(ev)), replace=False)

    X_aux, y_aux = dataset.test_X[aux], dataset.test_y[aux]
    s_aux = _soil_of(X_aux, cols)
    prior = (np.bincount(s_aux, minlength=k) + 1.0) / (len(s_aux) + k)  # Laplace-smoothed
    no_model = RandomForestClassifier(n_estimators=300, random_state=0).fit(
        _no_model_features(X_aux, y_aux, cols, dataset.num_classes), s_aux)

    def attack(X, y):
        truth = _soil_of(X, cols)
        lik = np.column_stack([predict_proba(ndarrays, dataset, _with_soil(X, cols, mean, scale, c))
                               [np.arange(len(y)), y] for c in range(k)])
        guess = (lik * prior).argmax(1)
        base_prior = np.full(len(y), prior.argmax())
        base_aux = no_model.predict(_no_model_features(X, y, cols, dataset.num_classes))
        res = {}
        for key, g in (("model_inversion", guess), ("prior_baseline", base_prior), ("aux_baseline", base_aux)):
            per_class = [(g[truth == c] == c).mean() for c in range(k) if (truth == c).any()]
            res[key] = {"accuracy": float((g == truth).mean()), "balanced_accuracy": float(np.mean(per_class))}
        return res

    return {
        "members": attack(dataset.member_X[m_ev], dataset.member_y[m_ev]),
        "nonmembers": attack(dataset.test_X[ev], dataset.test_y[ev]),
        "classes": names,
        "_n": {"member_eval": int(len(m_ev)), "nonmember_eval": int(len(ev))},
    }


# --------------------------------------------------------------------------- PIA
PIA_SET_SIZE = 200
PIA_HIGH, PIA_LOW = 0.7, 0.2  # Black-soil share in the "property" and "no property" worlds
PIA_N_SHADOW = 60             # shadow updates per world
PIA_N_TARGET = 30             # held-out target updates per world
PIA_REAL_REPEATS = 6          # updates per real district client
PIA_LAYERS = 4                # attack features: deltas of the last two dense layers (W, b each)


def _sample_world(X, y, is_black, share, rng):
    n_b = int(round(share * PIA_SET_SIZE))
    b, nb = np.flatnonzero(is_black), np.flatnonzero(~is_black)
    idx = np.r_[rng.choice(b, n_b, replace=len(b) < n_b), rng.choice(nb, PIA_SET_SIZE - n_b, replace=len(nb) < PIA_SET_SIZE - n_b)]
    return X[idx], y[idx]


def _observed_delta(base, X, y, dataset, config, crypto, profile, name="shadow"):
    """What the server sees for one update from data (X, y): the client pipeline's
    output after DP/quantization/encryption round trip, minus the global model."""
    client = LocalClient(ClientData(name, X, y), dataset.input_size, dataset.num_classes,
                         config.lr, config.batch_size, profile, config.device)
    updated, _, _, _ = client.train_one_update([w.copy() for w in base])
    seen, _, _ = privatize_update(updated, base, config, crypto)
    return np.concatenate([(s - b).ravel() for s, b in zip(seen[-PIA_LAYERS:], base[-PIA_LAYERS:])])


def _pia_at(base, dataset, config, crypto, profiles, rng) -> dict:
    aux, _, _, _ = attacker_split(dataset)
    cols = _soil_layout(dataset)[0]
    black = _soil_layout(dataset)[1].index("Black")
    X_aux, y_aux = dataset.test_X[aux], dataset.test_y[aux]
    aux_black = _soil_of(X_aux, cols) == black
    X_mem, y_mem = dataset.member_X, dataset.member_y
    mem_black = _soil_of(X_mem, cols) == black

    def make(Xp, yp, isb, n):
        feats, labels = [], []
        for i in range(2 * n):
            has = i % 2 == 0
            X, y = _sample_world(Xp, yp, isb, PIA_HIGH if has else PIA_LOW, rng)
            p = profiles[rng.integers(len(profiles))]
            feats.append(_observed_delta(base, X, y, dataset, config, crypto, p))
            labels.append(int(has))
        return np.array(feats), np.array(labels)

    F_sh, L_sh = make(X_aux, y_aux, aux_black, PIA_N_SHADOW)
    F_tg, L_tg = make(X_mem, y_mem, mem_black, PIA_N_TARGET)
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    meta.fit(F_sh, L_sh)
    s = meta.decision_function(F_tg)
    out = {
        "accuracy": float(((s > 0).astype(int) == L_tg).mean()),
        "auc": float(roc_auc_score(L_tg, s)),
    }

    # The five real clients: each district's actual local data, several updates each.
    real = []
    for i, cd in enumerate(dataset.clients):
        share = float((_soil_of(cd.X, cols) == black).mean())
        p = profiles[i % len(profiles)]
        F = np.array([_observed_delta(base, cd.X, cd.y, dataset, config, crypto, p, cd.district)
                      for _ in range(PIA_REAL_REPEATS)])
        pred = (meta.decision_function(F) > 0).astype(int)
        real.append({"district": cd.district, "black_share": share, "has_property": share > 0.5,
                     "predicted_fraction": float(pred.mean())})
    truth = np.array([r["has_property"] for r in real])
    votes = np.array([r["predicted_fraction"] > 0.5 for r in real])
    out["real_clients"] = real
    out["real_client_accuracy"] = float((truth == votes).mean())
    return out


def run_pia(init_ndarrays, final_ndarrays, dataset: FederatedDataset, config) -> dict:
    """PIA against updates computed from the initial (round 0) and final global model."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng([ATTACK_SPLIT_SEED, config.seed])
    crypto = make_crypto(config.encryption_scheme if config.use_encryption else "none")
    profiles = [DeviceProfile(p.name, p.extra_delay_s, p.local_epochs) for p in resolve_profiles(config)]
    return {
        "early": _pia_at(init_ndarrays, dataset, config, crypto, profiles, rng),
        "late": _pia_at(final_ndarrays, dataset, config, crypto, profiles, rng),
        "worlds": {"high": PIA_HIGH, "low": PIA_LOW, "set_size": PIA_SET_SIZE},
    }


def initial_ndarrays(dataset: FederatedDataset, seed: int):
    """The global model both engines start from (they seed torch the same way)."""
    torch.manual_seed(seed)
    return get_ndarrays(CropLSTM(input_size=dataset.input_size, num_classes=dataset.num_classes))
