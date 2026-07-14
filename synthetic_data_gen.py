"""
synthetic_data_gen.py

HONESTY NOTE (state this in your report/viva):
This project does not have access to NASA GFMS or ERA5 historical
archives (they require institutional/CDS API access and multi-GB
downloads that are out of scope for this deployment), and there is no
labelled 2015-2023 real disaster-event dataset available either. To
still be able to train and run a genuine ablation study, this script
GENERATES a synthetic-but-physically-motivated dataset: sequences with
embedded rainfall-accumulation / heatwave / windstorm precursor patterns
are synthesised, and a rule-based labelling function (grounded in the
same domain logic used in predict.py's fallback scorer) assigns one of
5 risk classes to each sequence. This lets train.py demonstrate the full
pipeline (temporal split, class-weighted loss, early stopping, ablation
comparison) end to end.

Replace generate_dataset() with real NASA GFMS + ERA5 + IMD historical
data before claiming the accuracy numbers in your final report as real
results — with this synthetic generator, the numbers show that the
RATC-LSTM training pipeline and architecture work correctly, not a
real-world validated accuracy.
"""

import numpy as np

from feature_engineering import NUM_FEATURES, SEQ_LEN, hazard_intensity_series

RISK_LEVELS = ["No Risk", "Low", "Moderate", "High", "Critical"]


def _label_sequence(feature_seq):
    """Rule-based ground-truth labeller (5-class), grounded in the same
    domain thresholds as predict.py's fallback scorer, but applied to the
    FULL engineered feature sequence rather than a single reading."""
    f1 = feature_seq[:, 0]  # daily rainfall
    f3 = feature_seq[:, 2]  # 30-day rainfall avg
    f4 = feature_seq[:, 3]  # temperature
    f6 = feature_seq[:, 5]  # soil moisture proxy
    f8 = feature_seq[:, 7]  # flood flag proxy
    f9 = feature_seq[:, 8]  # wind speed

    max_rain3 = np.max(np.convolve(f1, np.ones(3), mode="valid")) if len(f1) >= 3 else np.sum(f1)
    max_temp = np.max(f4)
    max_wind = np.max(f9)
    max_soil = np.max(f6)
    flood_days = np.sum(f8)

    flood_score = 0.65 * min(1, max_rain3 / 130) + 0.1 * max_soil + 0.25 * min(1, flood_days / 5)
    heat_score = max(0, (max_temp - 34) / 12)
    wind_score = max(0, (max_wind - 12) / 20)

    severity = max(flood_score, heat_score, wind_score)
    severity += 0.05 * np.mean(f3) / 40  # sustained wetness nudges severity up slightly

    if severity < 0.12:
        return 0  # No Risk
    elif severity < 0.30:
        return 1  # Low
    elif severity < 0.50:
        return 2  # Moderate
    elif severity < 0.70:
        return 3  # High
    else:
        return 4  # Critical


def _generate_one_sequence(rng, seq_len=SEQ_LEN, scenario=None):
    """Synthesise one 30-day weather sequence, optionally embedding a
    disaster-precursor pattern (flood buildup / heatwave / windstorm)."""
    base_temp = rng.uniform(20, 34)
    base_hum = rng.uniform(40, 75)
    base_wind = rng.uniform(3, 10)
    base_rain = rng.gamma(0.8, 1.3, size=seq_len)  # mostly light, occasional bursts

    temps = base_temp + rng.normal(0, 2, seq_len)
    hums = np.clip(base_hum + rng.normal(0, 8, seq_len), 10, 100)
    winds = np.clip(base_wind + rng.normal(0, 2, seq_len), 0, None)
    rains = np.clip(base_rain, 0, None)

    scenario = scenario or rng.choice(
        ["none", "flood_buildup", "heatwave", "windstorm"], p=[0.55, 0.2, 0.15, 0.10]
    )

    if scenario == "flood_buildup":
        start = rng.integers(seq_len - 10, seq_len - 3)
        rains[start:] += rng.uniform(15, 40, size=seq_len - start)
        hums[start:] = np.clip(hums[start:] + rng.uniform(10, 20), 0, 100)
    elif scenario == "heatwave":
        start = rng.integers(seq_len - 8, seq_len - 2)
        temps[start:] += rng.uniform(6, 12)
        hums[start:] = np.clip(hums[start:] - rng.uniform(10, 25), 5, 100)
    elif scenario == "windstorm":
        start = rng.integers(seq_len - 5, seq_len - 1)
        winds[start:] += rng.uniform(12, 25)
        rains[start:] += rng.uniform(5, 20, size=seq_len - start)

    class HistRow:
        def __init__(self, t, h, w, r):
            self.temperature, self.humidity, self.wind_speed, self.rainfall = t, h, w, r

    return [HistRow(t, h, w, r) for t, h, w, r in zip(temps, hums, winds, rains)]


def generate_dataset(n_samples=6000, seed=42):
    """Returns per-split X (n, 30, 10), hazard (n, 30), y (n,) — a
    temporal split mimicking the report's 2015-2021 / 2022 / 2023
    methodology (here: sequential chunks standing in for train/val/test years)."""
    from feature_engineering import build_feature_sequence

    rng = np.random.default_rng(seed)
    X, H, y = [], [], []

    for _ in range(n_samples):
        rows = _generate_one_sequence(rng)
        feats, _ = build_feature_sequence(rows, seq_len=SEQ_LEN)
        hazard = hazard_intensity_series(feats)
        label = _label_sequence(feats)
        X.append(feats)
        H.append(hazard)
        y.append(label)

    X = np.array(X, dtype=np.float32)
    H = np.array(H, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    # normalize continuous features (per-column min-max); hazard/flags already in [0,1]
    norm_cols = [0, 1, 2, 3, 4, 8, 9]
    norm_stats = {}
    for col in norm_cols:
        col_min, col_max = float(X[:, :, col].min()), float(X[:, :, col].max())
        norm_stats[col] = (col_min, col_max)
        if col_max > col_min:
            X[:, :, col] = (X[:, :, col] - col_min) / (col_max - col_min)

    # temporal-style split: first 70% "train" (2015-2021 analogue),
    # next 15% "val" (2022 analogue), last 15% "test" (2023 analogue)
    n = len(X)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    splits = {
        "train": (X[:train_end], H[:train_end], y[:train_end]),
        "val": (X[train_end:val_end], H[train_end:val_end], y[train_end:val_end]),
        "test": (X[val_end:], H[val_end:], y[val_end:]),
    }
    return splits, norm_stats


def print_dataset_stats(splits: dict):
    """
    Prints a formatted table of class distributions per split.
    Include this output in Chapter 5 (Dataset Description) of the report.
    """
    print("\n" + "="*70)
    print("SYNTHETIC DATASET STATISTICS")
    print("(physically-motivated patterns; see docstring for honesty note)")
    print("="*70)
    col_w = 12
    header = f"{'Split':<10}" + "".join(f"{lvl:^{col_w}}" for lvl in RISK_LEVELS) + f"{'Total':>8}"
    print(header)
    print("-" * len(header))
    for split_name, (X, H, y) in splits.items():
        counts = np.bincount(y, minlength=5)
        pcts = counts / counts.sum() * 100
        row = f"{split_name:<10}"
        for c, p in zip(counts, pcts):
            row += f"{c:>5} ({p:.0f}%)".center(col_w)
        row += f"{counts.sum():>8}"
        print(row)
    print("="*70)
    print("All splits use the same class-weighted loss — balanced by sklearn.")
    print("Temporal split: 70%% train / 15%% val / 15%% test (mimics train/2022/2023).")
    print()


if __name__ == "__main__":
    splits, norm_stats = generate_dataset(n_samples=6000)
    print_dataset_stats(splits)
    for name, (X, H, y) in splits.items():
        print(f"{name}: X={X.shape}  H={H.shape}  y={y.shape}")
    print("\nnorm_stats (feature column min-max):")
    for col, (cmin, cmax) in norm_stats.items():
        print(f"  col {col}: [{cmin:.4f}, {cmax:.4f}]")
