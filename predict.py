"""
predict.py
Turns a state's stored weather history into a 5-class risk prediction
using the trained RATC-LSTM (checkpoints/ratc_lstm.pt, produced by
train.py). Falls back to a transparent rule-based scorer if no
checkpoint is present yet (e.g. fresh clone, before running train.py).

Returns attention weights alongside the prediction — this is the
explainability feature described in the report (attention timeline
visualised on the dashboard, showing which past days drove the
prediction).
"""

import os
import numpy as np
import torch

from model import RATCLSTM
from feature_engineering import (
    build_feature_sequence, hazard_intensity_series, SEQ_LEN, NUM_FEATURES,
)

RISK_LEVELS = ["No Risk", "Low", "Moderate", "High", "Critical"]
DISASTER_LABELS = {
    0: "None", 1: "Low-level anomaly", 2: "Possible flood/heat buildup",
    3: "Flood/Heatwave/Storm", 4: "Severe Flood/Heatwave/Storm",
}
CKPT_PATH = os.path.join("checkpoints", "ratc_lstm.pt")

_model = None
_norm_stats = None


def _load_model_if_available():
    global _model, _norm_stats
    if _model is not None or not os.path.exists(CKPT_PATH):
        return
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    model = RATCLSTM(num_features=ckpt["num_features"], num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _model = model
    _norm_stats = ckpt.get("norm_stats", {})
    print("[predict] Loaded trained RATC-LSTM checkpoint from", CKPT_PATH)


def _apply_normalization(feats: np.ndarray) -> np.ndarray:
    """Applies the exact same per-column min-max scaling used at training
    time (saved in the checkpoint). Without this, raw-scale inputs
    (e.g. temperature=28) are wildly out-of-distribution for a model
    trained on [0,1]-normalized inputs, producing meaningless
    overconfident predictions."""
    if not _norm_stats:
        return feats
    feats = feats.copy()
    for col_key, (col_min, col_max) in _norm_stats.items():
        col = int(col_key)
        if col_max > col_min:
            feats[:, col] = np.clip((feats[:, col] - col_min) / (col_max - col_min), 0, 1)
    return feats


def _rule_based_score(latest_weather: dict) -> dict:
    """Transparent heuristic fallback (used only if no checkpoint exists
    yet). Mirrors the same domain thresholds used to LABEL the synthetic
    training set in synthetic_data_gen.py, so behaviour is consistent
    between the two modes."""
    temp = latest_weather.get("temperature", 25)
    humidity = latest_weather.get("humidity", 50)
    wind = latest_weather.get("wind_speed", 5)
    rain = latest_weather.get("rainfall", 0)

    heat_score = np.clip((temp - 34) / 12, 0, 1)
    flood_score = np.clip((rain - 10) / 60, 0, 1) + 0.15 * np.clip((humidity - 70) / 30, 0, 1)
    wind_score = np.clip((wind - 12) / 20, 0, 1)

    severity = max(heat_score, flood_score, wind_score)
    class_idx = int(np.clip(severity * 4, 0, 4).round())
    probs = np.zeros(5)
    probs[class_idx] = 0.6 + 0.4 * severity
    probs = probs / probs.sum()

    disaster_type = "Flood" if flood_score >= max(heat_score, wind_score) else (
        "Heatwave" if heat_score >= wind_score else "Cyclone/Storm"
    )
    return {
        "risk_index": float(class_idx),
        "risk_level": RISK_LEVELS[class_idx],
        "disaster_type": disaster_type if class_idx > 0 else "None",
        "class_probs": probs.tolist(),
        "attention_weights": [],
        "model_source": "rule_based",
    }


def _ratc_lstm_score(history_rows) -> dict:
    feats, is_backfilled = build_feature_sequence(history_rows, seq_len=SEQ_LEN)
    hazard = hazard_intensity_series(feats)  # computed from RAW feats (hazard proxy uses physical units)
    feats_norm = _apply_normalization(feats)  # THEN normalize for the LSTM input

    x = torch.tensor(feats_norm, dtype=torch.float32).unsqueeze(0)  # (1, 30, 10)
    h = torch.tensor(hazard, dtype=torch.float32).unsqueeze(0)      # (1, 30)

    with torch.no_grad():
        logits, attn_weights = _model(x, h)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        attn = attn_weights.squeeze(0).numpy()

    class_idx = int(probs.argmax())
    # continuous risk index per report's formula: sum(i * p_i)
    risk_index = float(sum(i * p for i, p in enumerate(probs)))

    # dominant hazard type inferred from which raw feature spiked most
    # on the day attention weighted most heavily
    top_day = int(np.argmax(attn))
    day_feats = feats[top_day]
    rain, temp, wind = day_feats[0], day_feats[3], day_feats[8]
    if class_idx == 0:
        disaster_type = "None"
    elif rain >= temp / 2 and rain >= wind:
        disaster_type = "Flood"
    elif temp >= wind:
        disaster_type = "Heatwave"
    else:
        disaster_type = "Cyclone/Storm"

    return {
        "risk_index": risk_index,
        "risk_level": RISK_LEVELS[class_idx],
        "disaster_type": disaster_type,
        "class_probs": probs.tolist(),
        "attention_weights": attn.tolist(),
        "model_source": "ratc_lstm",
        "is_backfilled_sequence": is_backfilled,
    }


def predict_risk(history_rows, latest_weather: dict) -> dict:
    """
    history_rows: ordered list (oldest->newest) of WeatherHistory rows
                  for one state (at least 1 needed; ideally 30+).
    latest_weather: dict from data_fetch.fetch_weather() for the most
                     recent reading (used by the rule-based fallback and
                     for display fields).
    """
    _load_model_if_available()

    if _model is not None:
        result = _ratc_lstm_score(history_rows)
    else:
        result = _rule_based_score(latest_weather)

    result["risk_score"] = round(result["risk_index"] / 4 * 100, 1)  # 0-100 display scale
    result.update(
        {
            "temperature": latest_weather.get("temperature"),
            "humidity": latest_weather.get("humidity"),
            "wind_speed": latest_weather.get("wind_speed"),
            "rainfall": latest_weather.get("rainfall"),
        }
    )
    return result
