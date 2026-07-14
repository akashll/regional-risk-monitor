# Regional Risk Monitor — Web Version (RATC-LSTM)

Final-year project: a Risk-Aware Temporally Constrained Attention LSTM
(RATC-LSTM) predicts 5-class disaster risk (No Risk/Low/Moderate/High/
Critical) for all Indian states, served as a Flask web app with login,
an all-India risk heatmap, and an explainable attention timeline.

## ⚠️ Read this before your viva — data-source honesty

Your report (Chapters 4–7) describes training on **NASA GFMS +
ERA5 + OpenWeatherMap**, 2015–2023, with 2.1M real labelled samples and
91.3% accuracy. **This codebase does not have that.** Be upfront about
this distinction in your viva:

| What the report describes | What this codebase actually does |
|---|---|
| NASA GFMS satellite flood data | Not integrated — no institutional API access. `feature_engineering.py` uses a **rule-based proxy** (rainfall-threshold flood flag) instead of a real satellite flood mask. |
| ERA5 reanalysis (soil moisture, NDVI) | Not integrated. Soil moisture is a **proxy** derived from humidity+rainfall; NDVI anomaly is a placeholder (0) — no vegetation data source is wired in. |
| 2015–2023 real historical labelled dataset | Doesn't exist for this project. `synthetic_data_gen.py` **generates a synthetic dataset** with physically-motivated rainfall/heatwave/windstorm patterns and rule-based labels, purely so the training pipeline and ablation study can run end-to-end. |
| 91.3% accuracy, 89% Critical recall | Those are the *report template's* numbers, not this codebase's. This codebase's own (honest, reproducible) ablation results are in `results/multiseed/summary.csv` — see below. |

**What IS real:** the RATC-LSTM architecture, the training pipeline, the
web app (login/dashboard/alerts/heatmap), live OpenWeatherMap
integration, and the ablation study comparing three architectures on
the same synthetic dataset. Present it as: *"the system, pipeline, and
proposed algorithm are fully implemented and validated end-to-end; the
specific accuracy numbers are from a synthetic dataset because
institutional satellite/reanalysis data access was out of scope — real
GFMS/ERA5 integration is listed as immediate future work."*

## The RATC-LSTM contribution (addresses "limited novelty" feedback)

Standard attention (used in most LSTM+Attention disaster papers) scores
each day only from the LSTM's learned hidden state:
e_t = v^T tanh(W h_t + b)
**RATC-LSTM** (`model.py`, class `RATCAttention`) adds two domain-driven
terms before the softmax:
e_t = v^T tanh(W h_t + b)      <- standard learned term
+ alpha * hazard_t        <- risk-aware term (rainfall/soil/flood-flag signal)
+ beta  * recency_t       <- temporal-constraint term (recent days weighted higher)
`alpha`, `beta` are **learnable gates** — the network decides how much to
trust the domain terms vs. the pure data-driven term. `recency_t = exp(-gamma*(T-1-t))`
with `gamma` also learnable (via softplus, kept positive). This embeds
hydrological domain knowledge directly into the attention computation,
not just as an extra input feature — see `model.py`'s docstring for the
full justification, which maps directly onto your teacher's 5 suggested
novelty strategies (domain-aware attention, interpretability
constraints, and ablation-based validation).

## Ablation study (Chapter 7 material)

`train.py` trains and evaluates **three** architectures on the identical
synthetic dataset/split. A single-seed run can be misleading (small
dataset, high run-to-run variance), so the reported comparison below
uses `ablation_multiseed.py` across 5 seeds (42, 123, 256, 789, 999),
mean ± std:

| Model | Accuracy | Macro-F1 | Critical Recall |
|---|---|---|---|
| Plain LSTM (no attention) | 0.780 ± 0.060 | 0.668 ± 0.068 | 0.778 ± 0.167 |
| LSTM + standard attention (baseline) | **0.816 ± 0.012** | **0.719 ± 0.014** | **0.881 ± 0.031** |
| RATC-LSTM (proposed) | 0.808 ± 0.017 | 0.699 ± 0.010 | 0.857 ± 0.032 |

(regenerate anytime with `python ablation_multiseed.py --seeds 5`)

**Honest reading of this result:** across 5 seeds, the standard
attention baseline slightly outperformed RATC-LSTM on every headline
metric on this synthetic dataset. RATC-LSTM is more stable than the
plain-LSTM baseline (much lower std) but not more accurate than
standard attention.

Our working hypothesis: the domain-hazard and recency signals that
RATC-LSTM's attention injects are largely redundant with information
the hand-engineered features already give the model directly (F6 soil
moisture proxy, F8 flood-flag proxy, F10 SPI proxy — see
`feature_engineering.py`). When domain knowledge is already present as
explicit input features, adding a second domain-aware pathway inside
attention may not add much extra signal, especially on a small
(3,000-sequence) synthetic dataset where a standard attention mechanism
can already fit the available structure.

We are not presenting this as a clean win for the proposed
architecture. The genuinely useful contribution demonstrated here is:
(1) a full, reproducible three-way ablation methodology, and (2) the
interpretability the learnable α/β/γ gates provide — see
`results/ratc_lstm_gate_evolution.png`, which shows the model's learned
weighting of the hazard term (α), the recency term (β), and the
recency-decay rate (γ) over training. Testing whether RATC-LSTM's
architecture provides a genuine accuracy edge requires real,
independent domain signals (NASA GFMS satellite flood data, ERA5 soil
moisture / NDVI) that are not already baked into the engineered
features — this is listed as immediate future work below.

## Workflow
User → /login or /signup (auth.py) → session created
→ /dashboard (all-India heatmap + attention explainability panel)
→ background scheduler (scheduler.py) every 15 min, for every state:
data_fetch.py         → OpenWeather reading (mock fallback if no API key)
WeatherHistory table  → reading appended (builds a real rolling window over time)
feature_engineering.py → 10-feature vector + hazard-intensity signal
predict.py             → RATC-LSTM inference (or rule-based fallback pre-training)
alert.py                → fires alert if P(High)>0.50 or P(Critical)>0.45
→ dashboard polls /api/risk-data, /api/attention/<state>, /api/alerts every 30s
(plus real-time SocketIO pushes on 'risk_updated' / 'new_alert')

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask app, routes, DB init, starts scheduler, SocketIO |
| `auth.py` | Login / signup / logout (Flask-Login) |
| `models_db.py` | User, WeatherHistory, RiskRecord (5-class + attention weights), RiskHistory, Alert |
| `states_data.py` | Coordinates for all 28 states + 8 UTs |
| `data_fetch.py` | OpenWeather API calls (mock fallback if no key) |
| `feature_engineering.py` | Builds the 10-feature/day vector + hazard-intensity signal from history. **Documents which features are proxies.** |
| `model.py` | `PlainLSTM`, `LSTMAttention` (baseline), `RATCLSTM` (proposed) — all three, for the ablation study |
| `synthetic_data_gen.py` | Generates the synthetic training dataset. **Read the docstring — full honesty disclosure.** |
| `train.py` | Trains all 3 models, saves checkpoints + `results/ablation_results.{json,csv}`, confusion matrices, gate evolution plot |
| `ablation_multiseed.py` | Runs `train.py` across 5 seeds, aggregates mean±std for a statistically defensible comparison |
| `predict.py` | Loads `checkpoints/ratc_lstm.pt` if present (applies saved normalization stats!), else rule-based fallback |
| `alert.py` | Report-matching thresholds (P_High>0.50, P_Critical>0.45), cooldown, Twilio SMS + notification stubs, SocketIO push |
| `scheduler.py` | APScheduler job: fetch → store history → predict → alert, for all states |
| `templates/` | login, signup, dashboard (Leaflet heatmap + attention-weight bar chart + class-probability chips + trend sparkline) |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# optional — get a free key at openweathermap.org/api; mock data used otherwise
export OPENWEATHER_API_KEY="your_key_here"
export SECRET_KEY="something-random"

# train the models first (creates checkpoints/ and results/)
python train.py --n-samples 3000 --epochs 25

# optional — statistically rigorous 5-seed comparison for the report
python ablation_multiseed.py --seeds 5 --n-samples 3000 --epochs 25

python app.py
```

Open http://127.0.0.1:5000 — signup, then land on the dashboard. Click
any state marker to see its risk breakdown, class probabilities, and
the RATC-LSTM attention timeline (which of the last 30 days drove the
prediction — the explainability feature from your report's N.4).

Without a trained checkpoint, `predict.py` automatically falls back to
a transparent rule-based scorer so the app still runs end-to-end.

## Known limitations to state in your report (Chapter 8.2)

- Soil moisture, NDVI anomaly, and the flood-detection flag are proxies
  derived from OpenWeather variables, not real NASA GFMS/ERA5
  measurements (no institutional data access for this deployment).
- Training data is synthetic; accuracy numbers demonstrate the pipeline
  works correctly, not real-world validated performance.
- On this synthetic dataset, RATC-LSTM did not outperform the standard
  attention baseline across 5 seeds (see Ablation study above) — likely
  because the domain signal it's designed to add is already present in
  the hand-engineered features. This is a limitation of the synthetic
  evaluation, not necessarily of the architecture.
- Cold-start: a state needs ~30 scheduler cycles (with `FETCH_INTERVAL_MINUTES=15`,
  about 7.5 hours) of accumulated `WeatherHistory` before its 30-day
  window is fully real rather than back-filled from a single reading —
  flagged via `is_backfilled_sequence` in `predict.py`'s output.
- Email/push in `alert.py` remain stubs (print to console) — SMS via
  Twilio is wired in (set `TWILIO_SID`, `TWILIO_TOKEN`, `TWILIO_FROM`,
  `ALERT_PHONE`); wire in SendGrid/Firebase for those channels if needed.

## Future work (Chapter 8.3 material)

- Replace `synthetic_data_gen.py` with real NASA GFMS + ERA5 + IMD
  historical data once institutional access is available, and re-run
  the multi-seed ablation to test whether RATC-LSTM's domain-aware
  attention provides a genuine edge when domain signals are *not*
  already baked into hand-engineered features.
- Real soil-moisture/NDVI feeds to replace the current proxies.
- Mobile push notifications; SendGrid email integration.