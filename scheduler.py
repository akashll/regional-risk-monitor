"""
scheduler.py
Runs the full pipeline (fetch -> store history -> predict -> alert) for
every Indian state/UT on a fixed interval using APScheduler.

Each cycle's reading is appended to WeatherHistory so predict.py can
build a real rolling 30-day feature sequence over time (rather than a
single repeated reading). With FETCH_INTERVAL_MINUTES=15, ~30 days of
real history takes about a month to accumulate naturally; until then,
build_feature_sequence() back-fills by repeating the earliest known
reading (see feature_engineering.py), which is clearly flagged via the
`is_backfilled_sequence` field on each prediction.

Improvements:
  - Also writes a RiskHistory row each cycle (for trend sparkline).
  - Emits a 'risk_updated' SocketIO event after each state update so
    connected browsers receive real-time pushes instead of polling.
"""

import json
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler

from states_data import INDIAN_STATES
from data_fetch import fetch_weather
from predict import predict_risk
from alert import check_and_fire
from models_db import db, RiskRecord, WeatherHistory, RiskHistory

FETCH_INTERVAL_MINUTES = 15
HISTORY_LOOKBACK = 30  # keep in sync with feature_engineering.SEQ_LEN

# socketio reference injected by app.py via set_socketio()
_socketio = None


def set_socketio(sio):
    global _socketio
    _socketio = sio


def run_pipeline_once(app):
    with app.app_context():
        print(f"[scheduler] Pipeline run started at {datetime.utcnow().isoformat()}")
        updated_states = []

        for state in INDIAN_STATES:
            name = state["name"]
            try:
                weather = fetch_weather(state["lat"], state["lon"])

                # store this reading in weather history
                hist_row = WeatherHistory(
                    state=name,
                    temperature=weather["temperature"],
                    humidity=weather["humidity"],
                    wind_speed=weather["wind_speed"],
                    rainfall=weather["rainfall"],
                    pressure=weather.get("pressure"),
                )
                db.session.add(hist_row)
                db.session.commit()

                # pull recent history (oldest -> newest) for sequence construction
                history_rows = (
                    WeatherHistory.query.filter_by(state=name)
                    .order_by(WeatherHistory.recorded_at.asc())
                    .limit(HISTORY_LOOKBACK * 10)
                    .all()
                )

                prediction = predict_risk(history_rows, weather)

                # ── Update latest risk record ──────────────────────────────
                record = RiskRecord.query.filter_by(state=name).first()
                if record is None:
                    record = RiskRecord(state=name, risk_score=0, risk_index=0,
                                        risk_level="No Risk", disaster_type="None")
                    db.session.add(record)

                record.risk_score = prediction["risk_score"]
                record.risk_index = prediction["risk_index"]
                record.risk_level = prediction["risk_level"]
                record.disaster_type = prediction["disaster_type"]
                record.class_probs = json.dumps(prediction.get("class_probs", []))
                record.attention_weights = json.dumps(prediction.get("attention_weights", []))
                record.model_source = prediction.get("model_source", "rule_based")
                record.temperature = prediction["temperature"]
                record.humidity = prediction["humidity"]
                record.wind_speed = prediction["wind_speed"]
                record.rainfall = prediction["rainfall"]
                record.updated_at = datetime.utcnow()

                # ── Append to risk history (for trend sparkline) ───────────
                history_entry = RiskHistory(
                    state=name,
                    risk_score=prediction["risk_score"],
                    risk_level=prediction["risk_level"],
                    disaster_type=prediction["disaster_type"],
                    model_source=prediction.get("model_source", "rule_based"),
                )
                db.session.add(history_entry)
                db.session.commit()

                check_and_fire(name, prediction)
                updated_states.append(name)

            except Exception as e:
                print(f"[scheduler] Failed for {name}: {e}")

        print(f"[scheduler] Pipeline run complete ({len(updated_states)} states updated).")

        # ── Push real-time update to all connected dashboard clients ────────
        if _socketio is not None and updated_states:
            _socketio.emit("risk_updated", {"states": updated_states}, namespace="/")


def start_scheduler(app, socketio=None):
    if socketio is not None:
        set_socketio(socketio)

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        func=lambda: run_pipeline_once(app),
        trigger="interval",
        minutes=FETCH_INTERVAL_MINUTES,
        id="disaster_pipeline_job",
        next_run_time=datetime.utcnow(),
    )
    scheduler.start()
    print(f"[scheduler] Started — running every {FETCH_INTERVAL_MINUTES} min.")
    return scheduler
