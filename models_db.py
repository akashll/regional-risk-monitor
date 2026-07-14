"""
models_db.py
Database models (SQLAlchemy).

Changes from v1:
- WeatherHistory: stores every fetched reading per state over time, so
  predict.py can build REAL 30-day rolling-window feature sequences
  instead of faking a sequence by repeating one reading.
- RiskRecord: now 5-class (No Risk/Low/Moderate/High/Critical) to match
  the report, and stores the attention-weight timeline (as JSON) so the
  dashboard can show which past days drove the prediction
  (explainability, matching the report's "Explainable Predictions"
  claim).
"""

import json
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()

RISK_LEVELS = ["No Risk", "Low", "Moderate", "High", "Critical"]


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    preferred_state = db.Column(db.String(100), default="Delhi")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, raw_password):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password):
        return check_password_hash(self.password_hash, raw_password)


class WeatherHistory(db.Model):
    """One row per (state, fetch time). Accumulates over time so real
    rolling-window sequences can be built for the LSTM."""
    id = db.Column(db.Integer, primary_key=True)
    state = db.Column(db.String(100), nullable=False, index=True)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    wind_speed = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    pressure = db.Column(db.Float)
    recorded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)


class RiskRecord(db.Model):
    """Latest predicted risk for each state (overwritten each cycle)."""
    id = db.Column(db.Integer, primary_key=True)
    state = db.Column(db.String(100), unique=True, nullable=False)
    risk_score = db.Column(db.Float, nullable=False)        # 0-100 (display scale)
    risk_index = db.Column(db.Float, nullable=False)        # 0-4 continuous (report's Risk Score formula)
    risk_level = db.Column(db.String(20), nullable=False)   # No Risk/Low/Moderate/High/Critical
    disaster_type = db.Column(db.String(50), nullable=False)
    class_probs = db.Column(db.Text)                        # JSON list of 5 probabilities
    attention_weights = db.Column(db.Text)                  # JSON list — one weight per day in the window
    model_source = db.Column(db.String(20), default="rule_based")  # "ratc_lstm" or "rule_based"
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    wind_speed = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def get_class_probs(self):
        return json.loads(self.class_probs) if self.class_probs else []

    def get_attention_weights(self):
        return json.loads(self.attention_weights) if self.attention_weights else []


class Alert(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    state = db.Column(db.String(100), nullable=False)
    message = db.Column(db.String(300), nullable=False)
    risk_score = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(20), default="High")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class RiskHistory(db.Model):
    """
    Append-only table: one row is inserted every scheduler cycle per state
    (alongside updating RiskRecord). This lets the dashboard display a
    trend sparkline showing how risk evolved over the last 24 hours.
    """
    id = db.Column(db.Integer, primary_key=True)
    state = db.Column(db.String(100), nullable=False, index=True)
    risk_score = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(20), nullable=False)
    disaster_type = db.Column(db.String(50))
    model_source = db.Column(db.String(20))
    recorded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
