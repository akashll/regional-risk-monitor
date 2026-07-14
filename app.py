"""
app.py
Main Flask application entry point.

Improvements in this version:
  - Flask-SocketIO for real-time alert pushes (replaces 30-second polling
    for new alerts — the scheduler emits 'risk_updated' after each cycle).
  - /api/history/<state> endpoint returns the last 48 risk snapshots for
    the trend sparkline on the dashboard.
  - /api/alerts remains for the alert feed (still polled on load).

Workflow:
  1. Visitor hits "/" -> redirected to /login if not authenticated.
  2. /login and /signup (see auth.py) handle authentication.
  3. Once logged in, /dashboard shows the all-India risk heatmap, built
     from RiskRecord rows that scheduler.py keeps refreshed in the
     background for every state.
  4. /api/risk-data serves the current risk data as JSON for the map.
  5. /api/history/<state> serves the last 48 records for trend charts.
  6. /api/alerts serves recent alerts for the alert feed panel.
  7. SocketIO emits 'risk_updated' after each scheduler cycle.

Run:
    export OPENWEATHER_API_KEY="your_key"      # optional, else mock data
    export SECRET_KEY="something-random"
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import alert as alert_module
from flask import Flask, render_template, jsonify, redirect, url_for
from flask_login import LoginManager, login_required, current_user
from flask_socketio import SocketIO

from models_db import db, User, RiskRecord, Alert, RiskHistory
from auth import auth_bp
from scheduler import start_scheduler
from states_data import INDIAN_STATES

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
os.makedirs(INSTANCE_DIR, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-me")
app.config["SQLALCHEMY_DATABASE_URI"] = (
    f"sqlite:///{os.path.join(INSTANCE_DIR, 'disaster_alert.db')}"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
app.register_blueprint(auth_bp)

# ── SocketIO — async_mode=threading is compatible with APScheduler ──────────
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")
alert_module.set_socketio(socketio)

login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.init_app(app)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


@app.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return redirect(url_for("auth.login"))


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template(
        "dashboard.html", user=current_user, states=INDIAN_STATES
    )


@app.route("/api/risk-data")
@login_required
def api_risk_data():
    records = RiskRecord.query.all()
    by_state = {r.state: r for r in records}

    data = []
    for s in INDIAN_STATES:
        r = by_state.get(s["name"])
        data.append(
            {
                "state": s["name"],
                "lat": s["lat"],
                "lon": s["lon"],
                "risk_score": r.risk_score if r else None,
                "risk_level": r.risk_level if r else "No data",
                "disaster_type": r.disaster_type if r else "-",
                "class_probs": r.get_class_probs() if r else [],
                "model_source": r.model_source if r else "no_data",
                "temperature": r.temperature if r else None,
                "humidity": r.humidity if r else None,
                "wind_speed": r.wind_speed if r else None,
                "rainfall": r.rainfall if r else None,
                "updated_at": r.updated_at.isoformat() if r else None,
            }
        )
    return jsonify(data)


@app.route("/api/history/<state_name>")
@login_required
def api_history(state_name):
    """
    Returns the last 48 risk snapshots for a state (one per scheduler cycle,
    i.e., up to 12 hours of data at 15-min intervals). Used by the dashboard's
    trend sparkline chart. Ordered oldest → newest for Chart.js.
    """
    rows = (
        RiskHistory.query
        .filter_by(state=state_name)
        .order_by(RiskHistory.recorded_at.desc())
        .limit(48)
        .all()
    )
    rows = list(reversed(rows))  # oldest → newest for charting
    return jsonify([
        {
            "risk_score": r.risk_score,
            "risk_level": r.risk_level,
            "disaster_type": r.disaster_type,
            "recorded_at": r.recorded_at.isoformat(),
        }
        for r in rows
    ])


@app.route("/api/attention/<state_name>")
@login_required
def api_attention(state_name):
    """Explainability endpoint: returns the RATC-LSTM attention weight
    timeline for the given state's last prediction, so the dashboard can
    show which past days drove the current risk score."""
    r = RiskRecord.query.filter_by(state=state_name).first()
    if r is None:
        return jsonify({"state": state_name, "attention_weights": [], "model_source": "no_data"})
    return jsonify(
        {
            "state": state_name,
            "attention_weights": r.get_attention_weights(),
            "class_probs": r.get_class_probs(),
            "risk_level": r.risk_level,
            "model_source": r.model_source,
        }
    )


@app.route("/api/alerts")
@login_required
def api_alerts():
    alerts = Alert.query.order_by(Alert.created_at.desc()).limit(20).all()
    return jsonify(
        [
            {
                "state": a.state,
                "message": a.message,
                "risk_score": a.risk_score,
                "risk_level": a.risk_level,
                "created_at": a.created_at.isoformat(),
            }
            for a in alerts
        ]
    )


# ── SocketIO event handlers ──────────────────────────────────────────────────
@socketio.on("connect")
def handle_connect():
    print(f"[socketio] Client connected")


@socketio.on("disconnect")
def handle_disconnect():
    print(f"[socketio] Client disconnected")


def create_db_and_start_scheduler():
    with app.app_context():
        db.create_all()
    start_scheduler(app, socketio=socketio)


if __name__ == "__main__":
    create_db_and_start_scheduler()
    port = int(os.environ.get("PORT", 5000))
    # use_reloader=False so scheduler doesn't double-start
    socketio.run(
        app,
        debug=False,
        use_reloader=False,
        host="0.0.0.0",
        port=port,
        allow_unsafe_werkzeug=True,
    )