"""
alert.py
Threshold logic matches the report's Table 7.3 (Alert Threshold Mapping):
  P(High)     > 0.50  -> High alert     -> "Issue public advisory; pre-position teams"
  P(Critical) > 0.45  -> Critical alert -> "Immediate mandatory evacuation"
Critical is checked first (deliberately lower threshold, as in the
report, to minimise the chance of missing a life-threatening event).

Notification channels:
  - DB: Always writes an Alert row (dashboard alert feed).
  - SMS via Twilio: Set TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, ALERT_PHONE
    environment variables. Falls back to console stub if not set.
  - Email: stub — wire in SendGrid/SMTP by filling in send_email() below.
  - Push: stub — wire in Firebase FCM by filling in send_push() below.
"""

import os
from datetime import datetime, timedelta
from models_db import db, Alert, User

THRESHOLDS = {4: 0.45, 3: 0.50}  # class_index: min probability (Critical checked first)
ACTIONS = {
    3: "Issue public advisory. Pre-position emergency teams.",
    4: "Initiate mandatory evacuation protocols immediately.",
}
RISK_LEVELS = ["No Risk", "Low", "Moderate", "High", "Critical"]
COOLDOWN_MINUTES = 30  # don't re-alert the same state within this window

# ── Twilio configuration (read from environment) ─────────────────────────────
_TWILIO_SID   = os.environ.get("TWILIO_SID", "")
_TWILIO_TOKEN = os.environ.get("TWILIO_TOKEN", "")
_TWILIO_FROM  = os.environ.get("TWILIO_FROM", "")    # e.g. "+12025551234"
_ALERT_PHONE  = os.environ.get("ALERT_PHONE", "")    # recipient phone number


# near the top, with the other module-level state
_socketio = None

def set_socketio(sio):
    """Called once from app.py at startup so alerts can push over WebSocket."""
    global _socketio
    _socketio = sio

_twilio_client = None

def _get_twilio_client():
    """Lazy-load Twilio client — only when an alert actually fires."""
    global _twilio_client
    if _twilio_client is not None:
        return _twilio_client
    if not (_TWILIO_SID and _TWILIO_TOKEN):
        return None
    try:
        from twilio.rest import Client
        _twilio_client = Client(_TWILIO_SID, _TWILIO_TOKEN)
        return _twilio_client
    except ImportError:
        print("[alert] Twilio package not installed. Run: pip install twilio")
        return None


def send_sms(phone_number: str, message: str):
    """
    Send SMS via Twilio if credentials are configured, else print to console.
    To enable: set TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, ALERT_PHONE env vars.
    Get a free trial at https://www.twilio.com/try-twilio
    """
    client = _get_twilio_client()
    if client and _TWILIO_FROM and phone_number:
        try:
            sms = client.messages.create(
                body=f"🚨 DISASTER ALERT\n{message}",
                from_=_TWILIO_FROM,
                to=phone_number,
            )
            print(f"[alert:SMS] Sent to {phone_number}, SID={sms.sid}")
        except Exception as e:
            print(f"[alert:SMS] Failed: {e}")
    else:
        print(f"[alert:SMS → stub] to={phone_number}: {message}")


def send_email(email: str, message: str):
    """
    Email stub. Wire in SendGrid or smtplib here.
    Example with SendGrid:
        from sendgrid import SendGridAPIClient
        from sendgrid.helpers.mail import Mail
        sg = SendGridAPIClient(os.environ['SENDGRID_API_KEY'])
        sg.send(Mail(from_email='alerts@yourdomain.com', to_emails=email,
                     subject='Disaster Alert', plain_text_content=message))
    """
    print(f"[alert:EMAIL → stub] to={email}: {message}")


def send_push(user_id: int, message: str):
    """
    Push notification stub. Wire in Firebase FCM here.
    Example:
        import firebase_admin.messaging as fm
        fm.send(fm.Message(notification=fm.Notification(title='Alert', body=message),
                           token=user_fcm_token))
    """
    print(f"[alert:PUSH → stub] user_id={user_id}: {message}")


def _recently_alerted(state: str) -> bool:
    cutoff = datetime.utcnow() - timedelta(minutes=COOLDOWN_MINUTES)
    existing = (
        Alert.query.filter(Alert.state == state, Alert.created_at >= cutoff)
        .order_by(Alert.created_at.desc())
        .first()
    )
    return existing is not None


def check_and_fire(state: str, prediction: dict):
    """prediction: dict from predict.predict_risk() — must contain
    'class_probs' (list of 5 floats) and 'disaster_type'. Returns the
    Alert row if one was created, otherwise None."""
    probs = prediction.get("class_probs") or []
    if len(probs) < 5:
        return None  # rule-based fallback with a hard class assignment, not fired via probability threshold here

    triggered_class = None
    for cls in [4, 3]:  # Critical checked before High
        if probs[cls] >= THRESHOLDS[cls]:
            triggered_class = cls
            break

    if triggered_class is None:
        return None
    if _recently_alerted(state):
        return None

    level = RISK_LEVELS[triggered_class]
    action = ACTIONS[triggered_class]
    message = (
        f"{level} risk of {prediction['disaster_type']} detected in {state} "
        f"(P={probs[triggered_class]:.2f}). {action}"
    )

    alert = Alert(state=state, message=message, risk_score=prediction["risk_score"], risk_level=level)
    db.session.add(alert)
    db.session.commit()
    
     # ── Push real-time alert to connected dashboards ────────────────────
    if _socketio is not None:
        _socketio.emit(
            "new_alert",
            {
                "state": alert.state,
                "message": alert.message,
                "risk_score": alert.risk_score,
                "risk_level": alert.risk_level,
                "created_at": alert.created_at.isoformat(),
            },
            namespace="/",
        )
        
    # Notify all users who have set this state as their preferred state
    affected_users = User.query.filter_by(preferred_state=state).all()
    for user in affected_users:
        send_email(user.email, message)
        send_push(user.id, message)

    # SMS goes to the configured ALERT_PHONE (admin/demo number)
    if _ALERT_PHONE:
        send_sms(_ALERT_PHONE, message)

    print(f"[alert] {state}: {message}")
    return alert


# kept for backward-compat naming used elsewhere in the codebase
generate_alert_if_needed = check_and_fire
