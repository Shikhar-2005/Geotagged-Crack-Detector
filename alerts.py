"""
Crack alerts: GPS lookup + Telegram photo message, run in a background thread
so that a slow GPS fix (up to GPS_TIMEOUT seconds) never stalls frame capture
or inference.

Credentials come from the environment, or from a `.env` file next to this
script (see `.env.example`; `.env` is gitignored):

    TELEGRAM_BOT_TOKEN=123456:ABC...
    TELEGRAM_CHAT_ID=123456789
"""

import logging
import os
import queue
import threading
import time

import cv2
import requests

from gps_helper import get_gps

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIDENCE_THRESHOLD = 0.7  # only alert on Crack predictions above this
ALERT_COOLDOWN = 15         # seconds between alerts
GPS_TIMEOUT = 8             # seconds to wait for a GPS fix per alert


def _load_dotenv(path):
    """Minimal .env reader (KEY=VALUE lines); existing env vars win."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


_load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()


def send_telegram_alert(image_path, label, pred_score, gps_text):
    """Send a crack alert photo with caption via the Telegram Bot API."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logging.warning("Telegram not configured; alert image saved to %s only", image_path)
        return False

    caption_lines = [
        f"Alert: {label}",
        f"Confidence: {pred_score * 100:.1f}%",
    ]
    if gps_text:
        caption_lines.append(gps_text)
    caption = "\n".join(caption_lines)

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(image_path, "rb") as f:
            resp = requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                files={"photo": f},
                timeout=10,
            )
        if not resp.ok:
            logging.error(f"Telegram error: {resp.status_code} {resp.text[:200]}")
            return False
        logging.info("Telegram alert sent")
        return True
    except (requests.RequestException, OSError) as e:
        logging.error(f"Telegram error: {e}")
        return False


def format_gps(lat, lon):
    if lat is not None and lon is not None:
        return f"GPS: {lat:.6f}, {lon:.6f}"
    return "GPS: No Fix"


class AlertWorker:
    """
    Background thread that geotags and sends crack alerts.

    submit() returns immediately. It enforces the cooldown and keeps at most
    one alert pending, so the caller's loop is never blocked by GPS or network.
    """

    def __init__(self, image_path, draw_gps=None, cooldown=ALERT_COOLDOWN):
        self.image_path = image_path
        self.draw_gps = draw_gps  # optional fn(image_bgr, gps_text) -> image_bgr
        self.cooldown = cooldown
        self.last_gps_text = ""

        self._queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._last_alert_time = 0.0

        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            logging.warning(
                "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set: alerts will be "
                "saved to disk but not sent"
            )

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, image_bgr, label, pred_score):
        """Queue an alert. Returns True if accepted, False if on cooldown/busy."""
        with self._lock:
            now = time.time()
            if now - self._last_alert_time < self.cooldown:
                return False
            try:
                # Own copy of the pixels: the caller keeps reusing its buffers.
                self._queue.put_nowait((image_bgr.copy(), label, pred_score))
            except queue.Full:
                return False
            self._last_alert_time = now
            return True

    def _run(self):
        while True:
            image, label, pred_score = self._queue.get()
            try:
                lat, lon = get_gps(timeout=GPS_TIMEOUT)
                gps_text = format_gps(lat, lon)
                self.last_gps_text = gps_text

                if self.draw_gps is not None:
                    image = self.draw_gps(image, gps_text)

                if not cv2.imwrite(self.image_path, image):
                    logging.error(f"Could not write {self.image_path}")
                    continue

                logging.info(f"Crack alert ({pred_score * 100:.1f}%, {gps_text})")
                send_telegram_alert(self.image_path, label, pred_score, gps_text)
            except Exception:
                logging.exception("Alert worker error")
