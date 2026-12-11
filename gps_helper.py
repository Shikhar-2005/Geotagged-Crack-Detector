import logging
import time

import pynmea2
import serial

GPS_PORT = "/dev/serial0"
GPS_BAUDRATE = 9600

# The port is opened on first use, not at import time, so the detector still
# runs (and reports "GPS: No Fix") when the GPS or the UART is not available.
_gps_port = None
_last_open_attempt = 0.0
_REOPEN_INTERVAL = 10  # seconds between attempts to reopen a missing port


def _get_port():
    global _gps_port, _last_open_attempt

    if _gps_port is not None:
        return _gps_port

    now = time.time()
    if now - _last_open_attempt < _REOPEN_INTERVAL:
        return None
    _last_open_attempt = now

    try:
        _gps_port = serial.Serial(GPS_PORT, baudrate=GPS_BAUDRATE, timeout=1)
    except (serial.SerialException, OSError) as e:
        logging.warning(f"GPS port {GPS_PORT} unavailable: {e}")
        _gps_port = None
    return _gps_port


def get_gps(timeout=60):
    """
    Try to get a valid GPS fix within `timeout` seconds.
    Returns (lat, lon) on success, or (None, None) if no fix.
    """
    port = _get_port()
    if port is None:
        return None, None

    # Drop NMEA lines that piled up in the buffer while we were not reading,
    # so the position returned is current rather than seconds old.
    try:
        port.reset_input_buffer()
    except (serial.SerialException, OSError):
        pass

    start = time.time()

    while time.time() - start < timeout:
        try:
            line = port.readline().decode(errors="ignore").strip()
        except (serial.SerialException, OSError) as e:
            logging.warning(f"GPS read error: {e}")
            return None, None

        if not line:
            continue

        # GGA has fix quality + lat/lon. NEO-6M sends $GPGGA; newer
        # multi-constellation modules send $GNGGA.
        if line.startswith(("$GPGGA", "$GNGGA")):
            try:
                msg = pynmea2.parse(line)
                # fix_quality: 0 = invalid, 1 = GPS fix, 2 = DGPS fix
                if int(msg.gps_qual or 0) > 0:
                    return msg.latitude, msg.longitude
            except (pynmea2.ParseError, ValueError):
                continue

    # timeout
    return None, None


if __name__ == "__main__":
    print("Waiting for GPS fix...")
    lat, lon = get_gps(timeout=120)
    print("Result:", lat, lon)
