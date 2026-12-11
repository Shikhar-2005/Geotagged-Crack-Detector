# Geo-Tagged Crack Detection System using Raspberry Pi

A real-time surface crack detection system built using a Raspberry Pi, USB camera, TensorFlow Lite (Edge Impulse) model, NEO-6M GPS module, and Telegram Bot for instant alert notifications. Supports GUI mode and headless (no monitor) mode.

## Features

  * Real-time crack detection using a quantized TFLite model
  * GPS geotagging using NEO-6M (latitude & longitude)
  * Telegram bot alerts with:
      * Crack image
      * Prediction confidence
      * GPS coordinates
  * Automatic FPS counter
  * Heatmap overlay toggle (press 'a')
  * Zoom toggle (press 's')
  * Graceful exit (press 'f')
  * Runs with or without GUI (headless mode)

## Hardware Used

| Component | Purpose |
| :--- | :--- |
| Raspberry Pi 4 (4GB/8GB) | Main compute board |
| USB Camera | Real-time imaging |
| NEO-6M GPS Module | Location acquisition |
| Jumper Wires (F-F / F-M) | Connections |
| Powerbank / 5V Supply | Power source |

### GPS Wiring (NEO-6M to Raspberry Pi GPIO)

| GPS Pin | Raspberry Pi Pin | Description |
| :--- | :--- | :--- |
| VCC | Pin 2 (5V) | Power |
| GND | Pin 6 (GND) | Ground |
| TX | Pin 10 (GPIO15 / RXD) | GPS to Pi |
| RX | Pin 8 (GPIO14 / TXD) | Pi to GPS |

**Note:** GPS only needs VCC, GND, and TX to work (RX optional). The blue LED on the module blinks when a satellite lock is achieved.

## AI Model (Edge Impulse)

  * **Platform:** Edge Impulse
  * **Model type:** Image classification, MobileNetV2 transfer learning
  * **Classes:** No Crack (0), Crack (1), Unknown (2) — the Unknown class (COCO images) stops random objects being called cracks
  * **Input resolution:** 160x160 RGB
  * **Format:** int8 quantized TensorFlow Lite (`model/quantized-model.lite`, 2.7 MB)
  * **Outputs:** class scores `[1, 3]` and a per-class activation map `[1, 3, 160, 160]` used for the heatmap
  * **Performance:**
      * Edge Impulse validation accuracy: 99.6% (images were split randomly, so near-duplicates can sit in both train and validation sets; expect lower accuracy in the field)
      * Latency: Fast (optimized TFLite + XNNPACK)
  * **Datasets:**
      * Surface Crack Dataset: [https://data.mendeley.com/datasets/5y9wdsg2zt/2](https://data.mendeley.com/datasets/5y9wdsg2zt/2)
      * COCO-Minitrain dataset: [https://github.com/giddyyupp/coco-minitrain](https://github.com/giddyyupp/coco-minitrain)
  * **Dataset Split:**
      * 80% Training
      * 20% Testing

**Why this approach?**

  * Edge Impulse simplifies dataset creation, augmentation, model training, and deployment.
  * The TFLite model is optimized for low-power devices like the Raspberry Pi.

## Project Structure

```text
surface_crack_detection/
│── model/
│   └── quantized-model.lite
│── images/
│── alerts.py                           ← GPS lookup + Telegram alerts (background thread)
│── gps_helper.py
│── surface_crack_detection_quant.py    ← GUI version
│── surface_crack_headless.py           ← No-GUI version
│── .env.example                        ← copy to .env and add your Telegram details
│── requirements.txt
│── ei.desktop                          ← desktop launcher for the GUI version
│── crack_alert.jpg
│── crack_alert_headless.jpg
│── README.md
```

## GPS Helper Script

The `gps_helper.py` script reads GGA sentences (`$GPGGA` or `$GNGGA`) from `/dev/serial0` and returns `(latitude, longitude)`, or `(None, None)` if there is no fix before the timeout.

  * The serial port is opened on first use, so the detector still runs without a GPS (alerts then say `GPS: No Fix`).
  * GPS is read only when an alert is about to be sent, inside the alert thread in `alerts.py`, so waiting for a fix never pauses the camera or the model.

## Telegram Notifications

You create a Telegram bot using @BotFather to obtain:

  * BOT\_TOKEN
  * CHAT\_ID

Put them in a `.env` file next to the scripts (it is gitignored, never commit it):

```bash
cp .env.example .env
nano .env     # set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
```

Environment variables with the same names also work. Without them the system still detects cracks and saves the alert image, but sends nothing.

An alert is sent when the model predicts Crack above 70% confidence, at most once every 15 seconds. The system uses Python requests to send:

  * Crack alert message
  * GPS coordinates
  * Image evidence

This allows for remote monitoring.

## Running the Project

**1. Activate Virtual Environment and install dependencies**

```bash
source ~/surface_crack/venv/bin/activate
pip install -r requirements.txt
```

Enable the UART once with `sudo raspi-config` → Interface Options → Serial Port → login shell: No, serial hardware: Yes.

**2. Navigate to Project**

```bash
cd ~/surface_crack/surface_crack_detection
```

### GUI Version (with VNC or Monitor)

```bash
python3 surface_crack_detection_quant.py
```

**Window Controls:**

| Key | Action |
| :--- | :--- |
| a | Toggle Heatmap |
| s | Toggle Zoom |
| f | Quit |

### Headless Mode (No Monitor)

Works via SSH. This version does not show a GUI. Instead, it saves the crack image, sends a Telegram alert, and prints logs in the terminal.

```bash
python3 surface_crack_headless.py
```

## Telegram Alert Example

The Telegram message includes the following details:

```text
Alert: Crack
Confidence: 92.3%
GPS: 27.552644, 76.636611
```

## Testing

**Testing GPS**

```bash
python3 gps_helper.py
```

*Example output:*

```text
Waiting for GPS fix...
Result: 27.552644 76.636611
```

**Testing Camera**

```bash
python3 - << 'EOF'
import cv2
for i in range(6):
    print(i, cv2.VideoCapture(i).isOpened())
EOF
```

## Deployment Notes

  * Works with USB cameras (best option).
  * Pi Camera Module 3 (NoIR) works only with libcamera, not OpenCV V4L.
  * Use a powerbank for outdoor use.
  * GPS needs at least 20–40 seconds under the open sky to acquire a satellite lock.

## Future Improvements

  * Cloud logging dashboard.
  * Use YOLOv8-Nano for more accurate crack segmentation.
  * Use 4G/LTE module instead of WiFi.
  * Add battery voltage monitoring.

## This project demonstrates the integration of:

  * Embedded systems
  * Computer vision
  * AI at the edge
  * Real-time telemetry
  * IoT (Telegram alerts + GPS)

## License

This project is open-source and available under the [MIT License](LICENSE).
