#!/usr/bin/python3

import sys
import signal
import time
import os
import cv2
import numpy as np
import threading
import logging
import queue
import collections
import matplotlib.pyplot as plt

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

from alerts import AlertWorker, CONFIDENCE_THRESHOLD

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(SCRIPT_DIR, "model", "quantized-model.lite")
LOGO_FILE = os.path.join(SCRIPT_DIR, "ei_logo.jpg")
ALERT_IMAGE_PATH = os.path.join(SCRIPT_DIR, "crack_alert.jpg")

DIMENSION = (960, 720)   # camera view (width, height) in the window
SIDEBAR_WIDTH = 460      # white panel with logo and stats on the right
TEXT_X = DIMENSION[0] + 20


def avg_fps_counter(window_size):
    window = collections.deque(maxlen=window_size)
    prev = time.monotonic()
    yield 0.0  # First fps value.

    while True:
        curr = time.monotonic()
        window.append(curr - prev)
        prev = curr
        yield len(window) / sum(window)


def sigint_handler(sig, frame):
    logging.info('Interrupted')
    sys.exit(0)

signal.signal(signal.SIGINT, sigint_handler)


def build_sidebar():
    """White float32 RGB panel (values 0..1) with the Edge Impulse logo at the top."""
    panel = np.ones((DIMENSION[1], SIDEBAR_WIDTH, 3), dtype=np.float32)
    logo = cv2.imread(LOGO_FILE)
    if logo is None:
        logging.warning(f"Logo not found at {LOGO_FILE}; showing plain sidebar")
        return panel

    logo = cv2.cvtColor(logo, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = logo.shape[:2]
    scale = min(1.0, (SIDEBAR_WIDTH - 20) / w, 140 / h)
    if scale < 1.0:
        logo = cv2.resize(logo, (int(w * scale), int(h * scale)))
        h, w = logo.shape[:2]
    x = (SIDEBAR_WIDTH - w) // 2
    panel[0:h, x:x + w] = logo
    return panel


def draw_gps(image_bgr, gps_text):
    """Write the GPS line into the sidebar of an already-rendered frame."""
    cv2.rectangle(image_bgr, (DIMENSION[0], 570), (DIMENSION[0] + SIDEBAR_WIDTH, 620), (255, 255, 255), -1)
    cv2.putText(image_bgr, gps_text, (TEXT_X, 605), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return image_bgr


def capture(queueIn):
    global terminate
    global zoom
    videoCapture = cv2.VideoCapture(0)

    if not videoCapture.isOpened():
        logging.error("Cannot open camera")
        terminate = True
        return

    while True:
        if terminate:
            logging.info("Capture terminate")
            break

        try:
            success, frame = videoCapture.read()
            if success:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if zoom:
                    w, h = 320, 320
                    x = (img.shape[1] - w) / 2
                    y = (img.shape[0] - h)/ 2
                    img = img[int(y):int(y+h), int(x):int(x+w)]

                img = cv2.resize(img, (width, height))
                img = img / 255.0
                img = img.astype(np.float32)
                img_scaled = (img / input_scale) + input_zero_point
                input_data = np.expand_dims(img_scaled, axis=0).astype(input_details[0]["dtype"])

                if not queueIn.full():
                    queueIn.put((img, input_data))
                    logging.info('Image Captured')
            else:
                raise RuntimeError('Failed to get frame!')
        except Exception:
            logging.exception("Capture error")
            terminate = True
            break

    videoCapture.release()


def inferencing(interpreter, queueIn, queueOut):
    global terminate
    global show_heatmap

    while True:
        if terminate:
            logging.info("Inferencing terminate")
            break
        start_time = time.time()
        try:
            if queueIn.empty():
                time.sleep(0.01)
                continue

            img, input_data = queueIn.get()
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()

            output_0_tensor = interpreter.tensor(output_details[0]['index'])
            output_1_tensor = interpreter.tensor(output_details[1]['index'])

            output_1 = output_1_scale * ((output_1_tensor()).astype(np.float32) - output_1_zero_point)

            pred_class = int(np.argmax(np.squeeze(output_1)))
            pred_score = float(np.squeeze(output_1)[pred_class])

            dp_out = None
            if pred_class == 1 and show_heatmap is True :
                dp_out = output_0_scale * (np.squeeze(output_0_tensor())[pred_class].astype(np.float32) - output_0_zero_point)

            # GPS is no longer read here: it is fetched by the alert worker,
            # so a missing fix cannot stall inference for 8 s per frame.
            if not queueOut.full():
                queueOut.put((img, pred_class, pred_score, dp_out))

        except Exception:
            logging.exception("Inference error")
            terminate = True
            break

        logging.info('Inferencing time: {:.3f}ms'.format((time.time() - start_time) * 1000))


def display(queueOut):
    global show_heatmap
    global zoom
    global terminate

    sidebar = build_sidebar()
    alerts = AlertWorker(ALERT_IMAGE_PATH, draw_gps=draw_gps)
    colormap = plt.get_cmap('jet')
    fps_counter = avg_fps_counter(30)
    font = cv2.FONT_HERSHEY_SIMPLEX
    window_name = "Edge Impulse Inferencing"

    while True:
        if terminate:
            break

        if queueOut.empty():
            time.sleep(0.02)
            continue

        start_time = time.time()
        img, pred_class, pred_score, dp_out = queueOut.get()

        if pred_class == 1:
            label = 'Crack'
            color = (0, 0, 255)

            if show_heatmap and dp_out is not None:
                heatmap = cv2.normalize(dp_out, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                img = cv2.addWeighted(img, 1.0, colormap(heatmap).astype(np.float32)[:,:,:3], 0.4, 0)
        elif pred_class == 0:
            label = 'No Crack'
            color = (0, 0, 0)
        else:
            label = 'Unknown'
            color = (255, 0,  0)

        final_img = cv2.resize(img, DIMENSION, interpolation=cv2.INTER_CUBIC)
        final_img = np.hstack((final_img, sidebar))

        # The frame is float32 in 0..1. Convert to 8-bit 0..255 before drawing,
        # showing and saving: cv2.imwrite on the float image stores pixel
        # values 0..1, which is why crack_alert.jpg used to come out black.
        final_img = (np.clip(final_img, 0.0, 1.0) * 255).astype(np.uint8)
        final_img = cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)

        fps = round(next(fps_counter))

        cv2.putText(final_img, label, (TEXT_X, 200), font, 2, color, 3, cv2.LINE_AA)
        cv2.putText(final_img, f'({pred_score*100:0.1f}%)', (TEXT_X, 280), font, 2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(final_img, f'Fps:{fps}', (TEXT_X, 360), font, 2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(final_img, f'Heat:{"On" if show_heatmap else "Off"}', (TEXT_X, 440), font, 2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(final_img, f'Crop:{"On" if zoom else "Off"}', (TEXT_X, 520), font, 2, (0, 0, 0), 3, cv2.LINE_AA)
        if alerts.last_gps_text:
            draw_gps(final_img, alerts.last_gps_text)  # last known position

        # --- Telegram alert when crack detected (non-blocking) ---
        if label == "Crack" and pred_score > CONFIDENCE_THRESHOLD:
            alerts.submit(final_img, label, pred_score)

        cv2.imshow(window_name, final_img)

        key = cv2.waitKey(1)
        if key == ord('a'):
            show_heatmap  = not show_heatmap
            logging.info(f"Heatmap: {show_heatmap}")

        if key == ord('s'):
            zoom  = not zoom
            logging.info(f"Zoom: {zoom}")

        if key == ord('f'):
            terminate = True
            logging.info("Display Terminate")
            break

        logging.info('Display time: {:.3f}ms'.format((time.time() - start_time) * 1000))

    cv2.destroyAllWindows()


if __name__ == '__main__':
    log_fmt = "%(asctime)s: %(message)s"
    logging.basicConfig(format=log_fmt, level=logging.WARNING, datefmt="%H:%M:%S")

    interpreter = Interpreter(model_path=MODEL_FILE, num_threads=2)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # NxHxWxC, H:1, W:2
    height = input_details[0]['shape'][1]
    width  = input_details[0]['shape'][2]
    input_scale, input_zero_point = input_details[0]['quantization']
    output_0_scale, output_0_zero_point = output_details[0]['quantization']
    output_1_scale, output_1_zero_point = output_details[1]['quantization']

    queueIn  = queue.Queue(maxsize=1)
    queueOut  = queue.Queue(maxsize=1)
    show_heatmap = False
    zoom = False
    terminate = False

    t1 = threading.Thread(target=capture, args=(queueIn,), daemon=True)
    t2 = threading.Thread(target=inferencing, args=(interpreter, queueIn, queueOut), daemon=True)
    t3 = threading.Thread(target=display, args=(queueOut,), daemon=True)

    t1.start()
    logging.info("Thread start: 1")
    t2.start()
    logging.info("Thread start: 2")
    t3.start()
    logging.info("Thread start: 3")

    t1.join()
    t2.join()
    t3.join()
