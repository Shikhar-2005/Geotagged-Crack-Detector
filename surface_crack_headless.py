import os
import time
import logging
import cv2
import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

from alerts import AlertWorker, CONFIDENCE_THRESHOLD

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(SCRIPT_DIR, "model", "quantized-model.lite")
ALERT_IMAGE_PATH = os.path.join(SCRIPT_DIR, "crack_alert_headless.jpg")
WARMUP_FRAMES = 30  # discarded at start-up while auto-exposure settles


def load_interpreter():
    interpreter = Interpreter(model_path=MODEL_FILE, num_threads=2)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Quantization params
    input_scale, input_zero_point = input_details[0]["quantization"]
    output_1_scale, output_1_zero_point = output_details[1]["quantization"]

    return (
        interpreter,
        input_details,
        output_details,
        input_scale,
        input_zero_point,
        output_1_scale,
        output_1_zero_point,
    )


def draw_gps(image_bgr, gps_text):
    cv2.putText(image_bgr, gps_text, (30, 160), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image_bgr


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logging.info("Loading TFLite model...")
    (
        interpreter,
        input_details,
        output_details,
        input_scale,
        input_zero_point,
        output_1_scale,
        output_1_zero_point,
    ) = load_interpreter()

    # Determine input size
    _, in_h, in_w, _ = input_details[0]["shape"]

    logging.info("Opening camera /dev/video0 ...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("Cannot open camera")
        return

    # USB webcams return dark frames until auto-exposure/gain settle.
    logging.info("Camera warm-up: discarding initial frames...")
    for _ in range(WARMUP_FRAMES):
        cap.read()

    # GPS lookup + Telegram run in a background thread, so the loop keeps
    # inferring while a fix is being acquired.
    alerts = AlertWorker(ALERT_IMAGE_PATH, draw_gps=draw_gps)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logging.warning("Failed to read frame from camera")
                time.sleep(0.1)
                continue

            # Rotate if needed like GUI version
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            # Prepare input
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (in_w, in_h))
            img_norm = img_resized / 255.0
            img_norm = img_norm.astype(np.float32)

            # Quantize
            img_q = (img_norm / input_scale) + input_zero_point
            input_data = np.expand_dims(img_q, axis=0).astype(input_details[0]["dtype"])

            # Inference
            start_t = time.time()
            interpreter.set_tensor(input_details[0]["index"], input_data)
            interpreter.invoke()

            output_1_tensor = interpreter.tensor(output_details[1]["index"])
            output_1 = output_1_scale * (
                output_1_tensor().astype(np.float32) - output_1_zero_point
            )

            pred_class = int(np.argmax(np.squeeze(output_1)))
            pred_score = float(np.squeeze(output_1)[pred_class])

            infer_ms = (time.time() - start_t) * 1000.0
            logging.info(
                f"Inference: class={pred_class} score={pred_score*100:.1f}% time={infer_ms:.1f}ms"
            )

            label = "Unknown"
            if pred_class == 1:
                label = "Crack"
            elif pred_class == 0:
                label = "No Crack"

            # Only alert for crack with decent confidence
            if pred_class == 1 and pred_score > CONFIDENCE_THRESHOLD:
                vis = frame.copy()
                cv2.putText(vis, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.5, (0, 0, 255), 3, cv2.LINE_AA)
                cv2.putText(vis, f"{pred_score*100:.1f}%", (30, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2, cv2.LINE_AA)

                if alerts.submit(vis, label, pred_score):
                    logging.info("Crack detected, sending Telegram alert...")

            # Small sleep to avoid max CPU
            time.sleep(0.05)

    except KeyboardInterrupt:
        logging.info("Interrupted by user, exiting...")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
