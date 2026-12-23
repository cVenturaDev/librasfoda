"""Webcam e visualização dos landmarks usando MediaPipe Tasks."""

from pathlib import Path
from threading import Lock
import time

import cv2 as cv
import mediapipe as mp


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "gesture_recognizer.task"


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    pixels = [(int(point.x * width), int(point.y * height)) for point in landmarks]
    for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv.line(frame, pixels[connection.start], pixels[connection.end], (255, 0, 255), 2)
    for pixel in pixels:
        cv.circle(frame, pixel, 5, (0, 255, 0), -1)


def stream_webcam(camera_index=0, on_capture=None, label="", num_hands=2, on_prediction=None):
    """Exibe a webcam. Espaço captura uma mão recente e Esc encerra."""
    lock = Lock()
    latest = None

    def on_result(result, output_image, timestamp_ms):
        nonlocal latest
        with lock:
            latest = (result, timestamp_ms)

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=num_hands,
        result_callback=on_result,
    )
    cap = cv.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            raise RuntimeError("Não foi possível abrir a webcam.")
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            last_timestamp = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
                last_timestamp = timestamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv.cvtColor(frame, cv.COLOR_BGR2RGB))
                recognizer.recognize_async(image, timestamp)

                with lock:
                    snapshot = latest
                hands = []
                if snapshot and 0 <= timestamp - snapshot[1] <= 250:
                    hands = snapshot[0].hand_landmarks
                    for hand in hands:
                        draw_hand(frame, hand)

                if label:
                    cv.putText(frame, f"{label} | Espaco: salvar | Esc: sair", (12, 30),
                               cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                if on_prediction:
                    result_timestamp = snapshot[1] if snapshot and 0 <= timestamp - snapshot[1] <= 250 else None
                    status = on_prediction(hands, result_timestamp)
                    cv.putText(frame, status, (12, 35), cv.FONT_HERSHEY_SIMPLEX,
                               0.8, (0, 255, 0), 2, cv.LINE_AA)
                    cv.putText(frame, "Esc: sair", (12, 65), cv.FONT_HERSHEY_SIMPLEX,
                               0.55, (255, 255, 255), 1, cv.LINE_AA)
                cv.imshow("Reconhecimento de Libras", frame)
                key = cv.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key == 32 and on_capture:
                    if len(hands) == 1:
                        on_capture(hands[0])
                    else:
                        print("Mostre uma mão para salvar.")
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    stream_webcam()
