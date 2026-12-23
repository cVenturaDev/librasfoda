
import time
import cv2 as cv
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

latest_result = None


def on_result(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

    print(f"Gestos: {result.gestures}")


def stream_webcam(recognizer, camera_index=0):
    global latest_result

    cap = cv.VideoCapture(camera_index)
    last_timestamp_ms = 0

    try:
        while cap.isOpened():
            ok, bgr_frame = cap.read()

            if not ok:
                break

            rgb_frame = cv.cvtColor(bgr_frame, cv.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = max(
                time.monotonic_ns() // 1_000_000,
                last_timestamp_ms + 1
            )

            last_timestamp_ms = timestamp_ms

            recognizer.recognize_async(mp_image, timestamp_ms)

            if latest_result:
                for hand_landmarks in latest_result.hand_landmarks:

                    # Desenhar os pontos
                    for landmark in hand_landmarks:
                        x = int(landmark.x * bgr_frame.shape[1])
                        y = int(landmark.y * bgr_frame.shape[0])

                        cv.circle(
                            bgr_frame,
                            (x, y),
                            5,
                            (0, 255, 0),
                            -1
                        )

                    # Desenhar conexões
                    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

                    for connection in connections:
                        start = hand_landmarks[connection.start]
                        end = hand_landmarks[connection.end]

                        x1 = int(start.x * bgr_frame.shape[1])
                        y1 = int(start.y * bgr_frame.shape[0])

                        x2 = int(end.x * bgr_frame.shape[1])
                        y2 = int(end.y * bgr_frame.shape[0])

                        cv.line(
                            bgr_frame,
                            (x1, y1),
                            (x2, y2),
                            (255, 0, 255),
                            2
                        )

            cv.imshow("Reconhecimento de Libras", bgr_frame)

            if cv.waitKey(1) & 0xFF == 27:
                break

    finally:
        cap.release()
        cv.destroyAllWindows()


options = GestureRecognizerOptions(
    base_options=BaseOptions(
        model_asset_path="models/gesture_recognizer.task"
    ),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result
)


with GestureRecognizer.create_from_options(options) as recognizer:
    stream_webcam(recognizer)
