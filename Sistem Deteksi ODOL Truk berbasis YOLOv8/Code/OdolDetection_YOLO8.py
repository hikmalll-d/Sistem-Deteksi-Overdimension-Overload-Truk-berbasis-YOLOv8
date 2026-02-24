import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import os
import time


# ==================================================
# FUNGSI TANGGAL & WAKTU BAHASA INDONESIA
# ==================================================
def datetime_indonesia():
    bulan = [
        "Januari", "Februari", "Maret", "April",
        "Mei", "Juni", "Juli", "Agustus",
        "September", "Oktober", "November", "Desember"
    ]
    now = datetime.now()
    return f"{now.day} {bulan[now.month - 1]} {now.year} | {now.strftime('%H:%M:%S')}"


class OverdimensionTruckDetector:
    def __init__(self, model_path='best.pt', camera_index=0):
        print("🔄 Loading YOLOv8 model...")
        self.model = YOLO(model_path)

        # ===============================
        # SETUP KAMERA
        # ===============================
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # ===============================
        # HASIL KALIBRASI KAMERA
        # ===============================
        self.camera_matrix = np.array([
            [4.66835904e+03, 0.0, 6.43109368e+02],
            [0.0, 4.77448941e+03, 2.93420908e+02],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        self.dist_coeffs = np.array([
            [-3.10721031e-01, 1.20145611e+02,
             1.49076500e-02, 1.28490979e-02,
             -4.60528938e+03]
        ], dtype=np.float32)

        # ===============================
        # KONVERSI PIXEL → CM (JARAK 7 M)
        # ===============================
        self.SCALE_CM_PER_PIXEL = 0.4993

        # ===============================
        # WARNA CLASS
        # ===============================
        self.colors = {
            'head truck': (255, 0, 0),
            'body truck': (0, 255, 0),
            'payload': (0, 0, 255),
            'full body': (255, 255, 0)
        }

        # ===============================
        # SCREENSHOT SETUP
        # ===============================
        self.screenshot_dir = "screenshots"
        os.makedirs(self.screenshot_dir, exist_ok=True)
        self.screenshot_count = 0

        # ===============================
        # FPS SETUP
        # ===============================
        self.prev_time = time.time()
        self.fps = 0

        print("✅ Initialization complete!")

    # ==================================================
    # HILANGKAN DISTORSI KAMERA
    # ==================================================
    def undistort_frame(self, frame):
        h, w = frame.shape[:2]
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix,
            self.dist_coeffs,
            (w, h),
            1,
            (w, h)
        )

        return cv2.undistort(
            frame,
            self.camera_matrix,
            self.dist_coeffs,
            None,
            new_camera_matrix
        )

    # ==================================================
    # CEK OVERDIMENSION + UKUR PAYLOAD
    # ==================================================
    def check_overdimension(self, detections):
        detected_classes = []
        payload_measurement = None
        is_overdimension = False

        if detections and len(detections[0].boxes) > 0:
            for box in detections[0].boxes:
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id].lower().replace("_", " ")

                detected_classes.append(class_name)

                if class_name == "payload":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    height_px = y2 - y1
                    length_px = x2 - x1

                    payload_measurement = {
                        "height_cm": height_px * self.SCALE_CM_PER_PIXEL,
                        "length_cm": length_px * self.SCALE_CM_PER_PIXEL
                    }

                    is_overdimension = True

        return is_overdimension, detected_classes, payload_measurement

    # ==================================================
    # GAMBAR DETEKSI + FPS + STATUS
    # ==================================================
    def draw_detections(self, frame, detections, is_overdimension, payload_measurement):
        annotated = frame.copy()

        # ================= FPS =================
        curr_time = time.time()
        self.fps = 1 / (curr_time - self.prev_time) if curr_time != self.prev_time else 0
        self.prev_time = curr_time

        cv2.putText(
            annotated,
            f"FPS: {self.fps:.1f}",
            (annotated.shape[1] - 150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        if detections and len(detections[0].boxes) > 0:
            for box in detections[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                class_id = int(box.cls[0])

                class_name_raw = self.model.names[class_id]
                class_name = class_name_raw.lower().replace("_", " ")
                color = self.colors.get(class_name, (0, 255, 255))

                # ================= PAYLOAD =================
                if class_name == "payload" and payload_measurement:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                    label = f"PAYLOAD {conf:.2f}"
                    text1 = f"H: {payload_measurement['height_cm']:.1f} cm"
                    text2 = f"L: {payload_measurement['length_cm']:.1f} cm"

                    (tw1, th1), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    (tw2, th2), _ = cv2.getTextSize(text1, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    (tw3, th3), _ = cv2.getTextSize(text2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

                    box_h = th1 + th2 + th3 + 20
                    box_w = max(tw1, tw2, tw3) + 10

                    cv2.rectangle(
                        annotated,
                        (x1, y1 - box_h),
                        (x1 + box_w, y1),
                        color,
                        -1
                    )

                    y_text = y1 - 8
                    cv2.putText(annotated, label, (x1 + 5, y_text),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    cv2.putText(annotated, text1, (x1 + 5, y_text - th1 - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    cv2.putText(annotated, text2, (x1 + 5, y_text - th1 - th2 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                else:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated, f"{class_name_raw}: {conf:.2f}",
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # ================= STATUS =================
        status_text = "OVERDIMENSION" if is_overdimension else "NORMAL"
        status_color = (0, 0, 255) if is_overdimension else (0, 255, 0)

        cv2.rectangle(annotated, (10, 10), (300, 60), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (300, 60), status_color, 2)
        cv2.putText(annotated, f"Status: {status_text}",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        # ================= TANGGAL & WAKTU =================
        cv2.putText(
            annotated,
            f"Tanggal & Waktu : {datetime_indonesia()}",
            (10, annotated.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return annotated

    # ==================================================
    # MAIN LOOP
    # ==================================================
    def run(self, confidence_threshold=0.4):
        print("▶ Running detection")
        print("   Q : Quit")
        print("   S : Screenshot")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = self.undistort_frame(frame)

            results = self.model(
                frame,
                conf=confidence_threshold,
                imgsz=1280,
                verbose=False
            )

            is_overdimension, _, payload_measurement = \
                self.check_overdimension(results)

            annotated = self.draw_detections(
                frame, results, is_overdimension, payload_measurement
            )

            cv2.imshow("Overdimension Truck Detection", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            elif key == ord('s'):
                self.screenshot_count += 1
                filename = f"OD_{self.screenshot_count}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                path = os.path.join(self.screenshot_dir, filename)
                cv2.imwrite(path, annotated)
                print(f"📸 Screenshot saved: {path}")

        self.cap.release()
        cv2.destroyAllWindows()
        print("⛔ Detection stopped.")


# ==================================================
# ENTRY POINT
# ==================================================
def main():
    model_path = "bestOverdimensionDetection.pt"

    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        return

    detector = OverdimensionTruckDetector(
        model_path=model_path,
        camera_index=0
    )
    detector.run()


if __name__ == "__main__":
    main()
