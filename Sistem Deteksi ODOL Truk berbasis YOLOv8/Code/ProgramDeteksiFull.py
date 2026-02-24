import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import os

# ==================================================
# FUNGSI TANGGAL & WAKTU INDONESIA
# ==================================================
def datetime_indonesia():
    bulan = [
        "Januari", "Februari", "Maret", "April",
        "Mei", "Juni", "Juli", "Agustus",
        "September", "Oktober", "November", "Desember"
    ]
    now = datetime.now()
    return f"{now.day} {bulan[now.month-1]} {now.year} | {now.strftime('%H:%M:%S')}"

# ==================================================
# CLASS DETECTOR
# ==================================================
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
        # SKALA PIXEL → CM (DIPISAH)
        # ===============================
        self.SCALE_LENGTH_CM_PER_PIXEL = 0.4993
        self.SCALE_HEIGHT_CM_PER_PIXEL = 0.75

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
        # FOLDER SCREENSHOT
        # ===============================
        os.makedirs("screenshoot_overdimension", exist_ok=True)

        print("✅ Initialization complete!")

    # ==================================================
    # UNDISTORT FRAME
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
        return cv2.undistort(frame, self.camera_matrix, self.dist_coeffs, None, new_camera_matrix)

    # ==================================================
    # CEK OVERDIMENSION + UKUR PAYLOAD
    # ==================================================
    def check_overdimension(self, detections):
        y_top_truck = None
        payload_box = None
        x_truck_right = None

        is_overdimension = False
        payload_measurement = None

        if detections and len(detections[0].boxes) > 0:
            for box in detections[0].boxes:
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id].lower().replace("_", " ")

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # ===============================
                # STATUS OVERDIMENSION
                # ===============================
                if class_name == "payload":
                    payload_box = (x1, y1, x2, y2)
                    is_overdimension = True  # <<< JANGAN DIUBAH

                elif class_name in ["full body", "body truck"]:
                    y_top_truck = y1
                    x_truck_right = x2

        # ===============================
        # PERHITUNGAN TAMBAHAN (TIDAK PENGARUH STATUS)
        # ===============================
        if payload_box and y_top_truck is not None and x_truck_right is not None:
            x1, y1, x2, y2 = payload_box

            # Tinggi muatan
            height_px = y_top_truck - y1

            # Panjang muatan (payload vs body truck)
            length_px = abs(x2 - x_truck_right)

            payload_measurement = {
                "height_cm": height_px * self.SCALE_HEIGHT_CM_PER_PIXEL,
                "length_cm": length_px * self.SCALE_LENGTH_CM_PER_PIXEL,
                "y_payload": y1,
                "y_truck": y_top_truck,
                "x_payload_right": x2,
                "x_truck_right": x_truck_right
            }

        return is_overdimension, payload_measurement

    # ==================================================
    # GAMBAR DETEKSI + INFO UKUR
    # ==================================================
    def draw_detections(self, frame, detections, is_overdimension, payload_measurement):
        annotated = frame.copy()

        # ===============================
        # DRAW BOX DETEKSI
        # ===============================
        if detections and len(detections[0].boxes) > 0:
            for box in detections[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                class_id = int(box.cls[0])

                class_name_raw = self.model.names[class_id]
                class_name = class_name_raw.lower().replace("_", " ")
                color = self.colors.get(class_name, (0, 255, 255))

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    f"{class_name_raw}: {conf:.2f}",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

        # ===============================
        # GARIS & TEKS UKUR
        # ===============================
        if payload_measurement:
            cv2.line(
                annotated,
                (payload_measurement["x_payload_right"], payload_measurement["y_truck"] + 10),
                (payload_measurement["x_truck_right"], payload_measurement["y_truck"] + 10),
                (255, 255, 255),
                2
            )

            cv2.putText(
                annotated,
                f"L Overload: {payload_measurement['length_cm']:.1f} cm",
                (payload_measurement["x_truck_right"] - 150, payload_measurement["y_truck"] + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            cv2.putText(
                annotated,
                f"H Overload: {payload_measurement['height_cm']:.1f} cm",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # ===============================
        # STATUS
        # ===============================
        status_text = "OVERDIMENSION" if is_overdimension else "NORMAL"
        status_color = (0, 0, 255) if is_overdimension else (0, 255, 0)

        cv2.rectangle(annotated, (10, 10), (340, 60), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (340, 60), status_color, 2)
        cv2.putText(
            annotated,
            f"Status: {status_text}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )

        cv2.putText(
            annotated,
            f"Tanggal & Waktu : {datetime_indonesia()}",
            (10, annotated.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # ===============================
        # SCREENSHOT OTOMATIS
        # ===============================
        if is_overdimension:
            filename = f"screenshoot_overdimension/{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, annotated)

        return annotated

    # ==================================================
    # MAIN LOOP
    # ==================================================
    def run(self, confidence_threshold=0.5):
        print("▶ Running detection (Press Q to quit)")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = self.undistort_frame(frame)
            results = self.model(frame, conf=confidence_threshold, verbose=False)

            is_overdimension, payload_measurement = self.check_overdimension(results)
            annotated = self.draw_detections(frame, results, is_overdimension, payload_measurement)

            cv2.imshow("Overdimension Truck Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print("⛔ Detection stopped.")

# ==================================================
# ENTRY POINT
# ==================================================
def main():
    detector = OverdimensionTruckDetector(
        model_path="bestOverdimensionDetection.pt",
        camera_index=0
    )
    detector.run(confidence_threshold=0.5)

if __name__ == "__main__":
    main()
