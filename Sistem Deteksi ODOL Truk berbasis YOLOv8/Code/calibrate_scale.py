import cv2
import numpy as np

# ===============================
# HASIL KALIBRASI TERBARU
# ===============================
camera_matrix = np.array([
    [4.66835904e+03, 0.00000000e+00, 6.43109368e+02],
    [0.00000000e+00, 4.77448941e+03, 2.93420908e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

dist_coeffs = np.array([
    [-3.10721031e-01, 1.20145611e+02,
     1.49076500e-02, 1.28490979e-02,
     -4.60528938e+03]
], dtype=np.float32)

# ===============================
# PARAMETER CHESSBOARD
# ===============================
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE_CM = 8.0
NUM_SQUARES = 8   # ukur 8 kotak

# ===============================
# WEBCAM (1280x720)
# ===============================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()
if not ret:
    print("❌ Kamera tidak terbaca")
    cap.release()
    exit()

h, w = frame.shape[:2]
print(f"Resolusi kamera: {w} x {h}")

new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (w, h), 0, (w, h)
)

print("📐 KALIBRASI SKALA (1280x720)")
print("Tekan [S] saat chessboard DIAM & TERDETEKSI")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.undistort(
        frame, camera_matrix, dist_coeffs, None, new_camera_matrix
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE)

    if found:
        corners = cv2.cornerSubPix(
            gray, corners, (11,11), (-1,-1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        cv2.drawChessboardCorners(frame, CHESSBOARD_SIZE, corners, found)
        cv2.putText(frame, "Chessboard detected",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Scale Calibration", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and found:
        p1 = corners[0][0]
        p2 = corners[NUM_SQUARES][0]

        pixel_distance = np.linalg.norm(p1 - p2)
        real_distance_cm = NUM_SQUARES * SQUARE_SIZE_CM
        scale = real_distance_cm / pixel_distance

        print("\n✅ HASIL KALIBRASI SKALA")
        print(f"Pixel distance : {pixel_distance:.2f} px")
        print(f"Real distance  : {real_distance_cm:.2f} cm")
        print(f"Scale          : {scale:.6f} cm/pixel")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
