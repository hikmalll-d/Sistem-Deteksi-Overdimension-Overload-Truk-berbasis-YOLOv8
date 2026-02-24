import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# HASIL KALIBRASI KAMERA
# ===============================
camera_matrix = np.array([
    [4.66835904e+03, 0.00000000e+00, 6.43109368e+02],
    [0.00000000e+00, 4.77448941e+03, 2.93420908e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

dist_coeffs = np.array([
    -3.10721031e-01,
     1.20145611e+02,
     1.49076500e-02,
     1.28490979e-02,
    -4.60528938e+03
], dtype=np.float32)

# ===============================
# FUNGSI GRID
# ===============================
def draw_grid(img, step=80):
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (0, 255, 0), 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (0, 255, 0), 1)
    return img

# ===============================
# SETUP KAMERA
# ===============================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()
if not ret:
    print("❌ Kamera tidak terbaca")
    exit()

h, w = frame.shape[:2]

# ===============================
# OPTIMAL CAMERA MATRIX
# ===============================
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix,
    dist_coeffs,
    (w, h),
    alpha=1,
    newImgSize=(w, h)
)

print("📷 Program aktif")
print("[G] Grafik Before vs After Kalibrasi")
print("[Q] Keluar")

# ===============================
# LOOP KAMERA
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    undistorted = cv2.undistort(
        frame,
        camera_matrix,
        dist_coeffs,
        None,
        new_camera_matrix
    )

    x, y, w_roi, h_roi = roi
    undistorted = undistorted[y:y+h_roi, x:x+w_roi]

    orig_grid = draw_grid(frame.copy())
    undist_grid = draw_grid(undistorted.copy())

    orig_grid = cv2.resize(orig_grid, (640, 360))
    undist_grid = cv2.resize(undist_grid, (640, 360))

    comparison = np.hstack((orig_grid, undist_grid))

    cv2.putText(comparison, "BEFORE (DISTORTED)", (140, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(comparison, "AFTER (UNDISTORTED)", (800, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Before vs After Calibration", comparison)

    key = cv2.waitKey(1) & 0xFF

    # ===============================
    # GRAFIK BEFORE vs AFTER
    # ===============================
    if key == ord('g'):
        print("📊 Menampilkan grafik perbandingan...")

        # Titik sampling grid
        points = np.array([
            [x, y]
            for x in range(0, w, 120)
            for y in range(0, h, 120)
        ], dtype=np.float32).reshape(-1, 1, 2)

        # BEFORE (tidak dikoreksi)
        shift_before = np.zeros(len(points))

        # AFTER (hasil undistort)
        undist_pts = cv2.undistortPoints(
            points,
            camera_matrix,
            dist_coeffs,
            P=camera_matrix
        )

        shift_after = np.linalg.norm(
            undist_pts.reshape(-1, 2) - points.reshape(-1, 2),
            axis=1
        )

        # ===============================
        # PLOT
        # ===============================
        plt.figure(figsize=(8,4))
        plt.hist(shift_before, bins=10, alpha=0.6, label="Before Calibration")
        plt.hist(shift_after, bins=40, alpha=0.6, label="After Calibration")

        plt.title("Perbandingan Distorsi Kamera\nBefore vs After Kalibrasi")
        plt.xlabel("Pergeseran Pixel")
        plt.ylabel("Jumlah Titik")
        plt.legend()
        plt.grid(True)
        plt.show()

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
