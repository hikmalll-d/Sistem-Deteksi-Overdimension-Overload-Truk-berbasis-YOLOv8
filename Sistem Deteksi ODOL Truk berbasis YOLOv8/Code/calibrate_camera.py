import cv2
import numpy as np
import glob
import os

# ===============================
# PARAMETER CHESSBOARD
# ===============================
CHESSBOARD_SIZE = (9, 6)     # inner corners
SQUARE_SIZE = 80.0           # mm

# ===============================
# MODEL 3D CHESSBOARD (WORLD)
# ===============================
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0],
                       0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []   # 3D points
imgpoints = []   # 2D points

# ===============================
# LOAD FOTO KALIBRASI
# ===============================
image_path = "images/*.jpg"
images = glob.glob(image_path)

total_images = len(images)
success_count = 0

print("📸 PROGRAM KALIBRASI KAMERA")
print(f"📂 Folder data      : {image_path}")
print(f"🖼️ Total gambar     : {total_images}\n")

# ===============================
# PROSES DETEKSI CHESSBOARD
# ===============================
for fname in images:
    img = cv2.imread(fname)

    if img is None:
        print(f"❌ Gagal membaca file: {fname}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(
        gray,
        CHESSBOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH +
        cv2.CALIB_CB_FAST_CHECK +
        cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS +
                    cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        corners2 = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

        objpoints.append(objp)
        imgpoints.append(corners2)
        success_count += 1

        cv2.drawChessboardCorners(img, CHESSBOARD_SIZE, corners2, ret)
        cv2.imshow("Kalibrasi Kamera", img)
        cv2.waitKey(200)
    else:
        print(f"❌ Chessboard tidak terdeteksi: {fname}")

cv2.destroyAllWindows()

# ===============================
# LAPORAN DATA
# ===============================
failed_count = total_images - success_count

print("\n📊 LAPORAN DATA KALIBRASI")
print(f"✔ Sukses : {success_count}")
print(f"✖ Gagal  : {failed_count}")

if success_count < 10:
    print("⚠️ WARNING: Jumlah gambar sukses < 10 (hasil tidak stabil)")

# ===============================
# PROSES KALIBRASI
# ===============================
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)

# ===============================
# HITUNG REPROJECTION ERROR
# ===============================
total_error = 0

for i in range(len(objpoints)):
    imgpoints2, _ = cv2.projectPoints(
        objpoints[i],
        rvecs[i],
        tvecs[i],
        camera_matrix,
        dist_coeffs
    )

    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
    total_error += error

mean_error = total_error / len(objpoints)

# ===============================
# SIMPAN HASIL
# ===============================
os.makedirs("hasil_kalibrasi", exist_ok=True)

np.save("hasil_kalibrasi/camera_matrix.npy", camera_matrix)
np.save("hasil_kalibrasi/dist_coeffs.npy", dist_coeffs)

# ===============================
# OUTPUT FINAL
# ===============================
print("\n✅ KALIBRASI SELESAI")
print("📐 Camera Matrix:\n", camera_matrix)
print("\n📏 Distortion Coeff:\n", dist_coeffs)
print(f"\n🎯 Mean Reprojection Error: {mean_error:.4f} pixel")

if mean_error < 0.5:
    print("🟢 Kualitas kalibrasi SANGAT BAIK")
elif mean_error < 1.0:
    print("🟡 Kualitas kalibrasi BAIK")
else:
    print("🔴 Kualitas kalibrasi KURANG BAIK")
