import cv2
import os

# ===============================
# SETUP
# ===============================
SAVE_DIR = "images"
CAMERA_ID = 0
WIDTH = 1280
HEIGHT = 720

os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(CAMERA_ID)

# SET RESOLUSI WEBCAM
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# CEK RESOLUSI AKTUAL
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"🎥 Resolusi kamera: {actual_width} x {actual_height}")

count = 0

print("📸 PROGRAM PENGAMBILAN FOTO CHESSBOARD")
print("Tekan [SPACE] untuk ambil foto")
print("Tekan [Q] untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca kamera")
        break

    cv2.putText(frame,
                f"Captured: {count}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    cv2.imshow("Capture Chessboard (1280x720)", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 32:  # SPACE
        filename = f"{SAVE_DIR}/chessboard_{count:02d}.jpg"
        cv2.imwrite(filename, frame)
        print(f"✅ Foto disimpan: {filename}")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()