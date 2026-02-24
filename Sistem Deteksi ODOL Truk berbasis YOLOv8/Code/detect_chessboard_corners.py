import cv2

# ===============================
# PARAMETER
# ===============================
CHESSBOARD_SIZE = (9, 6)  # inner corners
CAMERA_ID = 0
WIDTH = 1280
HEIGHT = 720

cap = cv2.VideoCapture(CAMERA_ID)

# SET RESOLUSI WEBCAM
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# CEK RESOLUSI AKTUAL
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"🎥 Resolusi kamera: {actual_width} x {actual_height}")

print("🔍 DETEKSI SUDUT CHESSBOARD")
print("Tekan [Q] untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca kamera")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    ret_cb, corners = cv2.findChessboardCorners(
        gray,
        CHESSBOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH +
        cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if ret_cb:
        cv2.drawChessboardCorners(frame, CHESSBOARD_SIZE, corners, ret_cb)
        cv2.putText(frame,
                    "Chessboard DETECTED",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2)
    else:
        cv2.putText(frame,
                    "Chessboard NOT detected",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    2)

    cv2.imshow("Chessboard Detection (1280x720)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()