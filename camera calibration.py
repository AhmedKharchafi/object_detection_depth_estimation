import cv2
import numpy as np
import glob
import pickle
import os

# ——— 1) SETTINGS ———
IMAGE_DIR    = "C:/Users/AHMED/Desktop/CameraCalibration/images"
CHESSBOARD   = (9, 6)      # inner corners (adjust to your board)
SQUARE_SIZE  = 0.02        # 20 mm squares → 0.02 m
CALIB_FLAGS  = cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_THIN_PRISM_MODEL
CRITERIA     = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

# ——— 2) GATHER IMAGE FILES ———
patterns = ["*.jpg", "*.jpeg", "*.png"]
files = []
for p in patterns:
    files += glob.glob(os.path.join(IMAGE_DIR, p))
print(f"🔍 Found {len(files)} images for calibration.")
if not files:
    raise RuntimeError(f"No images found in {IMAGE_DIR}—check path & extensions")

# ——— 3) FIND CORNERS ———
objp = np.zeros((CHESSBOARD[1]*CHESSBOARD[0], 3), np.float32)
objp[:,:2] = np.mgrid[0:CHESSBOARD[0], 0:CHESSBOARD[1]].T.reshape(-1,2) * SQUARE_SIZE

objpoints = []
imgpoints = []
for fname in files:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(
        gray, CHESSBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not ret:
        print(f"⚠️  Chessboard NOT found in {os.path.basename(fname)}")
        continue

    corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), CRITERIA)
    objpoints.append(objp)
    imgpoints.append(corners2)

    vis = cv2.drawChessboardCorners(img, CHESSBOARD, corners2, ret)
    cv2.imshow("Corners", vis)
    cv2.waitKey(200)

cv2.destroyAllWindows()
print(f"✅ Detected corners in {len(objpoints)} / {len(files)} images")
if len(objpoints) < 5:
    raise RuntimeError("Not enough valid views (<5)—try more/better photos")

# ——— 4) CALIBRATE CAMERA ———
h, w = gray.shape
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, (w, h), None, None, flags=CALIB_FLAGS
)
print(f"🏁 RMS reprojection error: {ret:.6f}")

# save intrinsics
with open("cameraMatrix.pkl", "wb") as f:
    pickle.dump(K, f)
with open("dist.pkl", "wb") as f:
    pickle.dump(dist, f)
print("💾 Saved cameraMatrix.pkl & dist.pkl")

# ——— 5) VERIFY & SAVE UNDISTORTED IMAGE ———
test_path = files[0]
test_img = cv2.imread(test_path)
undistorted = cv2.undistort(test_img, K, dist, None, K)

# save the undistorted image
base = os.path.basename(test_path)
out_path = os.path.join(IMAGE_DIR, f"undistorted_{base}")
cv2.imwrite(out_path, undistorted)
print(f"✅ Saved undistorted image to {out_path}")

# optionally display
cv2.imshow("Original", test_img)
cv2.imshow("Undistorted", undistorted)
cv2.waitKey(0)
cv2.destroyAllWindows()


