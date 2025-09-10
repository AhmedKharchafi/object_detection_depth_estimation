from ultralytics import YOLO
import cv2
import math
import numpy as np
import pickle

# === CONFIGURATION ===
INTRINSICS_FILE   = "cameraMatrix.pkl"
DIST_COEFFS_FILE  = "dist.pkl"
IMAGE_PATH        = "images/33.jpg"
YOLO_MODEL        = "yolov8m.pt"
TARGET_CLASS      = "car"
CONF_THRESH       = 0.5
UNDISTORT         = True

# Your real setup
CAMERA_HEIGHT     = 8.6 # in meters
CAMERA_PITCH_DEG  = 19# camera tilt downward (degrees)

# === LOAD CALIBRATION ===
with open(INTRINSICS_FILE, "rb") as f:
    K = pickle.load(f)
with open(DIST_COEFFS_FILE, "rb") as f:
    dist = pickle.load(f)

fx, fy = K[0,0], K[1,1]
cx, cy = K[0,2], K[1,2]

print(f"Loaded intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

# === LOAD IMAGE ===
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")
H, W = img.shape[:2]

if UNDISTORT:
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (W,H), 1, (W,H))
    img = cv2.undistort(img, K, dist, None, newK)
    x, y, w2, h2 = roi
    img = img[y:y+h2, x:x+w2]

# === COMPUTE VERTICAL FOV ===
fov_v_rad = 2 * math.atan(H / (2 * fy))  # in radians

# === LOAD YOLO MODEL ===
model   = YOLO(YOLO_MODEL)
name2id = {v:k for k,v in model.names.items()}
CAR_ID  = name2id.get(TARGET_CLASS, None)

results = model.predict(img, device="cpu")[0]

# === ESTIMATE DISTANCE FOR EACH CAR ===
CAMERA_PITCH_RAD = math.radians(CAMERA_PITCH_DEG)

for box in results.boxes:
    conf = float(box.conf[0])
    cls  = int(box.cls[0])
    if conf < CONF_THRESH or cls != CAR_ID:
        continue

    # Bounding box
    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
    xc = (x1 + x2) / 2
    yb = y2  # bottom of the box

    # Angle α from image center to bottom of object
    dy = yb - cy
    alpha_rad = fov_v_rad * (dy / H)

    # Total angle from horizontal
    total_angle_rad = CAMERA_PITCH_RAD + alpha_rad

    # Trigonometric distance
    if math.tan(total_angle_rad) != 0:
        distance = CAMERA_HEIGHT / math.tan(total_angle_rad)
    else:
        distance = float('inf')

    # Draw and annotate
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
    txt = f"{distance:.2f} m" if distance != float("inf") else "∞"
    cv2.putText(img, txt, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255,255,255), 2)

    print(f"Car@({xc:.1f},{yb:.1f}) dist={distance:.2f} m")

# === SAVE & DISPLAY ===
cv2.imwrite("trigoresults/result33_trig.png", img)
cv2.imshow("Distance Estimation19 (Trigonometry)", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
