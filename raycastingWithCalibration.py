from ultralytics import YOLO
import cv2
import math
import numpy as np
import pickle

# === CONFIGURATION ===
INTRINSICS_FILE   = "cameraMatrix.pkl"
DIST_COEFFS_FILE  = "dist.pkl"
IMAGE_PATH        = "images/30.jpg"
YOLO_MODEL        = "yolov8m.pt"
TARGET_CLASS      = "car"
CONF_THRESH       = 0.5

# YOUR CAMERA SETUP
CAMERA_HEIGHT     = 6      # meters above ground
CAMERA_PITCH_DEG  = 30   # degrees down from horizontal
STRIP_SIZE        = 5        # odd number of vertical samples
RAY_EPS           = 1e-3     # skip rays with |ray[1]| < RAY_EPS

# — load calibration —
with open(INTRINSICS_FILE, "rb") as f:
    K = pickle.load(f)
with open(DIST_COEFFS_FILE, "rb") as f:
    dist = pickle.load(f)
fx, fy = K[0,0], K[1,1]
cx, cy = K[0,2], K[1,2]

# — build pitch rotation only —
p = math.radians(CAMERA_PITCH_DEG)
R_pitch = np.array([
    [1,            0,           0],
    [0, math.cos(p), -math.sin(p)],
    [0, math.sin(p),  math.cos(p)],
])

# — load & undistort image —
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Could not load {IMAGE_PATH}")
H, W = img.shape[:2]

# full-image undistort (optional)
newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (W,H), 1, (W,H))
img = cv2.undistort(img, K, dist, None, newK)
x,y,w2,h2 = roi
img = img[y:y+h2, x:x+w2]
K = newK; fx,fy = K[0,0],K[1,1]; cx,cy = K[0,2],K[1,2]
H, W = img.shape[:2]

# — YOLO detect —
model    = YOLO(YOLO_MODEL)
name2id  = {v:k for k,v in model.names.items()}
CLASS_ID = name2id[TARGET_CLASS]
results  = model.predict(img, device="cpu")[0]

# — helpers —
def undistort_pt(u, v):
    """Return undistorted pixel coordinates (u_d, v_d)."""
    pt = np.array([[[u, v]]], dtype=np.float32)
    return cv2.undistortPoints(pt, K, dist, P=K)[0,0]

def backproject_ray(u, v):
    """Back-project undistorted pixel into a camera ray in world coords."""
    x_n = (u - cx) / fx
    y_n = -(v - cy) / fy
    d   = np.array([x_n, y_n, 1.0], dtype=float)
    d  /= np.linalg.norm(d)
    return R_pitch @ d

def intersect_ground_and_distance(ray):
    """Intersect ray from camera height with ground plane and return horizontal distance."""
    # ray origin = (0, CAMERA_HEIGHT, 0)
    # plane Y=0 → CAMERA_HEIGHT + t*ray[1] = 0 → t = -CAMERA_HEIGHT/ray[1]
    if abs(ray[1]) < RAY_EPS:
        return None
    t = -CAMERA_HEIGHT / ray[1]
    P = ray * t  # world coords of intersection
    return math.hypot(P[0], P[2])  # √(X² + Z²)

# — run ray-casting per detection —
half = STRIP_SIZE // 2
for box in results.boxes:
    conf = float(box.conf[0]); cls = int(box.cls[0])
    if conf < CONF_THRESH or cls != CLASS_ID:
        continue

    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
    xc, yb      = (x1+x2)/2, y2

    dists = []
    for v in np.linspace(yb-half, yb+half, STRIP_SIZE):
        u_d, v_d = undistort_pt(xc, v)
        ray      = backproject_ray(u_d, v_d)
        d_ground = intersect_ground_and_distance(ray)
        if d_ground is not None:
            dists.append(d_ground)

    if dists:
        distance, mode = float(np.median(dists)), "ray"
    else:
        distance, mode = float("inf"), "no valid rays"

    # draw & label
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
    txt = f"{distance:.2f} m ({mode})"
    cv2.putText(img, txt, (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    print(f"[{mode}] Car@({xc:.1f},{yb:.1f}) → {distance:.2f} m")

# — save & show —
out_path = "rayresults/raycasting_ground_dist30_fixed.png"
cv2.imwrite(out_path, img)
print(f"Result saved to {out_path}")
cv2.imshow("Ray-Casting (ground‐plane distance)", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
