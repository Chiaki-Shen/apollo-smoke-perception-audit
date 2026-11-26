import os
import numpy as np, cv2, torch

MODEL = os.environ.get("SMOKE_MODEL", "/home/a/apollo/modules/perception/data/models/smoke_torch/smoke_libtorch_model.pth")
ROOT  = os.environ.get("KITTI_ROOT", "/home/a/apollo/data/kitti/data_object_image_2/training")
_std = np.array([0.229, 0.224, 0.225], np.float32)
_model = None

def model():
    global _model
    if _model is None:
        _model = torch.jit.load(MODEL, map_location="cuda").eval()
    return _model

def read_p2(idx):
    for line in open(f"{ROOT}/calib/{idx}.txt"):
        if line.startswith("P2:"):
            return np.array(line.split()[1:], np.float32).reshape(3, 4)

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0

def gt_cars(idx):
    boxes = []
    for line in open(f"{ROOT}/label_2/{idx}.txt"):
        p = line.split()
        if p[0] != "Car":
            continue
        trunc, occ = float(p[1]), int(p[2])
        box = [float(v) for v in p[4:8]]
        if box[3] - box[1] >= 25 and occ <= 1 and trunc <= 0.3:
            boxes.append(box)
    return boxes

def prep(raw, P2, bgr=False, letterbox=True):
    h, w = raw.shape[:2]
    img = raw if bgr else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    K3 = P2[:, :3].copy()
    H, pad = h, 0
    if letterbox:
        H = int(round(w / 1.5))
        pad = (H - h) // 2
        canvas = np.zeros((H, w, 3), np.uint8)
        canvas[pad:pad + h] = img
        img = canvas
        K3[1, 2] += pad
    x = cv2.resize(img, (960, 640)).astype(np.float32) / 255.0 / _std
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).cuda()
    K = torch.from_numpy(np.linalg.inv(K3).astype(np.float32)).unsqueeze(0).cuda()
    ratio = torch.tensor([[4 * w / 960, 4 * H / 640]], dtype=torch.float32).cuda()
    return x, K, ratio, pad

def detect(raw, P2, bgr=False, letterbox=True):
    x, K, ratio, pad = prep(raw, P2, bgr, letterbox)
    with torch.no_grad():
        out, _ = model()(x, (K, ratio))
    out = out.cpu().numpy()
    shift = np.array([0, pad, 0, pad], np.float32)
    return [(int(r[0]), r[2:6] - shift, float(r[13])) for r in out]
