"""
Side-by-side comparison of two patch-placement methods, applying the FULL
production augmentation pipeline (depth band, F4/F5 projection, road mask,
IoMin vs existing sparse GT) for both methods.

  v1 current:  reuse source patch's Y after cam(src) -> lidar -> cam(tgt) transform.
  v2 proposed: place patch so its signed distance to the *target* ground plane
               equals its signed distance to the *source* ground plane.

For each sample we share patch, target scene, and (dx, dz) between v1 and v2,
and emit the comparison only when both methods pass every gate.

Covers Car / Pedestrian / Cyclist with per-class road constraints.
"""
import os
import re
import sys
import glob
import copy
import argparse
import random
import numpy as np
import cv2

PROJECT_ROOT = "/data/jun3700/repos/mono/SAOD++/only_patch/multiclass_diverse_enhance_0"
sys.path.insert(0, PROJECT_ROOT)
from lib.datasets.kitti.kitti_utils import Object3d, Calibration

# ---------- Paths (canonical: /data3 is on the GPU-node SSD; run via srun) ----------
KITTI_ROOT = "/data3/local_datasets/KITTI/object/training"
IMAGE_DIR = os.path.join(KITTI_ROOT, "image_2")
CALIB_DIR = os.path.join(KITTI_ROOT, "calib")
ROAD_MASK_DIR = os.path.join(KITTI_ROOT, "road_masks")
TRAIN_SPLIT = "/data3/local_datasets/KITTI/object/ImageSets/train.txt"

PATCH_ROOT = os.path.join(KITTI_ROOT, "30/patch")
PATCH_LABEL_ROOT = os.path.join(KITTI_ROOT, "30/labels_patch")
SPARSE_LABEL_DIR = os.path.join(KITTI_ROOT, "30/pct_30")
PLANE_DIR = "/data/jun3700/data/planes"

# ---------- Gates (match production augmentor) ----------
ROAD_OVERLAP_RATIO = 0.5
IOMIN_THRESHOLD = 0.3
DEPTH_MIN, DEPTH_MAX = 5.0, 65.0
MAX_OFFSET_TRIES = 80   # (patch, dx, dz) attempts per (scene, class) sample

CLASSES = ["Car", "Pedestrian", "Cyclist"]
ROAD_CONSTRAINT = {"Car": "on_road", "Pedestrian": "off_road", "Cyclist": "any"}
WRITELIST = {"Car", "Pedestrian", "Cyclist"}  # for sparse-GT loader


# ---------- Plane utils ----------
def load_plane(scene_id):
    p = os.path.join(PLANE_DIR, f"{scene_id}.txt")
    with open(p) as f:
        last = f.readlines()[-1].strip()
    return np.array([float(v) for v in last.split()], dtype=np.float32)


def signed_dist_to_plane(plane, p3):
    a, b, c, d = plane
    n = np.array([a, b, c], dtype=np.float64)
    return float((n @ np.asarray(p3, dtype=np.float64) + d) / np.linalg.norm(n))


def y_at_height_above_plane(plane, x, z, h):
    a, b, c, d = plane
    norm_n = np.sqrt(a * a + b * b + c * c)
    return float((h * norm_n - a * x - c * z - d) / b)


# ---------- IO helpers ----------
def extract_scene_id(fname):
    m = re.search(r"(\d{6})", os.path.basename(fname))
    return m.group(1) if m else None


def load_patch_rgba(p):
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    elif img.shape[2] == 4:
        r, g, b_, a = cv2.split(img)
        img = cv2.merge([b_, g, r, a])
    return img


def list_valid_patches_by_class():
    """Per-class layout: PATCH_ROOT/<lower>/<base>.png + PATCH_LABEL_ROOT/<lower>/<base>.txt."""
    by_cls = {c: [] for c in CLASSES}
    for cls in CLASSES:
        sub = cls.lower()
        files = sorted(glob.glob(os.path.join(PATCH_LABEL_ROOT, sub, "*.txt")))
        for lab in files:
            try:
                with open(lab) as f:
                    line = f.readline().strip()
                if not line:
                    continue
                obj = Object3d(line)
                if obj.cls_type != cls:
                    continue
                if obj.trucation != 0.0 or obj.occlusion != 0:
                    continue
                if not (2.0 <= obj.pos[2] < 65.0):
                    continue
                if obj.level_str not in ("Easy", "Moderate", "Hard"):
                    continue
                base = os.path.splitext(os.path.basename(lab))[0]
                p_img = os.path.join(PATCH_ROOT, sub, f"{base}.png")
                if os.path.exists(p_img):
                    by_cls[cls].append(p_img)
            except Exception:
                continue
    return by_cls


def get_patch_obj(patch_path):
    sub = os.path.basename(os.path.dirname(patch_path))
    base = os.path.splitext(os.path.basename(patch_path))[0]
    p = os.path.join(PATCH_LABEL_ROOT, sub, f"{base}.txt")
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                return Object3d(line)
    return None


def load_sparse_gt_bboxes(scene_id):
    p = os.path.join(SPARSE_LABEL_DIR, f"{scene_id}.txt")
    if not os.path.exists(p):
        return []
    out = []
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = Object3d(line)
                if obj.cls_type in WRITELIST:
                    out.append(obj.box2d.tolist())
    except Exception:
        pass
    return out


def load_road_mask(scene_id):
    p = os.path.join(ROAD_MASK_DIR, f"{scene_id}.png")
    if not os.path.exists(p):
        return None
    return cv2.imread(p, cv2.IMREAD_GRAYSCALE)


# ---------- Gating ----------
def bbox_clip(bbox, W, H):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(round(x1)), W - 1))
    y1 = max(0, min(int(round(y1)), H - 1))
    x2 = max(0, min(int(round(x2)), W))
    y2 = max(0, min(int(round(y2)), H))
    return x1, y1, x2, y2


def bbox_on_road(bbox, mask, ratio):
    x1, y1, x2, y2 = bbox_clip(bbox, mask.shape[1], mask.shape[0])
    if x2 <= x1 or y2 <= y1:
        return False
    roi = mask[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    return np.count_nonzero(roi) / roi.size >= ratio


def bbox_off_road(bbox, mask, ratio):
    x1, y1, x2, y2 = bbox_clip(bbox, mask.shape[1], mask.shape[0])
    if x2 <= x1 or y2 <= y1:
        return False
    roi = mask[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    return (roi.size - np.count_nonzero(roi)) / roi.size >= ratio


def iomin(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    m = min(a1, a2)
    return inter / m if m > 0 else 0.0


def overlaps_existing(bbox, existing):
    for e in existing:
        if iomin(bbox, e) > IOMIN_THRESHOLD:
            return True
    return False


# ---------- 3D placement / projection ----------
def make_placed_obj(template, dims, pos, src_alpha):
    obj = copy.copy(template)
    obj.h, obj.w, obj.l = dims
    obj.pos = np.asarray(pos, dtype=np.float32)
    new_ry = src_alpha + np.arctan2(pos[0], pos[2])
    while new_ry > np.pi:
        new_ry -= 2 * np.pi
    while new_ry < -np.pi:
        new_ry += 2 * np.pi
    obj.ry = float(new_ry)
    obj.alpha = float(src_alpha)
    return obj


def project_bbox(obj, calib):
    corners = obj.generate_corners3d()
    boxes, _ = calib.corners3d_to_img_boxes(corners.reshape(1, 8, 3))
    return boxes[0], corners


def project_center(obj, calib):
    c = obj.pos + np.array([0, -obj.h / 2, 0], dtype=np.float32)
    pts, _ = calib.rect_to_img(c.reshape(-1, 3))
    return float(pts[0, 0]), float(pts[0, 1])


def alpha_composite(dst_bgr, patch_rgba, x, y):
    H, W = dst_bgr.shape[:2]
    ph, pw = patch_rgba.shape[:2]
    x0 = max(0, x); y0 = max(0, y)
    x1 = min(W, x + pw); y1 = min(H, y + ph)
    if x1 <= x0 or y1 <= y0:
        return
    px0 = x0 - x; py0 = y0 - y
    win = patch_rgba[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
    pbgr = win[:, :, :3].astype(np.float32)
    pa = win[:, :, 3:4].astype(np.float32) / 255.0
    dst_win = dst_bgr[y0:y1, x0:x1].astype(np.float32)
    out = pa * pbgr + (1 - pa) * dst_win
    dst_bgr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def draw_3d_box(img, corners3d, calib, color, thickness=2):
    pts2d, _ = calib.rect_to_img(corners3d)
    pts = pts2d.astype(int)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, j in edges:
        cv2.line(img, tuple(pts[i]), tuple(pts[j]), color, thickness, cv2.LINE_AA)


# ---------- Placement methods ----------
def place_v1(patch_obj, tgt_calib, src_calib, dx, dz):
    c_src = patch_obj.pos.reshape(1, 3)
    c_lidar = src_calib.rect_to_lidar(c_src)
    c_tgt = tgt_calib.lidar_to_rect(c_lidar).reshape(-1)
    return np.array([c_tgt[0] + dx, c_tgt[1], c_tgt[2] + dz], dtype=np.float32)


def place_v2(patch_obj, tgt_calib, src_calib, src_plane, tgt_plane, dx, dz):
    c_src = patch_obj.pos.reshape(1, 3)
    c_lidar = src_calib.rect_to_lidar(c_src)
    c_tgt = tgt_calib.lidar_to_rect(c_lidar).reshape(-1)
    new_x = float(c_tgt[0] + dx)
    new_z = float(c_tgt[2] + dz)
    h_src = signed_dist_to_plane(src_plane, patch_obj.pos.astype(np.float32))
    new_y = y_at_height_above_plane(tgt_plane, new_x, new_z, h_src)
    return np.array([new_x, new_y, new_z], dtype=np.float32)


# ---------- Full validity check (matches production augmentor gates) ----------
def validate(obj, image_shape, road_mask, road_constraint, existing_bboxes, calib):
    H, W = image_shape[:2]
    bbox, corners = project_bbox(obj, calib)

    wd = int(round(bbox[2] - bbox[0]))
    hd = int(round(bbox[3] - bbox[1]))
    if wd <= 1 or hd <= 1:
        return False, None, None
    if bbox[0] >= W or bbox[1] >= H or bbox[2] <= 0 or bbox[3] <= 0:
        return False, None, None

    cx, cy = project_center(obj, calib)
    if not (0 <= cx < W and 0 <= cy < H):
        return False, None, None
    if not (bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]):
        return False, None, None

    bbox_int = [int(round(v)) for v in bbox]
    if road_constraint == "on_road":
        if road_mask is None or not bbox_on_road(bbox_int, road_mask, ROAD_OVERLAP_RATIO):
            return False, None, None
    elif road_constraint == "off_road":
        if road_mask is None or not bbox_off_road(bbox_int, road_mask, ROAD_OVERLAP_RATIO):
            return False, None, None

    if overlaps_existing(bbox, existing_bboxes):
        return False, None, None

    return True, bbox, corners


def composite_render(image, patch_rgba, obj, calib, label, color, bbox, corners3d,
                     sparse_bboxes):
    out = image.copy()
    # Sparse GT in red (thin, drawn first so patch overwrites where they coincide)
    for b in sparse_bboxes:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                      (0, 0, 220), 1)
    wd = int(round(bbox[2] - bbox[0]))
    hd = int(round(bbox[3] - bbox[1]))
    patch_resized = cv2.resize(patch_rgba, (wd, hd), interpolation=cv2.INTER_LINEAR)
    alpha_composite(out, patch_resized, int(round(bbox[0])), int(round(bbox[1])))
    draw_3d_box(out, corners3d, calib, color)
    cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "vis_ground_plane_full"))
    ap.add_argument("--x_range", type=float, default=10.0)
    ap.add_argument("--z_range", type=float, default=10.0)
    ap.add_argument("--classes", nargs="+", default=None,
                    help="subset of classes to sample, e.g. --classes Car")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    train_ids = [x.strip() for x in open(TRAIN_SPLIT)]
    rng.shuffle(train_ids)

    if args.classes:
        bad = [c for c in args.classes if c not in CLASSES]
        if bad:
            raise SystemExit(f"unknown classes: {bad}; valid: {CLASSES}")
        active_classes = list(args.classes)
    else:
        active_classes = list(CLASSES)
    print(f"sampling classes: {active_classes}", flush=True)

    print("indexing patches by class ...", flush=True)
    patches_by_cls = list_valid_patches_by_class()
    for c in active_classes:
        print(f"  {c}: {len(patches_by_cls[c])} patches", flush=True)

    written = 0
    per_class_count = {c: 0 for c in active_classes}
    dy_records = []
    rejection = {"depth": 0, "v1_invalid": 0, "v2_invalid": 0}

    scene_idx = 0
    class_idx = 0  # round-robin
    max_scene_tries = len(train_ids) * 5
    scene_tries = 0

    while written < args.n and scene_tries < max_scene_tries:
        scene_id = train_ids[scene_idx % len(train_ids)]
        scene_idx += 1
        scene_tries += 1
        cls = active_classes[class_idx % len(active_classes)]

        if not patches_by_cls[cls]:
            class_idx += 1
            continue

        img_path = os.path.join(IMAGE_DIR, f"{scene_id}.png")
        if not os.path.exists(img_path):
            continue
        image = cv2.imread(img_path)
        if image is None:
            continue
        try:
            tgt_calib = Calibration(os.path.join(CALIB_DIR, f"{scene_id}.txt"))
            tgt_plane = load_plane(scene_id)
        except Exception:
            continue

        road_mask = load_road_mask(scene_id)
        if ROAD_CONSTRAINT[cls] in ("on_road", "off_road") and road_mask is None:
            continue

        sparse_bboxes = load_sparse_gt_bboxes(scene_id)

        # Try several (patch, dx, dz) combos until BOTH methods pass every gate.
        success = None
        for _ in range(MAX_OFFSET_TRIES):
            patch_path = rng.choice(patches_by_cls[cls])
            patch_scene = extract_scene_id(patch_path)
            if patch_scene == scene_id:
                continue
            try:
                src_calib = Calibration(os.path.join(CALIB_DIR, f"{patch_scene}.txt"))
                src_plane = load_plane(patch_scene)
            except Exception:
                continue
            patch_obj = get_patch_obj(patch_path)
            if patch_obj is None:
                continue
            patch_rgba = load_patch_rgba(patch_path)
            if patch_rgba is None:
                continue

            dx = rng.uniform(-args.x_range, args.x_range)
            dz = rng.uniform(-args.z_range, args.z_range)

            pos_v1 = place_v1(patch_obj, tgt_calib, src_calib, dx, dz)
            pos_v2 = place_v2(patch_obj, tgt_calib, src_calib, src_plane, tgt_plane, dx, dz)
            if not (DEPTH_MIN <= pos_v1[2] <= DEPTH_MAX and DEPTH_MIN <= pos_v2[2] <= DEPTH_MAX):
                rejection["depth"] += 1
                continue

            dims = (patch_obj.h, patch_obj.w, patch_obj.l)
            obj1 = make_placed_obj(patch_obj, dims, pos_v1, patch_obj.alpha)
            obj2 = make_placed_obj(patch_obj, dims, pos_v2, patch_obj.alpha)

            ok1, bbox1, corners1 = validate(obj1, image.shape, road_mask,
                                            ROAD_CONSTRAINT[cls], sparse_bboxes, tgt_calib)
            if not ok1:
                rejection["v1_invalid"] += 1
                continue
            ok2, bbox2, corners2 = validate(obj2, image.shape, road_mask,
                                            ROAD_CONSTRAINT[cls], sparse_bboxes, tgt_calib)
            if not ok2:
                rejection["v2_invalid"] += 1
                continue

            src_h = signed_dist_to_plane(src_plane, patch_obj.pos.astype(np.float32))
            success = dict(
                patch_path=patch_path, patch_scene=patch_scene, dx=dx, dz=dz,
                pos_v1=pos_v1, pos_v2=pos_v2,
                obj1=obj1, obj2=obj2,
                bbox1=bbox1, bbox2=bbox2,
                corners1=corners1, corners2=corners2,
                patch_rgba=patch_rgba, src_plane=src_plane, src_h=src_h,
            )
            break

        if success is None:
            class_idx += 1
            continue

        s = success
        img1 = composite_render(image, s["patch_rgba"], s["obj1"], tgt_calib,
                                 f"v1 current ({cls})", (0, 255, 255),
                                 s["bbox1"], s["corners1"], sparse_bboxes)
        img2 = composite_render(image, s["patch_rgba"], s["obj2"], tgt_calib,
                                 f"v2 ground-plane ({cls})", (0, 255, 0),
                                 s["bbox2"], s["corners2"], sparse_bboxes)
        combined = np.vstack([img1, img2])

        dy = s["pos_v2"][1] - s["pos_v1"][1]
        tgt_h_v1 = signed_dist_to_plane(tgt_plane, s["pos_v1"])
        tgt_h_v2 = signed_dist_to_plane(tgt_plane, s["pos_v2"])
        n_dot = abs(np.dot(s["src_plane"][:3] / np.linalg.norm(s["src_plane"][:3]),
                           tgt_plane[:3] / np.linalg.norm(tgt_plane[:3])))
        banner_lines = [
            f"[{cls}]  scene {scene_id}  patch {s['patch_scene']}  "
            f"(dx,dz)=({s['dx']:+.2f},{s['dz']:+.2f})  "
            f"z_v1={s['pos_v1'][2]:.1f}m  z_v2={s['pos_v2'][2]:.1f}m",
            f"y_v1={s['pos_v1'][1]:+.3f}  y_v2={s['pos_v2'][1]:+.3f}  dy={dy:+.3f}m  "
            f"|n_src.n_tgt|={n_dot:.4f}  road={ROAD_CONSTRAINT[cls]}",
            f"src h-above-plane={s['src_h']:+.3f}m   tgt v1 h={tgt_h_v1:+.3f}m   "
            f"tgt v2 h={tgt_h_v2:+.3f}m   sparse_GT_in_scene={len(sparse_bboxes)}",
            "red = sparse GT  |  yellow = v1 (current)  |  green = v2 (ground-plane)",
        ]
        bar = np.zeros((24 * len(banner_lines) + 6, combined.shape[1], 3), dtype=np.uint8)
        for i, line in enumerate(banner_lines):
            cv2.putText(bar, line, (10, 20 + 24 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        combined = np.vstack([bar, combined])

        out_name = f"{cls.lower()}_dy{abs(dy):05.3f}_{scene_id}.png"
        cv2.imwrite(os.path.join(args.out, out_name), combined)
        dy_records.append((cls, scene_id, s["patch_scene"], s["dx"], s["dz"], dy,
                           s["src_h"], tgt_h_v1, tgt_h_v2))
        per_class_count[cls] += 1
        written += 1
        class_idx += 1
        if written % 10 == 0:
            print(f"  wrote {written}/{args.n}  per_class={per_class_count}", flush=True)

    print()
    print(f"wrote {written} comparisons to {args.out}")
    print(f"per-class: {per_class_count}")
    if dy_records:
        for c in active_classes:
            cls_dy = np.array([r[5] for r in dy_records if r[0] == c])
            if len(cls_dy) == 0:
                continue
            print(f"  [{c}] dy(m): mean={cls_dy.mean():+.3f}  median={np.median(cls_dy):+.3f}  "
                  f"std={cls_dy.std():.3f}  |dy|max={np.abs(cls_dy).max():.3f}  "
                  f"|dy|>0.05: {(np.abs(cls_dy) > 0.05).sum()}/{len(cls_dy)}")
    print(f"rejections during search: {rejection}")


if __name__ == "__main__":
    main()
