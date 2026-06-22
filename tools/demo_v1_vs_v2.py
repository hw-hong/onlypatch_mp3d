"""
Demo: visualize v1 (legacy source-Y reuse) vs v2 (current ground-plane aware)
patch augmentation side by side, with all three classes (Car, Pedestrian,
Cyclist) composited per scene.

For each sampled scene this script writes:
    <out>/<scene_id>_v1.png   (yellow 3D boxes; reuses source Y)
    <out>/<scene_id>_v2.png   (green  3D boxes; uses target ground plane)

Both runs see the *same* patch and the *same* (dx, dz) per (scene, class)
because placement is computed externally and only emitted when both methods
pass the production gates. Production code (`patch_augmentation.py`) is not
modified or invoked.

No photometric distortion (no PD). No `KITTI_Dataset`. The loader below is
the only data path.

Run:
    srun --gres=gpu:1 --cpus-per-gpu=4 --mem-per-gpu=16G -p debug_ugrad -w aurora-g4 \
      bash -lc 'source /data/jun3700/anaconda3/etc/profile.d/conda.sh && \
                conda activate mono && \
                python tools/demo_v1_vs_v2.py --n 100 --out vis_v1_vs_v2'
"""
import argparse
import copy
import glob
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from lib.datasets.kitti.kitti_utils import Object3d, Calibration, get_objects_from_label


CLASSES = ["Car", "Pedestrian", "Cyclist"]
ROAD_CONSTRAINT = {"Car": "on_road", "Pedestrian": "off_road", "Cyclist": "any"}
WRITELIST = {"Car", "Pedestrian", "Cyclist"}

DEPTH_MIN, DEPTH_MAX = 5.0, 65.0
ROAD_OVERLAP_RATIO = 0.5
IOMIN_THRESHOLD = 0.3

COLOR_V1 = (0, 255, 255)   # yellow (BGR)
COLOR_V2 = (0, 255, 0)     # green  (BGR)


# ----------------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------------
class DemoKittiLoader:
    """Standalone loader. No PD, no KITTI_Dataset coupling."""

    def __init__(self, root_dir: str, split: str = "train", sparse_pct: int = 30):
        self.root_dir = root_dir
        self.training_dir = os.path.join(root_dir, "training")
        self.image_dir = os.path.join(self.training_dir, "image_2")
        self.calib_dir = os.path.join(self.training_dir, "calib")
        self.road_mask_dir = os.path.join(self.training_dir, "road_masks")
        self.planes_dir = os.path.join(self.training_dir, "planes")
        self.label_dir = os.path.join(self.training_dir, f"{sparse_pct}/pct_{sparse_pct}")
        self.patch_root = os.path.join(self.training_dir, f"{sparse_pct}/patch")
        self.patch_label_root = os.path.join(self.training_dir, f"{sparse_pct}/labels_patch")

        split_file = os.path.join(root_dir, "ImageSets", f"{split}.txt")
        self.scene_ids: List[str] = [x.strip() for x in open(split_file)]

        # Caches
        self._calib_cache: Dict[str, Calibration] = {}
        self._plane_cache: Dict[str, np.ndarray] = {}

        # Per-class valid patches: same filter as production
        # (KittiPatchAugmentor._load_and_filter_patch_files: truncation==0,
        # occlusion==0, 2.0 <= pos.z < 65.0, level in {Easy,Moderate,Hard}).
        self.patch_files: Dict[str, List[str]] = {c: [] for c in CLASSES}
        self.patch_labels: Dict[str, Object3d] = {}
        for cls in CLASSES:
            sub = cls.lower()
            for lab_path in sorted(glob.glob(os.path.join(self.patch_label_root, sub, "*.txt"))):
                try:
                    with open(lab_path) as f:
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
                except Exception:
                    continue
                base = os.path.splitext(os.path.basename(lab_path))[0]
                img_path = os.path.join(self.patch_root, sub, f"{base}.png")
                if os.path.exists(img_path):
                    self.patch_files[cls].append(img_path)
                    self.patch_labels[img_path] = obj

    # ---------- per-scene loaders ----------
    def load_image_rgb(self, scene_id: str) -> np.ndarray:
        """Returns HxWx3 uint8 RGB."""
        return np.array(Image.open(os.path.join(self.image_dir, f"{scene_id}.png")).convert("RGB"))

    def load_calib(self, scene_id: str) -> Calibration:
        c = self._calib_cache.get(scene_id)
        if c is None:
            c = Calibration(os.path.join(self.calib_dir, f"{scene_id}.txt"))
            self._calib_cache[scene_id] = c
        return c

    def load_plane(self, scene_id: str) -> np.ndarray:
        p = self._plane_cache.get(scene_id)
        if p is None:
            with open(os.path.join(self.planes_dir, f"{scene_id}.txt")) as f:
                last = f.readlines()[-1].strip()
            p = np.array([float(v) for v in last.split()], dtype=np.float32)
            self._plane_cache[scene_id] = p
        return p

    def load_road_mask(self, scene_id: str) -> Optional[np.ndarray]:
        path = os.path.join(self.road_mask_dir, f"{scene_id}.png")
        if not os.path.exists(path):
            return None
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    def load_sparse_gt_bboxes(self, scene_id: str) -> List[List[float]]:
        path = os.path.join(self.label_dir, f"{scene_id}.txt")
        if not os.path.exists(path):
            return []
        objs = get_objects_from_label(path)
        return [obj.box2d.tolist() for obj in objs if obj.cls_type in WRITELIST]

    @staticmethod
    def load_patch_rgba(patch_path: str) -> Optional[np.ndarray]:
        """Match production: cv2.imread keeps PNGs in RGBA channel order;
        swap R<->B so the BGR-space alpha-composite produces natural colors."""
        img = cv2.imread(patch_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        elif img.shape[2] == 4:
            r, g, b, a = cv2.split(img)
            img = cv2.merge([b, g, r, a])
        return img


# ----------------------------------------------------------------------------
# Plane math + placement
# ----------------------------------------------------------------------------
def signed_dist_to_plane(plane: np.ndarray, p3: np.ndarray) -> float:
    a, b, c, d = plane
    n = np.array([a, b, c], dtype=np.float64)
    return float((n @ np.asarray(p3, dtype=np.float64) + d) / np.linalg.norm(n))


def y_on_plane(plane: np.ndarray, x: float, z: float, h: float) -> float:
    a, b, c, d = plane
    norm_n = float(np.sqrt(a * a + b * b + c * c))
    return float((h * norm_n - a * x - c * z - d) / b)


def place_v1(patch_obj: Object3d, src_calib: Calibration, tgt_calib: Calibration,
             dx: float, dz: float) -> np.ndarray:
    """Legacy: cam(src) -> lidar -> cam(tgt), then reuse source y."""
    c_src = patch_obj.pos.reshape(1, 3)
    c_lidar = src_calib.rect_to_lidar(c_src)
    c_tgt = tgt_calib.lidar_to_rect(c_lidar).reshape(-1)
    return np.array([c_tgt[0] + dx, c_tgt[1], c_tgt[2] + dz], dtype=np.float32)


def place_v2(patch_obj: Object3d, src_calib: Calibration, tgt_calib: Calibration,
             src_plane: np.ndarray, tgt_plane: np.ndarray,
             dx: float, dz: float) -> np.ndarray:
    """Current: y from target ground plane at preserved height-above-plane."""
    c_src = patch_obj.pos.reshape(1, 3)
    c_lidar = src_calib.rect_to_lidar(c_src)
    c_tgt = tgt_calib.lidar_to_rect(c_lidar).reshape(-1)
    new_x = float(c_tgt[0] + dx)
    new_z = float(c_tgt[2] + dz)
    h_src = signed_dist_to_plane(src_plane, patch_obj.pos.astype(np.float32))
    new_y = y_on_plane(tgt_plane, new_x, new_z, h_src)
    return np.array([new_x, new_y, new_z], dtype=np.float32)


def make_placed_obj(template: Object3d, pos: np.ndarray) -> Object3d:
    """Construct an Object3d at the new position, preserving alpha by adjusting ry."""
    obj = copy.copy(template)
    obj.h = float(template.h)
    obj.w = float(template.w)
    obj.l = float(template.l)
    obj.cls_type = template.cls_type
    obj.trucation = template.trucation
    obj.occlusion = template.occlusion
    obj.pos = np.asarray(pos, dtype=np.float32)
    new_ry = float(template.alpha) + float(np.arctan2(pos[0], pos[2]))
    while new_ry > np.pi:
        new_ry -= 2 * np.pi
    while new_ry < -np.pi:
        new_ry += 2 * np.pi
    obj.ry = new_ry
    obj.alpha = float(template.alpha)
    return obj


# ----------------------------------------------------------------------------
# Production-style validity gates (inlined to keep production untouched)
# ----------------------------------------------------------------------------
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
    return any(iomin(bbox, e) > IOMIN_THRESHOLD for e in existing)


def validate(obj: Object3d, image_shape, road_mask, road_constraint,
             existing_bboxes, calib: Calibration):
    """Mirrors KittiPatchAugmentor.augment_image_with_labels gates exactly."""
    H, W = image_shape[:2]
    corners = obj.generate_corners3d()
    boxes, _ = calib.corners3d_to_img_boxes(corners.reshape(1, 8, 3))
    bbox = boxes[0]
    wd = int(round(bbox[2] - bbox[0]))
    hd = int(round(bbox[3] - bbox[1]))
    if wd <= 1 or hd <= 1:
        return False, None, None
    if bbox[0] >= W or bbox[1] >= H or bbox[2] <= 0 or bbox[3] <= 0:
        return False, None, None
    c = obj.pos + np.array([0, -obj.h / 2, 0], dtype=np.float32)
    pts, _ = calib.rect_to_img(c.reshape(-1, 3))
    cx, cy = float(pts[0, 0]), float(pts[0, 1])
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


# ----------------------------------------------------------------------------
# Compositing + drawing
# ----------------------------------------------------------------------------
def alpha_composite(dst_bgr: np.ndarray, patch_rgba: np.ndarray, x: int, y: int):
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


def composite_patch(img_bgr, patch_rgba, bbox):
    wd = int(round(bbox[2] - bbox[0]))
    hd = int(round(bbox[3] - bbox[1]))
    patch_resized = cv2.resize(patch_rgba, (wd, hd), interpolation=cv2.INTER_LINEAR)
    alpha_composite(img_bgr, patch_resized, int(round(bbox[0])), int(round(bbox[1])))


def draw_3d_box(img_bgr, corners3d, calib, color, thickness=2):
    pts2d, _ = calib.rect_to_img(corners3d)
    pts = pts2d.astype(int)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, j in edges:
        cv2.line(img_bgr, tuple(pts[i]), tuple(pts[j]), color, thickness, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Per-scene v1/v2 emission
# ----------------------------------------------------------------------------
def extract_scene_id(path: str) -> Optional[str]:
    m = re.search(r"(\d{6})", os.path.basename(path))
    return m.group(1) if m else None


def emit_scene(scene_id: str, loader: DemoKittiLoader, rng: random.Random,
               x_range: float, z_range: float, max_tries: int,
               out_dir: str) -> Tuple[int, int]:
    """Emit <scene>_v1.png and <scene>_v2.png. Returns (n_placed_v1, n_placed_v2)."""
    img_rgb = loader.load_image_rgb(scene_id)
    img_v1 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_v2 = img_v1.copy()
    calib = loader.load_calib(scene_id)
    tgt_plane = loader.load_plane(scene_id)
    road_mask = loader.load_road_mask(scene_id)

    existing_v1 = loader.load_sparse_gt_bboxes(scene_id)
    existing_v2 = list(existing_v1)
    placed_v1: List[np.ndarray] = []
    placed_v2: List[np.ndarray] = []

    for cls in CLASSES:
        road_constraint = ROAD_CONSTRAINT[cls]
        if road_constraint in ("on_road", "off_road") and road_mask is None:
            continue
        if not loader.patch_files[cls]:
            continue
        for _ in range(max_tries):
            patch_path = rng.choice(loader.patch_files[cls])
            patch_scene = extract_scene_id(patch_path)
            if patch_scene is None or patch_scene == scene_id:
                continue
            patch_obj = loader.patch_labels.get(patch_path)
            if patch_obj is None:
                continue
            patch_rgba = loader.load_patch_rgba(patch_path)
            if patch_rgba is None:
                continue
            try:
                src_calib = loader.load_calib(patch_scene)
                src_plane = loader.load_plane(patch_scene)
            except FileNotFoundError:
                continue

            dx = rng.uniform(-x_range, x_range)
            dz = rng.uniform(-z_range, z_range)

            pos_v1 = place_v1(patch_obj, src_calib, calib, dx, dz)
            pos_v2 = place_v2(patch_obj, src_calib, calib, src_plane, tgt_plane, dx, dz)
            if not (DEPTH_MIN <= pos_v1[2] <= DEPTH_MAX and DEPTH_MIN <= pos_v2[2] <= DEPTH_MAX):
                continue

            obj_v1 = make_placed_obj(patch_obj, pos_v1)
            obj_v2 = make_placed_obj(patch_obj, pos_v2)
            ok1, bbox1, corners1 = validate(obj_v1, img_v1.shape, road_mask,
                                             road_constraint, existing_v1, calib)
            if not ok1:
                continue
            ok2, bbox2, corners2 = validate(obj_v2, img_v2.shape, road_mask,
                                             road_constraint, existing_v2, calib)
            if not ok2:
                continue

            # Both pass — composite the *same* patch image at the two bboxes.
            composite_patch(img_v1, patch_rgba, bbox1)
            composite_patch(img_v2, patch_rgba, bbox2)
            existing_v1.append(list(bbox1))
            existing_v2.append(list(bbox2))
            placed_v1.append(corners1)
            placed_v2.append(corners2)
            break

    for corners in placed_v1:
        draw_3d_box(img_v1, corners, calib, COLOR_V1)
    for corners in placed_v2:
        draw_3d_box(img_v2, corners, calib, COLOR_V2)

    cv2.putText(img_v1, f"v1 source-Y  scene {scene_id}  patches={len(placed_v1)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_V1, 2, cv2.LINE_AA)
    cv2.putText(img_v2, f"v2 ground-plane  scene {scene_id}  patches={len(placed_v2)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_V2, 2, cv2.LINE_AA)

    # Side-by-side only: v1 (left) | v2 (right), with a 4px black divider.
    H = img_v1.shape[0]
    divider = np.zeros((H, 4, 3), dtype=np.uint8)
    cmp_img = np.hstack([img_v1, divider, img_v2])
    cv2.imwrite(os.path.join(out_dir, f"{scene_id}_cmp.png"), cmp_img)
    return len(placed_v1), len(placed_v2)


# ----------------------------------------------------------------------------
# Channel sanity check
# ----------------------------------------------------------------------------
def write_channel_check(out_dir: str, img_rgb: np.ndarray):
    cv2.imwrite(os.path.join(out_dir, "_channel_check.png"),
                cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", default="/data3/local_datasets/KITTI/object/")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "vis_v1_vs_v2"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="train")
    ap.add_argument("--sparse_pct", type=int, default=30)
    ap.add_argument("--x_range", type=float, default=10.0)
    ap.add_argument("--z_range", type=float, default=10.0)
    ap.add_argument("--max_tries", type=int, default=80)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    loader = DemoKittiLoader(args.root_dir, split=args.split, sparse_pct=args.sparse_pct)
    print(f"root_dir       : {args.root_dir}")
    print(f"split          : {args.split} ({len(loader.scene_ids)} ids)")
    print(f"sparse labels  : {loader.label_dir}")
    print(f"output dir     : {args.out}")
    for cls in CLASSES:
        print(f"  {cls}: {len(loader.patch_files[cls])} candidate patches "
              f"(road={ROAD_CONSTRAINT[cls]})")

    target_scenes = list(loader.scene_ids)
    rng.shuffle(target_scenes)
    target_scenes = target_scenes[: args.n]

    # Channel sanity check from the first scene.
    write_channel_check(args.out, loader.load_image_rgb(target_scenes[0]))
    print(f"channel check  : {args.out}/_channel_check.png")

    n_done = 0
    for scene_id in target_scenes:
        try:
            n_v1, n_v2 = emit_scene(scene_id, loader, rng,
                                    args.x_range, args.z_range, args.max_tries,
                                    args.out)
        except FileNotFoundError as e:
            print(f"  [{scene_id}] skip: {e}")
            continue
        n_done += 1
        if n_done % 10 == 0:
            print(f"  wrote {n_done}/{args.n}  (last scene: placed v1={n_v1}, v2={n_v2})",
                  flush=True)

    print(f"done: {n_done} scenes written, "
          f"{2 * n_done + 1} files (incl. _channel_check.png) at {args.out}")


if __name__ == "__main__":
    main()
