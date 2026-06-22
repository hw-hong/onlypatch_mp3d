import os
import numpy as np
import torch.utils.data as data
from PIL import Image, ImageFile
import random
ImageFile.LOAD_TRUNCATED_IMAGES = True

from lib.datasets.utils import angle2class
from lib.datasets.utils import gaussian_radius
from lib.datasets.utils import draw_umich_gaussian
from lib.datasets.kitti.kitti_utils import get_objects_from_label
from lib.datasets.kitti.kitti_utils import Calibration
from lib.datasets.kitti.kitti_utils import get_affine_transform
from lib.datasets.kitti.kitti_utils import affine_transform
from lib.datasets.kitti.kitti_eval_python.eval import get_official_eval_result
from lib.datasets.kitti.kitti_eval_python.eval import get_distance_eval_result
import lib.datasets.kitti.kitti_eval_python.kitti_common as kitti
import copy
from .pd import PhotometricDistort
from .patch_augmentation import KittiPatchAugmentor
from .kitti_utils import Object3d
import cv2


def _max_iou_2d(box, gt_boxes):
    """Return the maximum 2D IoU between box and any box in gt_boxes.

    box / gt_boxes entries: [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = box
    max_iou = 0.0
    for g in gt_boxes:
        gx1, gy1, gx2, gy2 = g
        ix1 = max(x1, gx1)
        iy1 = max(y1, gy1)
        ix2 = min(x2, gx2)
        iy2 = min(y2, gy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            continue
        area_box = (x2 - x1) * (y2 - y1)
        area_g   = (gx2 - gx1) * (gy2 - gy1)
        iou = inter / (area_box + area_g - inter)
        if iou > max_iou:
            max_iou = iou
    return max_iou


class KITTI_Dataset(data.Dataset):
    def __init__(self, split, cfg):

        # basic configuration
        self.root_dir = cfg.get('root_dir')
        self.split = split
        self.num_classes = 3
        self.max_objs = 50
        self.class_name = ['Pedestrian', 'Car', 'Cyclist']
        self.cls2id = {'Pedestrian': 0, 'Car': 1, 'Cyclist': 2}
        self.resolution = np.array([1280, 384])  # W * H
        self.use_3d_center = cfg.get('use_3d_center', True)
        self.writelist = cfg.get('writelist', ['Car'])
        # anno: use src annotations as GT, proj: use projected 2d bboxes as GT
        self.bbox2d_type = cfg.get('bbox2d_type', 'anno')
        assert self.bbox2d_type in ['anno', 'proj']
        self.meanshape = cfg.get('meanshape', False)
        self.class_merging = cfg.get('class_merging', False)
        self.use_dontcare = cfg.get('use_dontcare', False)

        if self.class_merging:
            self.writelist.extend(['Van', 'Truck'])
        if self.use_dontcare:
            self.writelist.extend(['DontCare'])

        # data split loading
        assert self.split in ['train', 'val', 'trainval', 'test']
        self.split_file = os.path.join(self.root_dir, 'ImageSets', self.split + '.txt')
        self.idx_list = [x.strip() for x in open(self.split_file).readlines()]

        # path configuration
        self.data_dir = os.path.join(self.root_dir, 'testing' if split == 'test' else 'training')
        self.image_dir = os.path.join(self.data_dir, 'image_2')
        self.calib_dir = os.path.join(self.data_dir, 'calib')
        self.label_dir = os.path.join(self.data_dir, '30/pct_30')

        # data augmentation configuration
        self.data_augmentation = True if split in ['train', 'trainval'] else False

        self.aug_pd = cfg.get('aug_pd', False)
        self.aug_crop = cfg.get('aug_crop', False)
        self.aug_calib = cfg.get('aug_calib', False)

        self.random_flip = cfg.get('random_flip', 0.5)
        self.random_crop = cfg.get('random_crop', 0.5)
        self.scale = cfg.get('scale', 0.4)
        self.shift = cfg.get('shift', 0.1)

        self.depth_scale = cfg.get('depth_scale', 'normal')

        # statistics
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.cls_mean_size = np.array([[1.76255119    ,0.66068622   , 0.84422524   ],
                                       [1.52563191462 ,1.62856739989, 3.88311640418],
                                       [1.73698127    ,0.59706367   , 1.76282397   ]])
        if not self.meanshape:
            self.cls_mean_size = np.zeros_like(self.cls_mean_size, dtype=np.float32)

        # others
        self.downsample = 32
        self.pd = PhotometricDistort()
        self.clip_2d = cfg.get('clip_2d', False)

        # SA-PlaceNet placement predictions used to drive patch augmentation
        self.placement_pred_dir = cfg.get('placement_pred_dir', None)
        self.placement_score_thr = cfg.get('placement_score_thr', 0.45)
        # how to pick one placement prediction per class:
        #   'top1'       - highest score (default, original behavior)
        #   'top5_random' - random choice among the top-k (placement_topk) by score
        #   'random'     - uniform random choice among all candidates >= placement_score_thr
        #   'low_iou'    - top-1 among candidates whose max IoU with same-class GT boxes
        #                  is below placement_iou_thr; falls back to top-1 if none qualify
        self.placement_selection = cfg.get('placement_selection', 'top1')
        self.placement_topk = cfg.get('placement_topk', 5)
        self.placement_iou_thr = cfg.get('placement_iou_thr', 0.3)
        self.placement_full_label_dir = "/data2/local_datasets/KITTI_J/KITTI/object/training/label_2"  # 100% annotation 경로 (IoU 필터용)

        # controls for saving augmented examples during training/debugging
        self.patch_aug_save_dir = cfg.get('patch_aug_save_dir', None)
        self.patch_aug_save_per_epoch = int(cfg.get('patch_aug_save_per_epoch', 20))
        self.patch_aug_save_epoch = 0
        # runtime container of indices to save this epoch (set externally)
        self.patch_aug_save_list = set()

        self.patch_classes = ['Car', 'Pedestrian', 'Cyclist']
        self.patch_road_constraint = {
            'Car': 'on_road',
            'Pedestrian': 'off_road',
            'Cyclist': 'any',
        }
        self.patch_root = '/data2/local_datasets/KITTI_J/KITTI/object/training/30/patch'
        self.patch_label_root = '/data2/local_datasets/KITTI_J/KITTI/object/training/30/labels_patch'
        self.mask_dir = '/data2/local_datasets/KITTI_J/KITTI/object/training/road_masks/road_masks'
        if self.data_augmentation:
            self.patch_augmentors = {
                cls: KittiPatchAugmentor(
                    patch_dir=os.path.join(self.patch_root, cls.lower()),
                    mask_dir=self.mask_dir,
                    patch_label_dir=os.path.join(self.patch_label_root, cls.lower()),
                    calib_dir=self.calib_dir,
                    planes_dir=os.path.join(self.data_dir, 'planes'),
                    road_constraint=self.patch_road_constraint[cls],
                )
                for cls in self.patch_classes
            }
        else:
            self.patch_augmentors = {}

    def get_image(self, idx):
        img_file = os.path.join(self.image_dir, '%06d.png' % idx)
        assert os.path.exists(img_file)
        return Image.open(img_file)    # (H, W, 3) RGB mode

    def get_label(self, idx):
        label_file = os.path.join(self.label_dir, '%06d.txt' % idx)
        assert os.path.exists(label_file)
        return get_objects_from_label(label_file)

    def get_calib(self, idx):
        calib_file = os.path.join(self.calib_dir, '%06d.txt' % idx)
        assert os.path.exists(calib_file)
        return Calibration(calib_file)

    def eval(self, results_dir, logger):
        logger.info("==> Loading detections and GTs...")
        img_ids = [int(id) for id in self.idx_list]
        dt_annos = kitti.get_label_annos(results_dir)
        gt_annos = kitti.get_label_annos(self.label_dir, img_ids)

        test_id = {'Car': 0, 'Pedestrian':1, 'Cyclist': 2}

        logger.info('==> Evaluating (official) ...')
        car_moderate = 0
        for category in self.writelist:
            results_str, results_dict, mAP3d_R40 = get_official_eval_result(gt_annos, dt_annos, test_id[category])
            if category == 'Car':
                car_moderate = mAP3d_R40
            logger.info(results_str)
        return car_moderate

    def __len__(self):
        return self.idx_list.__len__()

    def __getitem__(self, item):
        #  ============================   get inputs   ===========================
        index = int(self.idx_list[item])  # index mapping, get real data id

        img = self.get_image(index)
        objects = self.get_label(index)

        # Per-sample augmentation counter and source-scene tracker: [Car, Ped, Cyc].
        # aug_counts is summed in the trainer for the progress-bar postfix.
        # patch_scenes records the source KITTI scene each patch came from
        # (111111 = that class failed to augment); used in vis filenames.
        aug_counts = np.zeros(3, dtype=np.int64)
        patch_scenes = np.full(3, 111111, dtype=np.int64)
        if self.patch_augmentors and self.split == 'train':
            img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

            # Load SA-PlaceNet placement predictions for this image and keep
            # at most one prediction per class (>= placement_score_thr),
            # chosen according to self.placement_selection.
            pred_objs_by_class = {}
            pred_path = os.path.join(self.placement_pred_dir, f'{index:06d}.txt') \
                if self.placement_pred_dir is not None else None
            if pred_path is not None and os.path.exists(pred_path):
                candidates_by_class = {}
                for line in open(pred_path, 'r'):
                    line = line.strip()
                    if not line:
                        continue
                    pred_obj = Object3d(line)
                    if pred_obj.cls_type not in self.patch_classes:
                        continue
                    if pred_obj.score < self.placement_score_thr:
                        continue
                    candidates_by_class.setdefault(pred_obj.cls_type, []).append(pred_obj)


                # Build per-class GT box2d lists for IoU filtering (same-class only)
                # placement_full_label_dir가 설정된 경우 100% annotation 사용
                gt_boxes_by_class = {}
                full_label_path = os.path.join(self.placement_full_label_dir, f'{index:06d}.txt') \
                    if self.placement_full_label_dir else None
                if full_label_path and os.path.exists(full_label_path):
                    iou_objects = get_objects_from_label(full_label_path)
                else:
                    iou_objects = objects
                for obj in iou_objects:
                    if obj.cls_type not in self.patch_classes:
                        continue
                    gt_boxes_by_class.setdefault(obj.cls_type, []).append(obj.box2d)

                ## placement_selection
                for cls, candidates in candidates_by_class.items():
                    # top-5, score 이 높은 순으로 정렬한 후, 상위 5개 중에서 랜덤하게 하나 선택
                    if self.placement_selection == 'top5_random':
                        # top-k by score, then random choice among them
                        candidates_sorted = sorted(candidates, key=lambda o: o.score, reverse=True)
                        topk = candidates_sorted[:self.placement_topk]
                        pred_objs_by_class[cls] = topk[np.random.randint(len(topk))]

                    # random, 랜덤하게 하나 선택
                    elif self.placement_selection == 'random':
                        # uniform random choice among all candidates >= placement_score_thr
                        pred_objs_by_class[cls] = candidates[np.random.randint(len(candidates))]

                    # low_iou: IoU thr 만족하면 random, 아니면 IoU 최솟값 candidate
                    elif self.placement_selection == 'low_iou':
                        gt_boxes = gt_boxes_by_class.get(cls, [])
                        if not gt_boxes:
                            pred_objs_by_class[cls] = candidates[np.random.randint(len(candidates))]
                        else:
                            ious = [_max_iou_2d(c.box2d, gt_boxes) for c in candidates]
                            valid = [c for c, iou in zip(candidates, ious) if iou < self.placement_iou_thr]
                            if valid:
                                pred_objs_by_class[cls] = valid[np.random.randint(len(valid))]
                            else:
                                pred_objs_by_class[cls] = candidates[int(np.argmin(ious))]

                    # top-1, score 이 가장 높은 위치 선택
                    else:
                        # 'top1' (default): highest-score candidate
                        pred_objs_by_class[cls] = max(candidates, key=lambda o: o.score)


            # Depth-sort descending (farthest first)
            # depth 내림차순 정렬 = 가까운 패치가 나중에 paste = 자연스럽게
            pred_objs = sorted(pred_objs_by_class.values(), key=lambda o: o.pos[2], reverse=True)

            applied_labels = []
            for pred_obj in pred_objs:
                cls = pred_obj.cls_type
                augmented_img_bgr, success, new_label_dict = self.patch_augmentors[cls].augment_with_placement(
                    img_bgr, pred_obj,
                )
                if success:
                    img_bgr = augmented_img_bgr
                    label_str = (f"{new_label_dict['type']} {new_label_dict['truncated']} {new_label_dict['occluded']} "
                                 f"{new_label_dict['alpha']} {' '.join(map(str, new_label_dict['bbox']))} "
                                 f"{' '.join(map(str, new_label_dict['dimensions']))} "
                                 f"{' '.join(map(str, new_label_dict['location']))} "
                                 f"{new_label_dict['rotation_y']}")
                    objects.append(Object3d(label_str))
                    cls_idx = self.patch_classes.index(new_label_dict['type'])
                    aug_counts[cls_idx] += 1
                    patch_scenes[cls_idx] = int(new_label_dict['patch_scene']) if new_label_dict['patch_scene'] is not None else 111111
                    applied_labels.append(new_label_dict)

            # Optionally save the augmented image (with bboxes for every patch
            # placed on it) for inspection if this index was selected.
            if applied_labels:
                save_dir = self.patch_aug_save_dir
                if save_dir and index in self.patch_aug_save_list:
                    target_dir = os.path.join(save_dir, f'epoch_{self.patch_aug_save_epoch:03d}')
                    os.makedirs(target_dir, exist_ok=True)
                    vis = img_bgr.copy()
                    for lbl in applied_labels:
                        x1, y1, x2, y2 = map(int, map(round, lbl['bbox']))
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(vis, lbl['type'], (x1, max(0, y1 - 5)),
                                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                    vis_path = os.path.join(target_dir, f"{index:06d}_aug_bbox.png")
                    cv2.imwrite(vis_path, vis)
                    self.patch_aug_save_list.discard(index)

            img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


        ############## Patch Augmentation ##############
        # img = self.get_image(index)
        # save augmented image for debug

        img_size = np.array(img.size)
        features_size = self.resolution // self.downsample    # W * H

        # data augmentation for image
        center = np.array(img_size) / 2
        crop_size, crop_scale = img_size, 1
        random_flip_flag, random_crop_flag = False, False

        if self.data_augmentation:

            if self.aug_pd:
                img = np.array(img).astype(np.float32)
                img = self.pd(img).astype(np.uint8)
                img = Image.fromarray(img)

            if np.random.random() < self.random_flip:
                random_flip_flag = True
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            
            if self.aug_crop:
                if np.random.random() < self.random_crop:
                    random_crop_flag = True
                    crop_scale = np.clip(np.random.randn() * self.scale + 1, 1 - self.scale, 1 + self.scale)
                    crop_size = img_size * crop_scale
                    center[0] += img_size[0] * np.clip(np.random.randn() * self.shift, -2 * self.shift, 2 * self.shift)
                    center[1] += img_size[1] * np.clip(np.random.randn() * self.shift, -2 * self.shift, 2 * self.shift)

        # add affine transformation for 2d images.
        trans, trans_inv = get_affine_transform(center, crop_size, 0, self.resolution, inv=1)
        img = img.transform(tuple(self.resolution.tolist()),
                            method=Image.AFFINE,
                            data=tuple(trans_inv.reshape(-1).tolist()),
                            resample=Image.BILINEAR)

        # image encoding
        img = np.array(img).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = img.transpose(2, 0, 1)  # C * H * W

        info = {'img_id': index,
                'img_size': img_size,
                'bbox_downsample_ratio': img_size / features_size}

        if self.split == 'test':
            calib = self.get_calib(index)
            return img, calib.P2, img, info

        #  ============================   get labels   ==============================
        # objects = self.get_label(index)
        calib = self.get_calib(index)

        # data augmentation for labels
        if random_flip_flag:
            if self.aug_calib:
                calib.flip(img_size)
            for object in objects:
                [x1, _, x2, _] = object.box2d
                object.box2d[0],  object.box2d[2] = img_size[0] - x2, img_size[0] - x1
                object.alpha = np.pi - object.alpha
                object.ry = np.pi - object.ry
                if self.aug_calib:
                    object.pos[0] *= -1
                if object.alpha > np.pi:  object.alpha -= 2 * np.pi  # check range
                if object.alpha < -np.pi: object.alpha += 2 * np.pi
                if object.ry > np.pi:  object.ry -= 2 * np.pi
                if object.ry < -np.pi: object.ry += 2 * np.pi

        # labels encoding
        calibs = np.zeros((self.max_objs, 3, 4), dtype=np.float32)
        indices = np.zeros((self.max_objs), dtype=np.int64)
        mask_2d = np.zeros((self.max_objs), dtype=bool)
        labels = np.zeros((self.max_objs), dtype=np.int8)
        depth = np.zeros((self.max_objs, 1), dtype=np.float32)
        heading_bin = np.zeros((self.max_objs, 1), dtype=np.int64)
        heading_res = np.zeros((self.max_objs, 1), dtype=np.float32)
        size_2d = np.zeros((self.max_objs, 2), dtype=np.float32) 
        size_3d = np.zeros((self.max_objs, 3), dtype=np.float32)
        src_size_3d = np.zeros((self.max_objs, 3), dtype=np.float32)
        boxes = np.zeros((self.max_objs, 4), dtype=np.float32)
        boxes_3d = np.zeros((self.max_objs, 6), dtype=np.float32)

        object_num = len(objects) if len(objects) < self.max_objs else self.max_objs

        for i in range(object_num):
            # filter objects by writelist
            if objects[i].cls_type not in self.writelist:
                continue

            # filter inappropriate samples
            if objects[i].level_str == 'UnKnown' or objects[i].pos[-1] < 2:
                continue

            # ignore the samples beyond the threshold [hard encoding]
            threshold = 65
            if objects[i].pos[-1] > threshold:
                continue

            # process 2d bbox & get 2d center
            bbox_2d = objects[i].box2d.copy()
            
            # add affine transformation for 2d boxes.
            bbox_2d[:2] = affine_transform(bbox_2d[:2], trans)
            bbox_2d[2:] = affine_transform(bbox_2d[2:], trans)

            # process 3d center
            center_2d = np.array([(bbox_2d[0] + bbox_2d[2]) / 2, (bbox_2d[1] + bbox_2d[3]) / 2], dtype=np.float32)  # W * H
            corner_2d = bbox_2d.copy()

            center_3d = objects[i].pos + [0, -objects[i].h / 2, 0]  # real 3D center in 3D space
            center_3d = center_3d.reshape(-1, 3)  # shape adjustment (N, 3)
            center_3d, _ = calib.rect_to_img(center_3d)  # project 3D center to image plane
            center_3d = center_3d[0]  # shape adjustment
            if random_flip_flag and not self.aug_calib:  # random flip for center3d
                center_3d[0] = img_size[0] - center_3d[0]
            center_3d = affine_transform(center_3d.reshape(-1), trans)

            # filter 3d center out of img
            proj_inside_img = True

            if center_3d[0] < 0 or center_3d[0] >= self.resolution[0]: 
                proj_inside_img = False
            if center_3d[1] < 0 or center_3d[1] >= self.resolution[1]: 
                proj_inside_img = False

            if proj_inside_img == False:
                    continue

            # class
            cls_id = self.cls2id[objects[i].cls_type]
            labels[i] = cls_id

            # encoding 2d/3d boxes
            w, h = bbox_2d[2] - bbox_2d[0], bbox_2d[3] - bbox_2d[1]
            size_2d[i] = 1. * w, 1. * h

            center_2d_norm = center_2d / self.resolution
            size_2d_norm = size_2d[i] / self.resolution

            corner_2d_norm = corner_2d
            corner_2d_norm[0: 2] = corner_2d[0: 2] / self.resolution
            corner_2d_norm[2: 4] = corner_2d[2: 4] / self.resolution
            center_3d_norm = center_3d / self.resolution

            l, r = center_3d_norm[0] - corner_2d_norm[0], corner_2d_norm[2] - center_3d_norm[0]
            t, b = center_3d_norm[1] - corner_2d_norm[1], corner_2d_norm[3] - center_3d_norm[1]

            if l < 0 or r < 0 or t < 0 or b < 0:
                if self.clip_2d:
                    l = np.clip(l, 0, 1)
                    r = np.clip(r, 0, 1)
                    t = np.clip(t, 0, 1)
                    b = np.clip(b, 0, 1)
                else:
                    continue		

            boxes[i] = center_2d_norm[0], center_2d_norm[1], size_2d_norm[0], size_2d_norm[1]
            boxes_3d[i] = center_3d_norm[0], center_3d_norm[1], l, r, t, b

            # encoding depth
            if self.depth_scale == 'normal':
                depth[i] = objects[i].pos[-1] * crop_scale
            
            elif self.depth_scale == 'inverse':
                depth[i] = objects[i].pos[-1] / crop_scale
            
            elif self.depth_scale == 'none':
                depth[i] = objects[i].pos[-1]

            # encoding heading angle
            heading_angle = calib.ry2alpha(objects[i].ry, (objects[i].box2d[0] + objects[i].box2d[2]) / 2)
            if heading_angle > np.pi:  heading_angle -= 2 * np.pi  # check range
            if heading_angle < -np.pi: heading_angle += 2 * np.pi
            heading_bin[i], heading_res[i] = angle2class(heading_angle)

            # encoding size_3d
            src_size_3d[i] = np.array([objects[i].h, objects[i].w, objects[i].l], dtype=np.float32)
            mean_size = self.cls_mean_size[self.cls2id[objects[i].cls_type]]
            size_3d[i] = src_size_3d[i] - mean_size

            if objects[i].trucation <= 0.5 and objects[i].occlusion <= 2:
                mask_2d[i] = 1

            calibs[i] = calib.P2

        # collect return data
        inputs = img
        targets = {
                   'calibs': calibs,
                   'indices': indices,
                   'img_size': img_size,
                   'labels': labels,
                   'boxes': boxes,
                   'boxes_3d': boxes_3d,
                   'depth': depth,
                   'size_2d': size_2d,
                   'size_3d': size_3d,
                   'src_size_3d': src_size_3d,
                   'heading_bin': heading_bin,
                   'heading_res': heading_res,
                   'mask_2d': mask_2d}

        info = {'img_id': index,
                'img_size': img_size,
                'bbox_downsample_ratio': img_size / features_size,
                'aug_counts': aug_counts,
                'patch_scenes': patch_scenes}
        return inputs, calib.P2, targets, info


if __name__ == '__main__':
    from torch.utils.data import DataLoader
    cfg = {'root_dir': '../../../data/KITTI',
           'random_flip': 0.0, 'random_crop': 1.0, 'scale': 0.8, 'shift': 0.1, 'use_dontcare': False,
           'class_merging': False, 'writelist':['Pedestrian', 'Car', 'Cyclist'], 'use_3d_center':False}
    dataset = KITTI_Dataset('train', cfg)
    dataloader = DataLoader(dataset=dataset, batch_size=1)
    print(dataset.writelist)

    for batch_idx, (inputs, targets, info) in enumerate(dataloader):
        # test image
        img = inputs[0].numpy().transpose(1, 2, 0)
        img = (img * dataset.std + dataset.mean) * 255
        img = Image.fromarray(img.astype(np.uint8))
        img.show()
        # print(targets['size_3d'][0][0])

        # test heatmap
        heatmap = targets['heatmap'][0]  # image id
        heatmap = Image.fromarray(heatmap[0].numpy() * 255)  # cats id
        heatmap.show()

        break

    # print ground truth fisrt
    objects = dataset.get_label(0)
    for object in objects:
        print(object.to_kitti_format())
