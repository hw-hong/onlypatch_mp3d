import sys, yaml, os, random

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

from lib.datasets.kitti.kitti_dataset import KITTI_Dataset

cfg = yaml.safe_load(open(os.path.join(PROJECT_ROOT, 'configs/monodetr.yaml')))
ds_cfg = cfg['dataset']

ds = KITTI_Dataset('train', ds_cfg)

all_indices = [int(x) for x in ds.idx_list]
k = min(20, len(all_indices))   # 생성할 샘플 수 (원하면 변경)
sel = random.sample(all_indices, k)

save_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'aug_samples')
save_dir = os.path.abspath(save_dir)
ds.patch_aug_save_list = set(sel)
ds.patch_aug_save_epoch = 0
ds.patch_aug_save_dir = save_dir
os.makedirs(save_dir, exist_ok=True)

print('Selected ids:', sel)
for img_id in sel:
    pos = ds.idx_list.index(f"{img_id:06d}")
    try:
        _ = ds.__getitem__(pos)
        print('Saved augmented for', img_id)
    except Exception as e:
        print('Failed', img_id, e)

print('Saved files under:', save_dir)
for root, dirs, files in os.walk(save_dir):
    for f in files:
        print(os.path.join(root, f))
