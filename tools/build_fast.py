"""Build dataset_fast/: pruned training set at 640 px long side.

Mapillary train: keep empty images (background), all images with Bus/Truck/Other/2-wheelers/Pedestrian, and a random
subset of Car/Sign/Light-only images. Vietnamese train: drop sign-only close-ups. Val: all VN val + a Mapillary subset.
"""
import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'dataset_fast'


def classes_of(lbl):
    return {int(l.split(' ', 1)[0]) for l in lbl.read_text().splitlines() if l.strip()}


def job(args):
    img_src, lbl_src, split, max_side = args
    out_img = OUT / 'images' / split / f'{lbl_src.stem}.jpg'
    out_lbl = OUT / 'labels' / split / lbl_src.name
    if not out_img.exists():
        img = cv2.imread(str(img_src))
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl.write_bytes(lbl_src.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep-plain', type=int, default=1500)
    ap.add_argument('--val-mapillary', type=int, default=500)
    ap.add_argument('--max-side', type=int, default=640)
    a = ap.parse_args()
    rng = random.Random(0)
    jobs, stats = [], {}

    def add(img, lbl, split, tag):
        jobs.append((img, lbl, split, a.max_side))
        stats[tag] = stats.get(tag, 0) + 1

    plain = []
    for lbl in sorted((ROOT / 'dataset_yolo' / 'labels' / 'train').glob('*.txt')):
        img = ROOT / 'dataset_960' / 'images' / 'train' / f'{lbl.stem}.jpg'
        c = classes_of(lbl)
        if not c:
            add(img, lbl, 'train', 'mapillary_empty')
        elif c <= {0, 9, 10}:
            plain.append((img, lbl))
        else:
            add(img, lbl, 'train', 'mapillary_useful')
    for img, lbl in rng.sample(plain, min(a.keep_plain, len(plain))):
        add(img, lbl, 'train', 'mapillary_car_sign_only')
    stats['mapillary_dropped'] = len(plain) - min(a.keep_plain, len(plain))

    for lbl in sorted((ROOT / 'dataset_vn' / 'labels' / 'train').glob('*.txt')):
        c = classes_of(lbl)
        if c <= {9}:
            stats['vn_dropped_sign_only'] = stats.get('vn_dropped_sign_only', 0) + 1
            continue
        add(ROOT / 'dataset_vn' / 'images' / 'train' / f'{lbl.stem}.jpg', lbl, 'train', 'vn_train')

    for lbl in sorted((ROOT / 'dataset_vn' / 'labels' / 'val').glob('*.txt')):
        add(ROOT / 'dataset_vn' / 'images' / 'val' / f'{lbl.stem}.jpg', lbl, 'val', 'vn_val')
    mval = sorted((ROOT / 'dataset_yolo' / 'labels' / 'val').glob('*.txt'))
    for lbl in rng.sample(mval, a.val_mapillary):
        add(ROOT / 'dataset_960' / 'images' / 'val' / f'{lbl.stem}.jpg', lbl, 'val', 'mapillary_val')

    for s in ('train', 'val'):
        (OUT / 'images' / s).mkdir(parents=True, exist_ok=True)
        (OUT / 'labels' / s).mkdir(parents=True, exist_ok=True)
    with Pool(10) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, jobs, chunksize=32), 1):
            if i % 3000 == 0:
                print(i, '/', len(jobs), flush=True)
    print(stats)


if __name__ == '__main__':
    main()
