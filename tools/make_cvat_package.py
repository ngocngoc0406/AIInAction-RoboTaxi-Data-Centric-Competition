"""Package Vietnamese images + draft labels for review in CVAT ("Ultralytics YOLO Segmentation 1.0" import format).

vn_review_val.zip  : random VN val images (to make the local score trustworthy).
vn_review_train.zip: VN train images most likely to hold draft-label errors (Truck/Bus, parked motorcycles, pedestrians
                     on the road, cyclists), for a short fine-tune after the main run.
"""
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['Car', 'Bus', 'Truck', 'Other vehicle', 'Motorcycle', 'Motorcyclist', 'Bicycle', 'Cyclist', 'Pedestrian', 'Sign', 'Traffic light']
OUT = ROOT / 'cvat'
N = 150


def counts(lbl):
    c = [0] * len(CLASSES)
    for l in lbl.read_text().splitlines():
        if l.strip():
            c[int(l.split()[0])] += 1
    return c


def pack(name, lbls):
    OUT.mkdir(exist_ok=True)
    zpath = OUT / f'{name}.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('data.yaml', 'path: .\ntrain: images/train\nnames:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
        listing = []
        for lbl in lbls:
            img = lbl.parent.parent.parent / 'images' / lbl.parent.name / f'{lbl.stem}.jpg'
            z.write(img, f'images/train/{img.name}')
            z.write(lbl, f'labels/train/{lbl.name}')
            listing.append(f'images/train/{img.name}')
        z.writestr('train.txt', '\n'.join(listing) + '\n')
    print(f'{zpath}: {len(lbls)} images, {zpath.stat().st_size / 1e6:.1f} MB')


def main():
    val = sorted((ROOT / 'dataset_vn' / 'labels' / 'val').glob('*.txt'))
    pack('vn_review_val', sorted(random.Random(53).sample(val, min(N, len(val)))))

    train = [p for p in (ROOT / 'dataset_fast' / 'labels' / 'train').glob('vn_*.txt')]
    def score(p):
        c = counts(p)
        return 3 * (c[1] + c[2] + c[3]) + 2 * (c[4] + c[6] + c[7]) + c[8]
    pack('vn_review_train', sorted(sorted(train, key=score, reverse=True)[:N]))


if __name__ == '__main__':
    main()
