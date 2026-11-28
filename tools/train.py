"""Train yolo26n-seg on the combined dataset (Mapillary 11-class + Vietnamese draft labels) with oversampling.

Builds dataset_combined/ (hard links), a train list where Vietnamese images and images with rare classes are repeated,
then trains with the notebook's arguments. Export/self-check/zip is done afterwards by the official notebook.
"""
import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['Car', 'Bus', 'Truck', 'Other vehicle', 'Motorcycle', 'Motorcyclist', 'Bicycle', 'Cyclist', 'Pedestrian', 'Sign', 'Traffic light']
RARE = {3, 4, 5, 6, 7}


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_combined(out):
    sources = [(ROOT / 'dataset_960' / 'images', ROOT / 'dataset_yolo' / 'labels'),
               (ROOT / 'dataset_vn' / 'images', ROOT / 'dataset_vn' / 'labels')]
    for split in ('train', 'val'):
        (out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split).mkdir(parents=True, exist_ok=True)
        for img_dir, lbl_dir in sources:
            for img in (img_dir / split).glob('*.jpg'):
                lbl = lbl_dir / split / f'{img.stem}.txt'
                if not lbl.exists():
                    continue
                link(img, out / 'images' / split / img.name)
                link(lbl, out / 'labels' / split / lbl.name)


def build_lists(out, vn_repeat, rare_repeat):
    items = []
    for img in sorted((out / 'images' / 'train').glob('*.jpg')):
        lbl = out / 'labels' / 'train' / f'{img.stem}.txt'
        cls = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()}
        n = vn_repeat if img.stem.startswith('vn_') else (rare_repeat if cls & RARE else 1)
        items += [str(img.resolve())] * n
    (out / 'train_list.txt').write_text('\n'.join(items) + '\n')
    yaml = out / 'data_train.yaml'
    yaml.write_text(f'path: {out.resolve()}\ntrain: {(out / "train_list.txt").resolve()}\nval: images/val\nnames:\n' +
                    ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    print(f'train list: {len(items)} entries, {len(set(items))} unique images')
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'dataset_combined'))
    ap.add_argument('--vn-repeat', type=int, default=3)
    ap.add_argument('--rare-repeat', type=int, default=2)
    ap.add_argument('--hours', type=float, default=10.0)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default='combined')
    ap.add_argument('--fraction', type=float, default=1.0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--skip-build', action='store_true')
    ap.add_argument('--no-val', action='store_true', help='skip per-epoch validation (saves RAM: no val worker processes)')
    a = ap.parse_args()
    out = Path(a.out)
    if not a.skip_build:
        build_combined(out)
    yaml = build_lists(out, a.vn_repeat, a.rare_repeat)

    from ultralytics import YOLO
    if a.resume:
        YOLO(str(ROOT / 'runs' / a.name / 'weights' / 'last.pt')).train(resume=True)
        return
    model = YOLO('yolo26n-seg.pt')
    model.train(data=str(yaml), imgsz=640, epochs=a.epochs, time=a.hours or None, batch=a.batch, seed=a.seed,
                deterministic=True, device=0, workers=a.workers, patience=100, plots=True, fraction=a.fraction,
                project=str(ROOT / 'runs'), name=a.name, exist_ok=True, close_mosaic=5, save_period=1, val=not a.no_val)
    print('best:', model.trainer.best)


if __name__ == '__main__':
    main()
