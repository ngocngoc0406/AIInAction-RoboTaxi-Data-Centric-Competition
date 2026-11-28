"""Short fine-tune from the final checkpoint: low LR, no mosaic, rare classes repeated more.

Round 2 of training (after the public score 58.66): aims at the weak classes (Other vehicle, Motorcycle, Bicycle,
Cyclist, Pedestrian), which each count 1/11 of mask mAP.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ROOT, build_lists  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=str(ROOT / 'submissions' / 'final.pt'))
    ap.add_argument('--out', default=str(ROOT / 'dataset_fast'))
    ap.add_argument('--vn-repeat', type=int, default=2)
    ap.add_argument('--rare-repeat', type=int, default=3)
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--lr0', type=float, default=0.002)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--name', default='ft')
    a = ap.parse_args()
    yaml = build_lists(Path(a.out), a.vn_repeat, a.rare_repeat)
    from ultralytics import YOLO
    model = YOLO(a.weights)
    model.train(data=str(yaml), imgsz=640, epochs=100, time=a.hours, batch=a.batch, seed=0, deterministic=True,
                device=0, workers=a.workers, project=str(ROOT / 'runs'), name=a.name, exist_ok=True,
                optimizer='SGD', lr0=a.lr0, lrf=0.1, momentum=0.937, warmup_epochs=0, mosaic=0.0, close_mosaic=0,
                save_period=1, val=False, plots=False)
    print('last:', model.trainer.last)


if __name__ == '__main__':
    main()
