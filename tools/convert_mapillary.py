"""Convert Mapillary Vistas v2.0 instance masks to the competition's 11-class YOLO-seg format.

Rules follow labeling_guideline.md: rider + two-wheeler -> one Motorcyclist/Cyclist instance, visible pixels only,
objects whose visible bbox short side < 1.25% of the image long side are dropped, crowd regions are greyed out.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['Car', 'Bus', 'Truck', 'Other vehicle', 'Motorcycle', 'Motorcyclist', 'Bicycle', 'Cyclist', 'Pedestrian', 'Sign', 'Traffic light']

DIRECT = {
    'object--vehicle--car': 0,
    'object--vehicle--bus': 1,
    'object--vehicle--truck': 2,
    'object--vehicle--other-vehicle': 3,
    'object--vehicle--trailer': 3,
    'object--vehicle--caravan': 3,
    'object--vehicle--on-rails': 3,
    'human--person--individual': 8,
    'object--traffic-sign--front': 9,
    'object--traffic-sign--back': 9,
    'object--traffic-sign--direction-front': 9,
    'object--traffic-sign--direction-back': 9,
    'object--traffic-sign--information-parking': 9,
    'object--traffic-sign--temporary-front': 9,
    'object--traffic-sign--temporary-back': 9,
    'object--traffic-light--general-single': 10,
    'object--traffic-light--pedestrians': 10,
    'object--traffic-light--general-upright': 10,
    'object--traffic-light--general-horizontal': 10,
    'object--traffic-light--cyclists': 10,
    'object--traffic-light--other': 10,
}
MOTO, BIKE = 'object--vehicle--motorcycle', 'object--vehicle--bicycle'
RIDERS = {'human--rider--motorcyclist': 5, 'human--rider--bicyclist': 7, 'human--rider--other-rider': None}
# Unlabelled crowds of our classes: grey them out so they are not learnt as background.
IGNORE = {'object--vehicle--vehicle-group', 'human--person--person-group', 'object--traffic-sign--ambiguous'}

LABELS = [l['name'] for l in json.load(open(ROOT / 'config_v2.0.json'))['labels']]
LID = {n: i for i, n in enumerate(LABELS)}


def merge_multi_segment(segments):
    """Join several contours into one polygon via zero-width bridges between nearest points (as ultralytics does)."""
    segments = [np.asarray(s, dtype=np.float32).reshape(-1, 2) for s in segments]
    idx_list = [[] for _ in segments]
    for i in range(1, len(segments)):
        d = ((segments[i - 1][:, None, :] - segments[i][None, :, :]) ** 2).sum(-1)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        idx_list[i - 1].append(a)
        idx_list[i].append(b)
    out = []
    for k in range(2):
        if k == 0:
            for i, idx in enumerate(idx_list):
                if len(idx) == 2 and idx[0] > idx[1]:
                    idx = idx[::-1]
                    segments[i] = segments[i][::-1, :]
                segments[i] = np.roll(segments[i], -idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]])
                if i in (0, len(idx_list) - 1):
                    out.append(segments[i])
                else:
                    idx = [0, idx[1] - idx[0]]
                    out.append(segments[i][idx[0]:idx[1] + 1])
        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in (0, len(idx_list) - 1):
                    idx = idx_list[i]
                    nidx = abs(idx[1] - idx[0])
                    out.append(segments[i][nidx:])
    return np.concatenate(out)


def mask_to_polygon(mask, eps):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < 4:
            continue
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) >= 3:
            polys.append(c)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0].astype(np.float32)
    polys.sort(key=lambda p: (p[:, 0].min(), p[:, 1].min()))
    return merge_multi_segment(polys)


def process(job):
    split_in, split_out, stem, out_root, max_side, min_frac, grey_ignore = job
    img_path = ROOT / split_in / 'images' / f'{stem}.jpg'
    inst_path = ROOT / split_in / 'v2.0' / 'instances' / f'{stem}.png'
    out_img = out_root / 'images' / split_out / f'{stem}.jpg'
    out_lbl = out_root / 'labels' / split_out / f'{stem}.txt'
    if out_lbl.exists() and out_img.exists():
        return stem, None
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    inst = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED)
    if img is None or inst is None:
        return stem, 'read-failed'
    h0, w0 = inst.shape
    if img.shape[:2] != (h0, w0):
        img = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_AREA)
    s = min(1.0, max_side / max(h0, w0))
    w, h = round(w0 * s), round(h0 * s)
    if s < 1.0:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        inst = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
    lab = inst // 256

    if grey_ignore:
        ign = np.isin(lab, [LID[n] for n in IGNORE])
        if ign.any():
            img[ign] = 114

    ids = np.unique(inst)
    objs = {}  # instance value -> (class name, mask)
    for v in ids:
        name = LABELS[v // 256]
        if name in DIRECT or name in RIDERS or name in (MOTO, BIKE):
            objs[int(v)] = name

    vehicles = {v: n for v, n in objs.items() if n in (MOTO, BIKE) or DIRECT.get(n) == 3}
    k = max(3, round(0.006 * max(w, h)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    groups = {}  # key -> [class id, mask]
    for v, n in objs.items():
        if n in DIRECT:
            groups[v] = [DIRECT[n], inst == v]
        elif n == MOTO:
            groups[v] = [4, inst == v]
        elif n == BIKE:
            groups[v] = [6, inst == v]

    for v, n in objs.items():
        if n not in RIDERS:
            continue
        rmask = inst == v
        near = cv2.dilate(rmask.astype(np.uint8), kernel).astype(bool)
        best, best_cnt = None, 0
        for vv, vn in vehicles.items():
            cnt = int(np.count_nonzero(near & (inst == vv)))
            if cnt > best_cnt:
                best, best_cnt = vv, cnt
        if best is not None and best_cnt >= 10:
            g = groups[best]
            g[1] = g[1] | rmask
            if g[0] == 4:
                g[0] = 5
            elif g[0] == 6:
                g[0] = 7
        elif RIDERS[n] is not None:
            groups[v] = [RIDERS[n], rmask]

    min_short = min_frac * max(w, h)
    eps = max(0.5, 0.0008 * max(w, h))
    lines = []
    stats = [0] * len(CLASSES)
    for cls, m in groups.values():
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if min(bw, bh) < min_short:
            continue
        poly = mask_to_polygon(m, eps)
        if poly is None:
            continue
        poly = poly / np.array([w, h], dtype=np.float32)
        poly = np.clip(poly, 0, 1)
        lines.append(f'{cls} ' + ' '.join(f'{x:.5f} {y:.5f}' for x, y in poly))
        stats[cls] += 1

    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_lbl.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl.write_text('\n'.join(lines) + ('\n' if lines else ''))
    return stem, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'dataset_yolo'))
    ap.add_argument('--max-side', type=int, default=1280)
    ap.add_argument('--min-frac', type=float, default=0.0125)
    ap.add_argument('--no-grey', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    jobs = []
    for split_in, split_out in (('training', 'train'), ('validation', 'val')):
        stems = sorted(p.stem for p in (ROOT / split_in / 'v2.0' / 'instances').glob('*.png'))
        if a.limit:
            stems = stems[:a.limit]
        jobs += [(split_in, split_out, s, out, a.max_side, a.min_frac, not a.no_grey) for s in stems]
    totals = [0] * len(CLASSES)
    errors = []
    with Pool(a.workers) as pool:
        for i, (stem, st) in enumerate(pool.imap_unordered(process, jobs, chunksize=8), 1):
            if isinstance(st, str):
                errors.append((stem, st))
            elif st:
                totals = [t + x for t, x in zip(totals, st)]
            if i % 500 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    (out / 'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames:\n' +
                                   ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    print('instances written this run:', dict(zip(CLASSES, totals)))
    print('errors:', errors[:20], len(errors))


if __name__ == '__main__':
    sys.exit(main())
