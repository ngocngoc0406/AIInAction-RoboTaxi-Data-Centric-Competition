"""Draft-label Vietnamese street images (star092304/Traffic-sign-detection-VietNam) into the 11-class YOLO-seg format.

Teacher: YOLO11x-seg (COCO) boxes for vehicles / people / traffic lights, the dataset's own sign boxes, SAM2 masks for all.
Person on a motorcycle/bicycle is merged into one Motorcyclist/Cyclist instance; overlaps go to the object nearer the camera.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM, YOLO

COCO_MAP = {2: 0, 5: 1, 7: 2, 6: 3, 3: 4, 1: 6, 0: 8, 9: 10}  # car bus truck train moto bicycle person traffic-light
CONF = {0: 0.35, 1: 0.4, 2: 0.4, 3: 0.5, 4: 0.3, 6: 0.3, 8: 0.35, 10: 0.35}


def content_box(img):
    g = img.max(axis=2)
    rows, cols = np.where(g.max(axis=1) > 12)[0], np.where(g.max(axis=0) > 12)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def dhash(img):
    s = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).reshape(-1))


def read_sign_boxes(lbl, w, h):
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = map(float, p[1:])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def ioa(a, b):
    """Intersection over area of a."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def merge_riders(objs, aux, img_h):
    """objs: list of dict(cls, box). Person sitting on a two-wheeler -> merged into it as Motorcyclist/Cyclist.
    aux: low-confidence two-wheelers usable only as merge targets. Unmatched wide persons low in the frame
    (rider whose raincoat hides the bike) become Motorcyclist."""
    persons = [o for o in objs if o['cls'] == 8]
    wheels = [o for o in objs if o['cls'] in (4, 6)] + aux
    for p in persons:
        pb = p['box']
        best, score = None, 0.0
        for v in wheels:
            vb = v['box']
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            xo = max(0, min(pb[2], vb[2]) - max(pb[0], vb[0]))
            if xo < 0.5 * min(vw, pb[2] - pb[0]):
                continue
            # rider: feet/seat inside the vehicle's vertical span, body above the vehicle's centre
            if not (vb[1] - 0.1 * vh <= pb[3] <= vb[3] + 0.15 * vh):
                continue
            if (pb[1] + pb[3]) / 2 > (vb[1] + vb[3]) / 2:
                continue
            a = xo / min(vw, pb[2] - pb[0]) + ioa(vb, pb)
            if a > score:
                best, score = v, a
        if best is not None:
            best.setdefault('riders', []).append(p)
            p['merged'] = True
            if best in aux:
                aux.remove(best)
                objs.append(best)
        else:
            pw, ph = pb[2] - pb[0], pb[3] - pb[1]
            if pw / max(ph, 1) >= 0.55 and pb[3] > 0.6 * img_h:
                p['cls'] = 5
    out = []
    for o in objs:
        if o.get('merged'):
            continue
        if o.get('riders'):
            o['cls'] = 5 if o['cls'] == 4 else 7
        out.append(o)
    return out


def masks_to_polygon(mask, eps):
    from convert_mapillary import mask_to_polygon
    return mask_to_polygon(mask, eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='external/vn_signs/raw/dataset')
    ap.add_argument('--out', default='dataset_vn')
    ap.add_argument('--teacher', default='yolo11x-seg.pt')
    ap.add_argument('--sam', default='sam2.1_b.pt')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--min-frac', type=float, default=0.0125)
    ap.add_argument('--dup-hamming', type=int, default=12)
    ap.add_argument('--stride', type=int, default=3)
    a = ap.parse_args()
    teacher, sam = YOLO(a.teacher), SAM(a.sam)
    src, out = Path(a.src), Path(a.out)
    stats = {}
    for split_in, split_out in (('train', 'train'), ('val', 'val'), ('test', 'train')):
        imgs = sorted((src / split_in / 'images').glob('*.jpg'))[::a.stride]
        if a.limit:
            imgs = imgs[:a.limit]
        hashes, kept = [], 0
        (out / 'images' / split_out).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split_out).mkdir(parents=True, exist_ok=True)
        for k, ip in enumerate(imgs):
            stem = f'vn_{split_in}_{ip.stem}'
            if (out / 'labels' / split_out / f'{stem}.txt').exists():
                continue
            img0 = cv2.imread(str(ip))
            cb = content_box(img0)
            if cb is None:
                continue
            x0, y0, x1, y1 = cb
            img = np.ascontiguousarray(img0[y0:y1, x0:x1])
            h, w = img.shape[:2]
            if min(h, w) < 200:
                continue
            hsh = dhash(img)
            if any(int(np.unpackbits(hsh ^ o).sum()) <= a.dup_hamming for o in hashes[-300:]):
                continue
            hashes.append(hsh)

            objs = []
            H0, W0 = img0.shape[:2]
            for b in read_sign_boxes(src / split_in / 'labels' / f'{ip.stem}.txt', W0, H0):
                objs.append({'cls': 9, 'box': [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]})
            r = teacher.predict(img, imgsz=960, conf=0.15, iou=0.6, verbose=False, max_det=300)[0]
            aux = []
            for bx, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                if c not in COCO_MAP:
                    continue
                cls = COCO_MAP[c]
                b = [max(0, bx[0]), max(0, bx[1]), min(w, bx[2]), min(h, bx[3])]
                if b[2] - b[0] <= 2 or b[3] - b[1] <= 2:
                    continue
                if cf >= CONF[cls]:
                    objs.append({'cls': cls, 'box': b})
                elif cls in (4, 6):
                    aux.append({'cls': cls, 'box': b})
            for o in objs:
                o['box'] = [max(0, o['box'][0]), max(0, o['box'][1]), min(w, o['box'][2]), min(h, o['box'][3])]
            objs = [o for o in objs if o['box'][2] - o['box'][0] > 2 and o['box'][3] - o['box'][1] > 2]
            objs = merge_riders(objs, aux, h)

            lines = []
            if objs:
                boxes = []
                owners = []
                for i, o in enumerate(objs):
                    for part in [o] + o.get('riders', []):
                        boxes.append(part['box'])
                        owners.append(i)
                ms = []
                for s in range(0, len(boxes), 24):
                    sr = sam.predict(img, bboxes=boxes[s:s + 24], verbose=False)[0]
                    ms += list(sr.masks.data.cpu().numpy().astype(bool)) if sr.masks is not None else [np.zeros((h, w), bool)] * len(boxes[s:s + 24])
                full = [np.zeros((h, w), bool) for _ in objs]
                for m, i, b in zip(ms, owners, boxes):
                    bx0, by0, bx1, by1 = [int(round(v)) for v in b]
                    pad = 0.05
                    px, py = int((bx1 - bx0) * pad) + 2, int((by1 - by0) * pad) + 2
                    clip = np.zeros_like(m)
                    clip[max(0, by0 - py):by1 + py, max(0, bx0 - px):bx1 + px] = True
                    full[i] |= m & clip
                # nearer the camera (lower box bottom) paints last and keeps overlapping pixels
                order = sorted(range(len(objs)), key=lambda i: objs[i]['box'][3])
                canvas = np.full((h, w), -1, np.int32)
                for i in order:
                    canvas[full[i]] = i
                min_short = a.min_frac * max(w, h)
                eps = max(0.5, 0.0008 * max(w, h))
                for i, o in enumerate(objs):
                    m = canvas == i
                    ys, xs = np.nonzero(m)
                    if len(xs) < 20:
                        continue
                    if min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) < min_short:
                        continue
                    poly = masks_to_polygon(m, eps)
                    if poly is None:
                        continue
                    poly = np.clip(poly / np.array([w, h], np.float32), 0, 1)
                    lines.append(f"{o['cls']} " + ' '.join(f'{x:.5f} {y:.5f}' for x, y in poly))
                    stats[o['cls']] = stats.get(o['cls'], 0) + 1
            cv2.imwrite(str(out / 'images' / split_out / f'{stem}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / 'labels' / split_out / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
            kept += 1
            if k % 200 == 0:
                print(f'{split_in} {k}/{len(imgs)} kept={kept} stats={dict(sorted(stats.items()))}', flush=True)
        print(f'{split_in}: kept {kept}/{len(imgs)}', flush=True)
    print('final stats', dict(sorted(stats.items())))


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
