"""Downscale dataset_yolo images to a smaller long side and pack images/ + labels/ into a zip for Colab/Kaggle."""
import sys, zipfile
from multiprocessing import Pool
from pathlib import Path
import cv2

SRC, MAX_SIDE = Path('dataset_yolo'), int(sys.argv[1]) if len(sys.argv) > 1 else 960
DST = Path(f'dataset_{MAX_SIDE}')

def resize(p):
    out = DST / p.relative_to(SRC)
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

if __name__ == '__main__':
    imgs = sorted(SRC.glob('images/*/*.jpg'))
    with Pool(10) as pool:
        for i, _ in enumerate(pool.imap_unordered(resize, imgs, chunksize=32), 1):
            if i % 2000 == 0:
                print(i, flush=True)
    with zipfile.ZipFile(f'{DST}.zip', 'w', zipfile.ZIP_STORED) as zf:
        for p in sorted(DST.glob('images/*/*.jpg')):
            zf.write(p, p.relative_to(DST).as_posix())
        for p in sorted(SRC.glob('labels/*/*.txt')):
            zf.write(p, p.relative_to(SRC).as_posix())
    print('done', Path(f'{DST}.zip').stat().st_size / 1e9, 'GB')
