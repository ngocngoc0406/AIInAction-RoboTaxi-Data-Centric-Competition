"""Export a trained .pt to submission.zip with the official notebook's own code, then score it with the embedded grader.

Runs the notebook's definition cells (constants + helper libraries 1-4) unchanged, so export arguments, self-check and
zip packaging are exactly what the platform expects.
"""
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_notebook_ns():
    nb = json.load(open(ROOT / 'train_and_export.ipynb', encoding='utf-8'))
    ns = {'__name__': 'nb'}
    for i in range(1, 6):
        exec(compile(''.join(nb['cells'][i]['source']), f'cell{i}', 'exec'), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('weights')
    ap.add_argument('--work', default=str(ROOT / 'work'))
    ap.add_argument('--val', default=str(ROOT / 'dataset_fast'))
    ap.add_argument('--n-mapillary', type=int, default=300)
    ap.add_argument('--no-eval', action='store_true')
    ap.add_argument('--team-id', type=int, default=48)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    if sys.platform == 'win32':
        os.symlink = lambda src, dst, *_, **__: shutil.copyfile(src, dst)  # no symlink rights on Windows
        import types
        res = types.ModuleType('resource')  # Unix-only; the grader uses it only to report peak RSS
        res.RUSAGE_SELF = 0
        res.getrusage = lambda who: types.SimpleNamespace(ru_maxrss=0)
        sys.modules.setdefault('resource', res)

    ns = load_notebook_ns()
    from ultralytics import YOLO
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    sc = ns['load_selfcheck'](ns['SELFCHECK_BUNDLE'], work / '_selfcheck')
    sub = ns['make_submission'](Path(a.weights), work, YOLO, sc)
    if a.no_eval:
        write_run_report(a, ns, sub, {})
        return
    val_img, val_lbl = Path(a.val) / 'images' / 'val', Path(a.val) / 'labels' / 'val'
    allv = sorted(p for p in val_img.iterdir() if p.suffix == '.jpg')
    vn = [p for p in allv if p.stem.startswith('vn_')]
    mp = [p for p in allv if not p.stem.startswith('vn_')]
    mp = sorted(random.Random(0).sample(mp, min(a.n_mapillary, len(mp))))
    results = {}
    for name, imgs in (('VN val (nhan nhap)', vn), ('Mapillary val', mp)):
        if not imgs:
            continue
        print(f'\n##### {name}: {len(imgs)} anh')
        pred, summ = ns['run_platform_inference'](sub['zip'], imgs, work / f'_eval_{len(results)}', sc)
        res = ns['score_predictions'](pred, val_lbl, imgs, sc)
        results[name] = ns['print_score'](res, ns['CLASSES'], ns['CLASS_DISPLAY_VI'])
    evals = {k: {kk: v[kk] for kk in ('map50_95', 'score', 'map50', 'per_class_ap')} for k, v in results.items()}
    write_run_report(a, ns, sub, evals)
    print('submission:', sub['zip'])


def write_run_report(a, ns, sub, evals):
    import yaml
    weights = Path(a.weights)
    args_yaml = weights.parent.parent / 'args.yaml'
    data_dir = Path(a.val)
    counts = {s: len(list((data_dir / 'images' / s).glob('*.jpg'))) for s in ('train', 'val')}
    report = {
        'team_id': a.team_id,
        'train_seed': 0,
        'note': 'Huan luyen bang tools/train.py (cung tham so voi o Buoc 3 cua notebook, them oversample anh VN x3); '
                'xuat ONNX, tu kiem tra va dong goi bang chinh ma cua train_and_export.ipynb (tools/export_submission.py).',
        'datasets': {
            'Mapillary Vistas v2.0': 'tools/convert_mapillary.py -> 11 lop, xem DATASETS.md',
            'star092304/Traffic-sign-detection-VietNam (HF, CC-BY-4.0)': 'nhan nhap YOLO11x-seg + SAM2, tools/pseudo_label_vn.py',
            'pruning': 'tools/build_fast.py',
        },
        'dataset_dir': str(data_dir),
        'image_counts': counts,
        'train_args': yaml.safe_load(args_yaml.read_text()) if args_yaml.exists() else None,
        'best_weights': str(weights),
        'best_sha256': ns['sha256_file'](weights),
        'model_onnx_sha256': sub['model_sha256'],
        'export_args': sub['export_args'],
        'versions': {n: ns['package_version'](n) for n in ('ultralytics', 'torch', 'onnx', 'onnxslim', 'onnxruntime', 'numpy')},
        'eval_embedded_grader': evals,
    }
    out = Path(sub['zip']).parent / 'run_report.json'
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print('run_report:', out)


if __name__ == '__main__':
    main()
