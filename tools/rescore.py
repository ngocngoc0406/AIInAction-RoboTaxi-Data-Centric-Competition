"""Re-score existing submission zips with the notebook's embedded grader (platform-style ONNX inference)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_submission as es  # noqa: E402

ROOT = es.ROOT


def main():
    import os, shutil, types
    sys.stdout.reconfigure(encoding='utf-8')
    if sys.platform == 'win32':
        os.symlink = lambda src, dst, *_, **__: shutil.copyfile(src, dst)
        res = types.ModuleType('resource'); res.RUSAGE_SELF = 0
        res.getrusage = lambda who: types.SimpleNamespace(ru_maxrss=0)
        sys.modules.setdefault('resource', res)
    ns = es.load_notebook_ns()
    work = ROOT / 'work_rescore'
    sc = ns['load_selfcheck'](ns['SELFCHECK_BUNDLE'], work / '_selfcheck')
    val_img, val_lbl = ROOT / 'dataset_fast' / 'images' / 'val', ROOT / 'dataset_fast' / 'labels' / 'val'
    allv = sorted(p for p in val_img.iterdir() if p.suffix == '.jpg')
    sets = {'VN': [p for p in allv if p.stem.startswith('vn_')],
            'Mapillary': [p for p in allv if not p.stem.startswith('vn_')],
            'All': allv}
    summary = []
    for z in sys.argv[1:]:
        for name, imgs in sets.items():
            print(f'\n##### {Path(z).name} | {name}: {len(imgs)} anh', flush=True)
            pred, _ = ns['run_platform_inference'](Path(z), imgs, work / f'_{Path(z).stem}_{name}', sc)
            r = ns['print_score'](ns['score_predictions'](pred, val_lbl, imgs, sc), ns['CLASSES'], ns['CLASS_DISPLAY_VI'])
            summary.append((Path(z).name, name, len(imgs), r['map50_95'], r['map50']))
    print('\n===== TONG KET =====')
    for s in summary:
        print(f'{s[0]:28s} {s[1]:10s} {s[2]:4d} anh  mAP50-95 {s[3]*100:6.2f}  mAP50 {s[4]*100:6.2f}')


if __name__ == '__main__':
    main()
