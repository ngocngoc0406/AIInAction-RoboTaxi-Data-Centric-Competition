#!/bin/bash
# Export + score the epoch-17 checkpoint, then the final model when training ends.
cd /d/HKT
export_one() {  # $1 = checkpoint, $2 = tag, $3 = n mapillary val images
  cp "$1" "submissions/$2.pt"
  python tools/export_submission.py "submissions/$2.pt" --work "work_$2" --n-mapillary "$3" > "submissions/export_$2.log" 2>&1
  cp "work_$2/submission/submission.zip" "submissions/submission_$2.zip"
  cp "work_$2/submission/run_report.json" "submissions/run_report_$2.json"
  echo "$(date +%H:%M) $2: $(grep -a 'mask mAP' submissions/export_$2.log | tr '\n' ' ')"
}
until [ -f runs/fast/weights/epoch16.pt ] || ! tasklist | grep -q python; do sleep 60; done
sleep 60
[ -f runs/fast/weights/epoch16.pt ] && export_one runs/fast/weights/epoch16.pt epoch17 0
while grep -q . <(tasklist | grep -i "python.exe") && ! grep -q "epochs completed" train_fast.log; do sleep 60; done
sleep 120
export_one runs/fast/weights/last.pt final 300
