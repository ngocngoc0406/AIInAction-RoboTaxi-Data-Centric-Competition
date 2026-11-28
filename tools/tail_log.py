"""Follow a training log and replay it raw, so Ultralytics' progress bars and colours render as in a live terminal."""
import os
import sys
import time

path = sys.argv[1] if len(sys.argv) > 1 else r'D:\HKT\train_fast.log'
os.system('')  # enable ANSI escape processing in the Windows console
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.system(f'title Training log - {os.path.basename(path)}')

with open(path, 'rb') as f:
    sys.stdout.write(f.read().decode('utf-8', 'replace'))
    sys.stdout.flush()
    while True:
        chunk = f.read()
        if chunk:
            sys.stdout.write(chunk.decode('utf-8', 'replace'))
            sys.stdout.flush()
        else:
            time.sleep(0.5)
