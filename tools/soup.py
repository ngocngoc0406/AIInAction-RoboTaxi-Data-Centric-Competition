"""Average the weights of several checkpoints of the same yolo26n-seg run ("model soup"), no extra training.

usage: python tools/soup.py out.pt a.pt b.pt [c.pt ...]
"""
import sys

import torch


def net(ck):
    return ck['ema'] if ck.get('ema') is not None else ck['model']


def main():
    out, srcs = sys.argv[1], sys.argv[2:]
    cks = [torch.load(s, map_location='cpu', weights_only=False) for s in srcs]
    sds = [net(c).float().state_dict() for c in cks]
    avg = {}
    for k, v in sds[0].items():
        avg[k] = (sum(sd[k] for sd in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v
    base = cks[0]
    m = net(base).float()
    m.load_state_dict(avg)
    base.update(model=m.half(), ema=None, optimizer=None, updates=None, scaler=None)
    torch.save(base, out)
    print('soup of', srcs, '->', out)


if __name__ == '__main__':
    main()
