"""Compiled vs eager forward / gradient agreement of every mixer on the GPU (float32, TF32 off).

    python -m trilevel_v1.nets2.check_compile
Tolerance fixed in advance: max |compiled - eager| <= 1e-4 + 1e-3 max |eager| for the scores and every gradient."""
from __future__ import annotations

import torch

from . import bench as BN, model as M


def main(names=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bad = 0
    for name, mix in BN.MIXERS.items():
        if names and name not in names:
            continue
        torch._dynamo.reset()
        gm = BN.genome(mix)
        net = M.build(gm, 16, [37, 38, 39], "cuda")
        x = torch.randn(3, 64, BN.W, 16, device="cuda")
        out = net(x)
        out.square().sum().backward()
        ge = [p.grad.clone() for p in net.parameters()]
        net.zero_grad()
        oc = torch.compile(net, dynamic=False)(x)
        oc.square().sum().backward()
        worst = 0.0
        for a, b in [(oc, out)] + [(p.grad, g) for p, g in zip(net.parameters(), ge)]:
            err = (a - b).abs().max().item()
            tol = 1e-4 + 1e-3 * b.abs().max().item()
            worst = max(worst, err / tol)
        ok = worst <= 1.0
        bad += not ok
        print(f"{name:8s} worst error / tolerance = {worst:.3f}  {'OK' if ok else 'FAIL'}", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
