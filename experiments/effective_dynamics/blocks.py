"""Endpoint block interventions and a paired scaling control on fresh CPU runs."""
from collections import namedtuple
import argparse
from pathlib import Path
import time
import math
import torch
from study import configure, RAW, tables, draw, DTYPE, save, objective, forward, dot
from algebra import augmented, probe

Spec = namedtuple("Spec","task width depth batch lr")
BASE = Spec("digits_relu",32,3,128,.03)
DESIGNS = dict(base=BASE, large_step=BASE._replace(lr=.06),
               small_step=BASE._replace(lr=.015), small_batch=BASE._replace(batch=32),
               large_batch=BASE._replace(batch=512), wide=BASE._replace(width=64),
               deep=BASE._replace(depth=5), skip=BASE._replace(task="digits_residual"),
               smooth=BASE._replace(task="abalone_tanh"),
               conv=BASE._replace(task="digits_conv"))
TIMES = (0, 32, 256)
HORIZONS = (1, 8, 32, 128, 256)


def init(spec, runs, inputs, outputs):
    act = spec.task.split("_")[1]
    dims = [inputs]+[spec.width]*spec.depth+[outputs]
    shapes = list(zip(dims,dims[1:]))
    if act == "conv":
        shapes = [(9,6),(6,6),(54,32),(32,10)]
    w = []
    for i,(a,b) in enumerate(shapes):
        var = 1 if i == len(shapes)-1 or act == "tanh" else (
            .5 if act == "residual" and i>0 else 2)
        w.append((torch.randn(runs,b,a+1,dtype=DTYPE)*math.sqrt(var/a)).requires_grad_())
    return w


def network(w,x,act):
    if act != "conv":
        return forward(w,x,act)[0]
    r,n,_ = x.shape
    # 3x3 valid convolution, 1x1 convolution, 2x2 average pool, affine hidden, head.
    h = x.reshape(r,n,8,8).unfold(2,3,1).unfold(3,3,1).reshape(r,n*36,9)
    for p in w[:2]:
        h = (augmented(h) @ p.mT).relu()
    pool = h.reshape(r,n,3,2,3,2,6).mean((3,5)).reshape(r,n,54)
    last = (augmented(pool) @ w[2].mT).relu()
    return [x,pool,last,augmented(last) @ w[3].mT]


def parts(delta, mode):
    if mode == "layer":
        return [[a if i == j else torch.zeros_like(a) for j,a in enumerate(delta)]
                for i in range(len(delta))]
    # Group rows mod four across all layers.
    return [[a*(torch.arange(a.shape[1])%4 == i)[None,:,None] for a in delta]
            for i in range(4)]


def decompose(w,x,act,groups):
    y0 = network(w,x,act)[-1]
    vals = [y0]
    for mask in range(1,1<<len(groups)):
        weights = [v+sum(g[j] for i,g in enumerate(groups) if mask & (1<<i))
                   for j,v in enumerate(w)]
        vals.append(network(weights,x,act)[-1])
    change = vals[-1]-y0
    for i in range(len(groups)):
        for mask in range(len(vals)):
            if mask & (1<<i):
                vals[mask] = vals[mask]-vals[mask^(1<<i)]
    orders = [sum(v for m,v in enumerate(vals) if m.bit_count()==k)
              for k in range(1,len(groups)+1)]
    return change, orders


@torch.no_grad()
def intervention(spec,label,t,s,before,w,x):
    act = spec.task.split("_")[1]
    delta = [q-p for p,q in zip(before,w)]
    norm = lambda a: dot(a,a).sqrt()
    records = []
    g = torch.Generator().manual_seed(3011+1000*t+s)
    for direction in ("trained","random_sign"):
        d = delta if direction == "trained" else [
            a*(2*torch.randint(0,2,a.shape,generator=g)-1) for a in delta]
        for mode in ("layer","rows"):
            if direction != "trained" and mode == "rows":
                continue
            for scale in ((1.,.5,.25,.125) if mode == "layer" and s in (1,32,256) else (1.,)):
                y,terms = decompose(before,x,act,parts([scale*a for a in d],mode))
                res = torch.stack([norm(y-sum(terms[:k])) for k in range(1,len(terms)+1)])
                if not torch.isfinite(res).all() or res[-1].max()>1e-9:
                    raise ArithmeticError(f"reconstruction {label} {t} {s}")
                for run in range(len(x)):
                    row = dict(design=label,seed=run,t=t,H=s,blocks=mode,
                               direction=direction,scale=scale,count=len(terms),
                               step_norm=float(sum(a[run].square().sum() for a in d).sqrt()*scale),
                               output=float(norm(y)[run]))
                    for k in range(6):
                        row[f"order{k+1}"] = float(norm(terms[k])[run]) if k < len(terms) else ""
                        row[f"error{k+1}"] = float(res[k,run]) if k < len(terms) else ""
                    records.append(row)
    return records


def run(label,runs):
    spec = DESIGNS[label]
    act = spec.task.split("_")[1]
    # Paired stream for the batch schedule even when widths differ.
    torch.manual_seed(38611)
    rng = torch.Generator().manual_seed(13429)
    (train,test), _ = tables(spec.task,runs,"cpu")
    w = init(spec,runs,train[0].shape[2],train[1].shape[2])
    opt = torch.optim.SGD(w,lr=spec.lr)
    snapshots, rows, traces = {},[],[]
    xx,yy = (v[:,:256] for v in test)
    for t in range(513):
        if t in TIMES:
            snapshots[t] = [p.detach().clone() for p in w]
        for a,base in snapshots.items():
            if t-a in HORIZONS:
                rows.extend(intervention(spec,label,a,t-a,base,w,xx))
        if t%8 == 0:
            with torch.no_grad():
                h = network(w,xx,act)
                l = probe(h[-2],yy,1)[0]
                z = h[-2]-h[-2].mean(1,keepdim=True)
                rank = z.square().sum((1,2)).square()/(z.mT@z).square().sum((1,2)).clamp_min(1e-30)
                loss = objective(h[-1],yy)
                for j in range(runs):
                    traces.append(dict(design=label,seed=j,t=t,linear=l[j].item(),
                                       rank=rank[j].item(),loss=loss[j].item()))
        if t < 512:
            x,y = draw(train,runs,rng,spec.batch)
            opt.zero_grad(set_to_none=True)
            objective(network(w,x,act)[-1],y).sum().backward()
            opt.step()
    return rows,traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RAW)
    parser.add_argument("--runs",type=int,default=6)
    parser.add_argument("--only",nargs="+",choices=DESIGNS,default=DESIGNS)
    args = parser.parse_args()
    configure()
    for label in args.only:
        start = time.perf_counter()
        rows,traces = run(label,args.runs)
        save(args.out/f"blocks_{label}.csv", rows)
        save(args.out/f"trace_{label}.csv", traces)
        print(label,len(rows),round(time.perf_counter()-start,2),flush=True)
