"""Refresh adaptive moments with the finite-population covariance correction."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from study import (BATCH, H, ORIGINS, RAW, SETTINGS, OPTIMIZERS, configure, replay, observe,
                   residual, forward, fields, contraction)
from algebra import augmented
from predict import moments,advance


def batch_moments(w,act,train,batch=BATCH,second=True):
    """Exact coordinatewise first two moments for sampling distinct rows."""
    x,y = train
    h,g = forward(w,x,act)
    r = residual(h[-1],y)
    mean = fields(w,h,g,r,act)
    square = []
    if second:
        m = x.shape[1]
        factor = (m-batch)/(batch*(m-1))
        for j in reversed(range(len(w))):
            sq = r.square().mT @ augmented(h[j]).square() / m
            square.append((1-factor)*mean[j].square()+factor*sq)
            if j:
                s = r @ w[j][:,:,:-1]
                if act=="residual" and j<len(w)-1:
                    s = s + r
                r = s*g[j-1]
    return mean,square[::-1]


def update(pair,mem,group):
    f,sq = pair
    if not sq:
        return advance(f,mem,group)
    p,v,k = mem
    a,b = group["betas"]
    p = [a*q+(1-a)*s for q,s in zip(p,f)]
    v = [b*q+(1-b)*s for q,s in zip(v,sq)]
    d = [group["lr"]*u/(1-a**(k+1))/((v0/(1-b**(k+1))).sqrt()+group["eps"])
         for u,v0 in zip(p,v)]
    return d,(p,v,k+1)


def add(w,d):
    return [p+a for p,a in zip(w,d)]


def frozen(w,mem,group,pair,num):
    for _ in range(num):
        d,mem = update(pair,mem,group)
        w = add(w,d)
    return w


@torch.no_grad()
def corrected(w,mem,group,act,train,test,horizons=H):
    start,anchor = observe(w,act,train,test)
    stats = lambda ww:batch_moments(ww,act,train,second=bool(mem[1]))
    measure = lambda ww:observe(ww,act,train,test,anchor)[0]-start
    pair = stats(w)
    pred,ratios = [],[]
    for h in horizons:
        mid = frozen(w,mem,group,pair,h//2)
        ww = frozen(w,mem,group,stats(mid) if h>1 else pair,h)
        # An unguarded macrostep broke the quadratic Gram factorization on
        # digits. Save the raw overshoot and limit the endpoint displacement.
        d = [q-p for p,q in zip(w,ww)]
        ratio = (contraction(d,d)/contraction(w,w)).sqrt()
        ratios.append(ratio)
        pred.append(measure(add(w,[v/ratio.clamp_min(1.)[:,None,None] for v in d])))
    row = dict(start=start,midpoint=torch.stack(pred),ratio=torch.stack(ratios))
    if mem[1]:
        ww = w
        values = []
        for s in range(1,max(horizons)+1):
            d,mem = update(stats(ww),mem,group)
            ww = add(ww,d)
            if s in horizons:
                values.append(measure(ww))
        row["moment"] = torch.stack(values)
    return {k:v.cpu().numpy() for k,v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RAW)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only",nargs="+",choices=SETTINGS,default=SETTINGS)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    configure()
    for task in args.only:
        for name in OPTIMIZERS:
            path = args.out/f"correct_{task}_{name}.npz"
            if args.resume and path.exists():
                continue
            tic = time.perf_counter()
            rows = []
            def visit(w,opt,task,t,train,test):
                p,v,k = moments(w,opt)
                cpu = lambda xs:[x.detach().cpu() for x in xs]
                row = corrected(cpu(w),(cpu(p),cpu(v),k),opt.param_groups[0],
                                task.split("_")[1],cpu(train),cpu(test))
                for key,val in row.items():
                    if not np.isfinite(val).all():
                        raise ArithmeticError((task,t,key))
                rows.append(row)
            replay(task,name,args.device,ORIGINS,visit)
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,**{k:np.stack([row[k] for row in rows]) for k in rows[0]})
            print(task,name,round(time.perf_counter()-tic,1),flush=True)


if __name__ == "__main__":
    main()
