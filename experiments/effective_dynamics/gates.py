"""Locate the contribution of activation crossings to finite block tails."""
import time
import argparse
from pathlib import Path
import torch
from blocks import DESIGNS, init, TIMES
from study import configure, tables, forward, step, draw, RAW, save
from algebra import augmented


def orders(values):
    values = list(values)
    for i in range(4):
        for mask in range(16):
            if mask & (1<<i):
                values[mask] = values[mask] - values[mask^(1<<i)]
    return [sum(values[m] for m in range(16) if m.bit_count()==k) for k in range(1,5)]


def fixed(w,x,act,gates):
    for i,p in enumerate(w[:-1]):
        z = augmented(x)@p.mT
        if act=="residual" and i:
            z = z+x
        x = z*gates[i]
    return augmented(x)@w[-1].mT


@torch.no_grad()
def compare(w,new,x,act):
    h,g = forward(w,x,act)
    real,poly = [h[-1]],[h[-1]]
    changed = torch.zeros(x.shape[:2],dtype=torch.bool)
    for mask in range(1,16):
        moved = [q if mask & (1<<i) else p for i,(p,q) in enumerate(zip(w,new))]
        y,after = forward(moved,x,act)
        real.append(y[-1])
        poly.append(fixed(moved,x,act,g))
        for a,b in zip(g,after):
            changed |= (a!=b).any(-1)
    values,control = orders(real),orders(poly)
    for k,(v,c) in enumerate(zip(values,control),1):
        torch.testing.assert_close(v[~changed],c[~changed],rtol=1e-10,atol=1e-11)
        mass = v.square().sum(-1)
        yield k,torch.stack([changed.double().mean(1),
            mass.mean(1).sqrt(),c.square().sum(-1).mean(1).sqrt(),
            (mass*changed).sum(1)/mass.sum(1).clamp_min(1e-30),
            (v-c).square().sum(-1).mean(1).sqrt()],1)


def study(label):
    spec = DESIGNS[label]
    torch.manual_seed(38611)
    rng = torch.Generator().manual_seed(13429)
    (train,test),_ = tables(spec.task,6,"cpu")
    w = init(spec,6,64,10)
    act = spec.task.split("_")[1]
    opt = torch.optim.SGD(w,lr=spec.lr)
    old = {}
    for t in range(513):
        if t in TIMES:
            old[t] = [p.detach().clone() for p in w]
        for a,base in old.items():
            if t-a not in (1,32,256):
                continue
            for s in (1.,.5,.25,.125):
                new = [p+s*(q.detach()-p) for p,q in zip(base,w)]
                for k,arr in compare(base,new,test[0][:,:256],act):
                    for j,(rate,value,polynomial,share,error) in enumerate(arr.tolist()):
                        yield dict(design=label,t=a,H=t-a,seed=j,scale=s,order=k,
                                   switched=rate,real=value,fixed=polynomial,share=share,gap=error)
        if t<512:
            step(w,opt,act,draw(train,6,rng,spec.batch))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RAW)
    args = parser.parse_args()
    configure()
    for label in ("base","skip","large_step","wide"):
        tic = time.perf_counter()
        save(args.out/f"gates_{label}.csv",list(study(label)))
        print(label,round(time.perf_counter()-tic,1),flush=True)
