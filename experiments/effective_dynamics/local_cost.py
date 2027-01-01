"""Price the three-input reader regression with a single set of reader solves."""
from pathlib import Path
import time
import argparse
import numpy as np
import torch
from study import (RAW, OPTIMIZERS, H, configure, replay, save, sync, forward, dot,
                   first_order, features, fit)
from predict import advance, moments, force
from reduction import data, fit_affine, local
from analyze import read


def coordinates(x):
    y = x[...,:6].copy()
    y[...,3:] -= y[...,:3]
    return y


def coefficients(train,t):
    """Convert the stage-centered regressions to an ordinary affine form."""
    x = np.stack([coordinates(train[k]) for k in ("now","lag","aux")],-1)
    y = coordinates(train["y"])
    mask = train["t"]==t
    mx,my = x[mask].mean(0),y[mask].mean(0)
    for s in np.unique(train["t"]):
        u = train["t"]==s
        x[u] -= x[u].mean(0)
        y[u] -= y[u].mean(0)
    b = np.stack([fit_affine(x[:,i],y[:,:,i]) for i in range(6)])
    b[:,-1] += my.T-(mx[:,:,None]*b[:,:-1]).sum(1)
    return b


@torch.no_grad()
def extract(w,opt,train,test):
    act = "relu"
    d = advance(force(w,act,train),moments(w,opt),opt.param_groups[0])[0]
    h,g = forward(w,test[0],act)
    dh = first_order(w,h,g,d,act)
    yc = test[1]-test[1].mean(1,keepdim=True)
    base = dot(yc,yc)
    scores,drift = [],[]
    for k in (1,2):
        for i in (1,2,3):
            z,dz = features(h[i],dh[i],k)
            c = fit(z,yc)
            pred = z@c
            scores.append(dot(yc,pred)/base)
            drift.append(2*dot(yc-pred,dz@c)/base)
    return tuple(coordinates(torch.stack(v,1).cpu().numpy()) for v in (scores,drift))


def predict(z,beta):
    out = np.einsum("rij,ijh->rhi",z,beta[:,:-1])+beta[:,-1].T
    out[:,:,3:] += out[:,:,:3]
    return out


def bench(raw,name):
    path = lambda key:raw/f"{key}_digits_relu_{name}.npz"
    fit = data(dict(np.load(path("fit"))),True)
    test = data(dict(np.load(path("forecast"))),False)
    t = 128
    mask = test["t"]==t
    expected = local(fit,test,"local_field")[mask,:,:6]
    beta = coefficients(fit,t)
    old = coordinates(test["now"][mask]-test["lag"][mask])
    rows = []
    def visit(w,opt,task,t,train,test):
        unit = read(raw/f"cost_{name}.csv")["step_ms"][0]
        def evaluate():
            level,drift = extract(w,opt,train,test)
            return np.stack([level,level-old,drift],2)
        z = evaluate()
        np.testing.assert_allclose(predict(z,beta),expected,atol=1e-11)
        measures = []
        for _ in range(5):
            sync("cuda")
            mem = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            z = evaluate()
            sync("cuda")
            measures.append(((time.perf_counter()-begin)*1000,
                              (torch.cuda.max_memory_allocated()-mem)/2**20))
        prep,peak = np.median(measures,0)
        for i,h in enumerate(H):
            v = beta[:,:,i:i+1].copy()
            begin = time.perf_counter()
            for _ in range(2000):
                y = predict(z,v)
            cached = (time.perf_counter()-begin)*1000/2000
            for method,ms in (("local_field",cached+prep),("local_cached",cached)):
                rows.append(dict(optimizer=name,H=h,method=method,ms=ms,step_ms=unit,
                    step_equivalents=ms/unit,peak_extra_MiB=peak if method=="local_field" else 0,
                    cpu_array_bytes=v.nbytes+z.nbytes+y.nbytes+old.nbytes))
    replay("digits_relu",name,"cuda",[t],visit)
    save(raw/f"local_{name}.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=RAW)
    args = p.parse_args()
    configure()
    for name in OPTIMIZERS:
        bench(args.raw,name)
