"""Predictions and independent dictionary fitting data. No reads from branches."""
import argparse
import numpy as np
import torch
import time
from study import (BATCH, SEEDS, RAW, ORIGINS, H, NAMES, OPTIMIZERS, SETTINGS, Path,
                   generators, observe, sync, configure, replay, fields, dot, residual,
                   forward, first_order, features, fit, contraction, adam_mean, momentum_mean)

FIT_ORIGINS = (32, 64, 96, 128, 160, 192, 224, 256)
FIT_SEED = 65740
TRAIN_RUNS = 12


def readout_grad(h, y):
    """Envelope derivative as a table of cotangents. Solve once per cut."""
    yc = y-y.mean(1, keepdim=True)
    coef = []
    for k in (1, 2):
        for a in h[1:-1]:
            with torch.enable_grad():
                u = a.detach().requires_grad_()
                z = features(u, None, k)[0]
            c = fit(z.detach(), yc)
            dz = 2*((yc-z.detach()@c)@c.mT)/(dot(yc,yc)[:,None,None]*y.shape[1])
            coef.append(torch.autograd.grad(z, u, dz)[0])
    return coef


def slope(w, act, h, g, cotan, normal_field, d):
    dh = first_order(w, h, g, d, act)
    values = [(a*dh[1+j%3]).sum((1,2)) for j,a in enumerate(cotan)]
    return torch.stack(values + [contraction(normal_field, d)], 1)


def force(w, act, train):
    h, gates = forward(w, train[0], act)
    return fields(w, h, gates, residual(h[-1],train[1]), act)


def moments(w, opt):
    group, = opt.param_groups
    is_adam = "betas" in group
    key = "exp_avg" if is_adam else "momentum_buffer"
    p = [-opt.state[q].get(key, torch.zeros_like(q)) for q in w]
    v = [opt.state[q]["exp_avg_sq"] for q in w] if is_adam else []
    k = int(opt.state[w[0]]["step"].item()) if is_adam else 0
    return p,v,k


def advance(force, memory, group):
    p,v,k = memory
    lr = group["lr"]
    if v:
        a,b = group["betas"]
        p = [a*pi+(1-a)*fi for pi,fi in zip(p,force)]
        v = [b*vi+(1-b)*fi.square() for vi,fi in zip(v,force)]
        delta = [lr*pi/(1-a**(k+1))/((vi/(1-b**(k+1))).sqrt()+group["eps"])
                 for pi,vi in zip(p,v)]
    else:
        p = [group["momentum"]*pi+fi for pi,fi in zip(p,force)]
        delta = [lr*pi for pi in p]
    return delta,(p,v,k+1)


def frozen_mean(w, opt, act, train, rng, horizons, paths):
    h, g = forward(w, train[0], act)
    r = residual(h[-1], train[1])
    group, = opt.param_groups
    if "betas" in group:
        return adam_mean(w, opt, h, g, r, act, rng, paths, horizons)
    f = fields(w, h, g, r, act)
    p,_,_ = moments(w, opt)
    return {s:momentum_mean(f,p,group["lr"],group["momentum"],s) for s in horizons}


@torch.no_grad()
def transport(w, opt, act, train, test, before, anchor, horizons, method):
    """Two deterministic controls with the same initial optimizer state.

    tangent evolves residuals on the first jet. refresh rebuilds all products.
    Both refit probes on the actual network at the proposed endpoint.
    """
    group, = opt.param_groups
    mem = moments(w, opt)
    ww = w
    x,y = train
    if method == "tangent":
        h, gates = forward(w,x,act)
    changes = []
    for s in range(1, max(horizons)+1):
        if method == "tangent":
            d = [q-p for p,q in zip(w,ww)]
            f = h[-1] + first_order(w,h,gates,d,act)[-1]
            ff = fields(w,h,gates,residual(f,y),act)
        else:
            ff = force(ww,act,train)
        d,mem = advance(ff, mem, group)
        ww = [p+di for p,di in zip(ww,d)]
        if s in horizons:
            changes.append(observe(ww,act,train,test,anchor)[0]-before)
    return torch.stack(changes)


@torch.no_grad()
def record(w,opt,task,t,train,test,horizons):
    act = task.split("_")[1]
    device = w[0].device
    start, anchor = observe(w, act, train, test)
    h,g = forward(w, train[0], act)
    nfields = fields(w,h,g,anchor[1],act)
    ff = force(w, act, train)
    p,v,k = moments(w, opt)
    alignment = contraction(p,ff)/(contraction(p,p)*contraction(ff,ff)).sqrt().clamp_min(1e-30)
    t0, gates = forward(w, test[0], act)
    cotan = readout_grad(t0,test[1])
    response = lambda d: slope(w,act,t0,gates,cotan,nfields,d)
    group, = opt.param_groups
    grad = response([group["lr"]*a for a in ff])
    drift = response(advance(ff,(p,v,k),group)[0])
    aux = torch.cat([drift, alignment[:,None]],1)
    base = dict(start=start.cpu().numpy(),aux=aux.cpu().numpy())
    if not horizons:
        return base,anchor
    pred = {"gradient": torch.stack([s*grad for s in horizons])}
    d = frozen_mean(w,opt,act,train,generators(device,task,t,1),horizons,32)
    pred["frozen"] = torch.stack([response(d[s]) for s in horizons])
    for method in ("refresh","tangent"):
        pred[method] = transport(w,opt,act,train,test,start,anchor,horizons,method)
    return {**base, **{m:v.cpu().numpy() for m,v in pred.items()}},anchor


def collect(task,name,device,training,out):
    times = sorted(set(range(0,513,16)) | {t+s for t in FIT_ORIGINS for s in H})
    origins = FIT_ORIGINS if training else ORIGINS
    if not training:
        times = sorted({t-s for t in origins for s in (0,16,32)})
    records,anchors,progress = {},{},{}
    def visit(w,opt,task,t,train,test):
        if t in origins:
            row,anchor = record(w,opt,task,t,train,test,() if training else H)
            anchors[t] = anchor
        else:
            obs,anchor = observe(w,task.split("_")[1],train,test)
            row = dict(start=obs.cpu().numpy())
        records[t] = row
        if training:
            for a in origins:
                if t-a in H:
                    f0,n0 = anchors[a]
                    progress[a,t-a] = dot(n0,anchor[0]-f0).cpu().numpy()
    replay(task,name,device,times,visit,TRAIN_RUNS if training else SEEDS,
           FIT_SEED if training else 32701)
    data = {key:np.stack([records[t][key] for t in origins]) for key in records[origins[0]]
            if key != "start"}
    if training:
        data["progress"] = np.stack([[progress[t,s] for s in H] for t in origins])
    for key,v in data.items():
        if not np.isfinite(v).all():
            raise ArithmeticError(f"{task} {name} {key}")
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out, times=times, origins=origins, columns=NAMES, horizons=H,
                        series=np.stack([records[t]["start"] for t in times]), **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only", nargs="+", choices=SETTINGS, default=SETTINGS)
    parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
    parser.add_argument("--out", type=Path, default=RAW)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure()
    for task in args.only:
        for name in args.optimizers:
            for training, key in [(False,"forecast"), (True,"fit")]:
                out = args.out / f"{key}_{task}_{name}.npz"
                if args.resume and out.exists():
                    continue
                tic = time.perf_counter()
                collect(task,name,args.device,training,out)
                print(out.name, round(time.perf_counter()-tic,2), "seconds", flush=True)


if __name__ == "__main__":
    main()
