"""Standalone CUDA cost study. Run after the training jobs have finished."""
from pathlib import Path
import argparse
import time
import numpy as np
import torch
from study import (RAW, H, SEEDS, OPTIMIZERS, configure, replay, observe, fork,
                   generators, draw, step, sync, save, forward, fields)
from predict import record, moments, force, readout_grad, slope, frozen_mean, advance
from correct import batch_moments, update
from reduction import data, dictionary, fit_affine, apply_affine


def bench(raw,name,out):
    task = "digits_relu"
    fit = dict(np.load(raw/f"fit_{task}_{name}.npz"))
    train = data(fit,True)
    test = data(dict(np.load(raw/f"forecast_{task}_{name}.npz")),False)
    x = dictionary(train,"reduced")
    b = fit_affine(x,train["y"])
    z = dictionary(test,"reduced")[SEEDS:2*SEEDS]
    rows = []
    def visit(w,opt,task,t,train,test):
        device = w[0].device
        rng = generators(device,task,t,13)
        act = "relu"
        group, = opt.param_groups
        start,anchor = observe(w,act,train,test)
        # Peak excludes the resident state, two tables and origin anchor.
        def timed(fn):
            sync(device)
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            value = fn()
            sync(device)
            seconds = time.perf_counter()-ts
            peak = torch.cuda.max_memory_allocated()-initial
            del value
            return seconds,peak
        wb,ob = fork(w,opt,1)
        def steps(n):
            for _ in range(n):
                step(wb,ob,act,draw(train,SEEDS,rng))
        steps(10)
        unit = np.median([timed(lambda:steps(100))[0]/100 for _ in range(3)])
        del wb,ob
        def log(key,h,pair,bytes_cpu=0):
            duration,mem = pair
            rows.append(dict(optimizer=name,H=h,method=key,ms=1e3*duration,
                             step_ms=1e3*unit,step_equivalents=duration/unit,
                             peak_extra_MiB=mem/2**20,cpu_array_bytes=bytes_cpu))
        @torch.no_grad()
        def frozen(h):
            hh,gg = forward(w,test[0],act)
            cotan = readout_grad(hh,test[1])
            ht,gt = forward(w,train[0],act)
            fn = fields(w,ht,gt,anchor[1],act)
            d = frozen_mean(w,opt,act,train,rng,[h],32)[h]
            return slope(w,act,hh,gg,cotan,fn,d)

        @torch.no_grad()
        def deterministic(h,kind):
            ww = w
            mem = moments(w,opt)
            for _ in range(h):
                if kind=="moment" and mem[1]:
                    d,mem = update(batch_moments(ww,act,train),mem,group)
                else:
                    d,mem = advance(force(ww,act,train),mem,group)
                ww = [p+q for p,q in zip(ww,d)]
            return observe(ww,act,train,test,anchor)[0]-start

        def rollout(h,paths):
            wc,oc = fork(w,opt,paths)
            for _ in range(h):
                step(wc,oc,act,draw(train,SEEDS*paths,rng))
            result = observe(wc,act,train,test,anchor)[0]
            return result.reshape(paths,SEEDS,-1).mean(0)-start

        def inputs():
            return record(w,opt,task,t,train,test,())[0]
        frozen(1)
        inputs()
        prep = np.median([timed(inputs) for _ in range(3)],0)
        for j,h in enumerate(H):
            weights = b[:,13*j:13*(j+1)].copy()
            ts = time.perf_counter()
            for _ in range(5000):
                y = apply_affine(z,weights)
            time_model = (time.perf_counter()-ts)/5000
            arrays = int(weights.nbytes+z.nbytes+y.nbytes)
            log("cached",h,(time_model,0),arrays)
            log("reduced",h,(prep[0]+time_model,prep[1]),arrays)
            log("train",h,(h*unit,0))
            log("frozen",h,timed(lambda:frozen(h)))
            log("refresh",h,timed(lambda:deterministic(h,"refresh")))
            if name=="adam":
                log("moment",h,timed(lambda:deterministic(h,"moment")))
            else:
                rows.append({**rows[-1],"method":"moment"})
            for paths in (1,16):
                log(f"rollout{paths}",h,timed(lambda:rollout(h,paths)))
            print(name,h,round(unit*1000,3),flush=True)
    replay(task,name,"cuda",[128],visit)
    save(out/f"cost_{name}.csv",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=RAW)
    args = parser.parse_args()
    configure()
    if not torch.cuda.is_available():
        parser.error("CUDA required for the memory profile")
    for name in OPTIMIZERS:
        bench(args.raw,name,args.raw)
