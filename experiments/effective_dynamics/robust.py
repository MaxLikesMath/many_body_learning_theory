"""Change the reader, holding the model, data and training update fixed."""
from pathlib import Path
import argparse
import time
import torch
from study import (RAW, replay, configure, SETTINGS, OPTIMIZERS, save, forward,
                   dot, fit)


def design(a,k):
    # Retain the column means for transfer of the intercept across tables.
    width = a.shape[-1]
    z = a/width**.5
    if k == 2:
        i,j = torch.triu_indices(width,width)
        z = torch.cat([z,z[:,:,i]*z[:,:,j]*(1+(i!=j).to(z.dtype)).sqrt()],-1)
    return z


def variants(a,y):
    n = y.shape[1]//2
    yc = y-y.mean(1,keepdim=True)
    ys = y - y[:,:n].mean(1,keepdim=True)
    base = dot(yc,yc)
    data = {}
    normalized = a/a.square().mean(1,keepdim=True).sqrt().clamp_min(1e-8)
    for k in (1,2):
        for label,value in (("base",a),("double",2*a),("unit_rms",normalized)):
            v = design(value,k)
            z = v-v.mean(1,keepdim=True)
            for ridge in ([1e-4,1e-3,1e-2] if label=="base" else [1e-3]):
                key = label if ridge==1e-3 else f"ridge_{ridge:g}"
                data[key,k] = dot(yc,z@fit(z,yc,ridge))/base
            if label=="base":
                zz = v-v[:,:n].mean(1,keepdim=True)
                c = fit(zz[:,:n],ys[:,:n])
                err = ys[:,n:]-zz[:,n:]@c
                data["transfer",k] = 1-dot(err,err)/dot(ys[:,n:],ys[:,n:])
    return data


@torch.no_grad()
def measure(w,task,test,order,t):
    x,y = (a[:,order] for a in test)
    layers = forward(w,x,task.split("_")[1])[0]
    for i,h in enumerate(layers[1:-1],1):
        for (kind,k),scores in variants(h,y).items():
            for j,v in enumerate(scores.tolist()):
                yield dict(step=t,seed=j,layer=i,degree=k,kind=kind,score=v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=int,default=6)
    parser.add_argument("--out",type=Path,default=RAW)
    args = parser.parse_args()
    configure()
    for task in SETTINGS:
        for name in OPTIMIZERS:
            tic = time.perf_counter()
            rows = []
            def visit(w,opt,task,t,train,test):
                rng = torch.Generator().manual_seed(7991)
                order = torch.randperm(test[0].shape[1],generator=rng)
                rows.extend(measure(w,task,test,order,t))
            replay(task,name,"cpu",[32,64,256,288,512],visit,args.runs,74328)
            save(args.out / f"probe_{task}_{name}.csv",rows)
            print(task,name,round(time.perf_counter()-tic,1),flush=True)


if __name__ == "__main__":
    main()
