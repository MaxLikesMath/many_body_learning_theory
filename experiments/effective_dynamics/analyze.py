"""Summaries from raw NPZ files. No network, fitting run or GPU needed."""
import argparse
import csv
from pathlib import Path
import numpy as np
from reduction import measured,H

HERE = Path(__file__).resolve().parent
TASKS = ("digits_relu","abalone_relu","abalone_tanh","digits_residual")
OPTS = ("sgd","momentum","adam")
MEASURES = ("linear","quadratic","gap","chi","competition","pair","missing","loss","rank","progress")


def write(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf8",newline="") as f:
        out = csv.DictWriter(f,list(records[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def read(path):
    return np.genfromtxt(path,delimiter=",",names=True,dtype=None,encoding="utf8")


def measure(x,kind):
    if kind=="linear":
        return x[...,:3]
    if kind=="quadratic":
        return x[...,3:6]
    if kind=="gap":
        return x[...,3:6]-x[...,:3]
    return x[...,[MEASURES.index(kind)+3]]


def ratio(a,b):
    return a/b if b!=0 else np.nan


def corr(x,y):
    a,b = x-x.mean(),y-y.mean()
    return ratio((a*b).mean(),np.sqrt(np.mean(a*a)*np.mean(b*b)))


def intrinsic(a,b,k):
    """a and b are independent sets of categorical draws. Last axis = draws."""
    fa = np.stack([(a==j).mean(-1) for j in range(k)],-1)
    fb = np.stack([(b==j).mean(-1) for j in range(k)],-1)
    lo = np.take_along_axis(fb,fa.argmax(-1)[...,None],-1).mean()
    collision = (fa*fb).sum(-1).mean()
    upper = 1/k+np.sqrt(max(0.,(k-1)/k*(collision-1/k)))
    return lo,upper,collision


def risk(y):
    # shape [origins, scoring branches, channels]. Center over all origin-channel
    # cases BEFORE computing sample variance to allow shared optimizer streams.
    mean = y.mean(1,keepdims=True)
    noise = y.var(1,ddof=1).mean()
    yc = y-y.mean((0,2),keepdims=True)
    variance = yc.mean(1).var()-yc.var(1,ddof=1).mean()/y.shape[1]
    signal = np.mean(mean**2)-noise/y.shape[1]
    return mean,noise,variance,signal


def uncertainty(ref,y):
    mean,noise,var,signal = risk(y)
    slo,shi,sc = intrinsic((ref>0).transpose(0,2,1),(y>0).transpose(0,2,1),2)
    wlo,whi,wc = (intrinsic(ref.argmax(-1),y.argmax(-1),y.shape[-1])
                  if y.shape[-1]>1 else (np.nan,)*3)
    inside = (y>=ref.min(1,keepdims=True)) & (y<=ref.max(1,keepdims=True))
    return dict(noise_mse=noise,mean_square_signal=signal,predictable_var=var,
                noise_share=ratio(noise,noise+signal),sign_vote=slo,sign_upper=shi,
                winner_vote=wlo,winner_upper=whi,sign_collision=sc,winner_collision=wc,
                coverage=inside.mean(),interval_width=np.ptp(ref,axis=1).mean(),
                abs_change=abs(y).mean(),positive=(y>0).mean())


def score(p,y,base,r):
    m,noise,var,signal = r
    forecast = p[:,None,:]
    err = forecast-y
    mse = np.mean(err**2)
    bias = np.mean((forecast-m)**2)-noise/y.shape[1]
    sign = ((np.sign(forecast)==np.sign(y)).mean() if np.any(p!=0) else np.nan)
    winner = ((forecast.argmax(-1)==y.argmax(-1)).mean()
              if p.shape[1]>1 and np.any(p!=0) else np.nan)
    return dict(sign=sign,winner=winner,mae=abs(err).mean(),rel_l1=abs(err).mean()/base,
                corr=corr(forecast,y),mse=mse,mean_error_sq=bias,
                skill=1-ratio(bias,signal),explained=1-ratio(bias,var))


def bootstrap(task,seed,mask,y,preds,slice_name,reps=2000):
    """Resample whole replicas within each task, preserving matched optimizers."""
    rng = np.random.default_rng(71301)
    ids = np.unique(task[mask])
    n = len(np.unique(seed))
    cluster = np.searchsorted(ids,task[mask])*n + seed[mask]
    counts = np.hstack([rng.multinomial(n,np.ones(n)/n,size=reps) for _ in ids])
    weights = counts[:,cluster]/len(cluster)
    outcomes = y[mask]
    truth = outcomes.argmax(-1)
    denom = np.mean(abs(outcomes),axis=(2,3))
    draws = {}
    for key in ("frozen","gradient","refresh","moment","tangent","rollout","reduced","memory","history",
                "clock","stage","local_ar","local_field","local_instant","iterate","kernel1","joint",
                "initial","readers","linear_only","no_chi","current"):
        x = preds[key][mask,:,None,:]
        win = (x.argmax(-1)==truth).mean(-1)
        win[~np.isfinite(x).all((2,3))] = np.nan
        error = np.mean(abs(x-outcomes),axis=(2,3))
        draws[key] = (weights@win,(weights@error)/(weights@denom))
    intervals = []
    pairs = [("local_field","frozen"),("local_field","local_ar"),("local_field","stage"),
             ("reduced","history"),("memory","reduced"),("joint","iterate"),
             ("joint","initial"),("kernel1","initial"),("refresh","frozen"),
             ("readers","linear_only"),("reduced","no_chi"),("reduced","current"),
             ("moment","refresh"),("moment","frozen")]
    for first,second in list((k,None) for k in draws)+pairs:
        for i,stat in enumerate(("winner","rel_l1")):
            x = draws[first][i]-(draws[second][i] if second else 0)
            for j,h in enumerate(H):
                if np.isfinite(x[:,j]).all():
                    l,u = np.quantile(x[:,j],[.025,.975])
                    intervals.append(dict(group=slice_name,method=first,minus=second or "",
                                          stat=stat,H=h,low=l,high=u))
    return intervals


def verify_legacy(raw,task,opt,test,pred):
    path = HERE.parent/"optimizer_dynamics"/"windows"/f"{task}_{opt}.csv"
    old = read(path)
    v = old[np.isin(old["step"],test["t"]) & (old["horizon"]==1)]
    cols = [f"{i}_{j}" for j in (1,2) for i in (1,2,3)]
    assert np.array_equal(v["step"],test["t"])
    err = lambda prefix,x: abs(np.column_stack([v[prefix+c] for c in cols])-x).max()
    return dict(task=task,optimizer=opt,start=err("old",test["now"][:,:6]),
                grad=err("gradient",pred["gradient"][:,0,:6]),
                frozen=err("pred",pred["frozen"][:,0,:6]) if opt!="adam" else "")


def collect(raw,out,cases):
    meta,results,models,kernels,gaps,controls = [],[],[],[],[],[]
    for task,opt in cases:
        test,b,p,k,params = measured(task,opt,raw)
        controls.append(verify_legacy(raw,task,opt,test,p))
        kernels.extend(dict(task=task,optimizer=opt,**row) for row in k)
        for j,t in enumerate(test["t"]):
            meta.append((task,opt,t,j%8))
        results.append(b)
        models.append(p)
        gaps.append(params)
    write(out/"kernels.csv",kernels)
    write(out/"continuity.csv",controls)
    task,opt,t,seed = map(np.array,zip(*meta))
    b,dist = np.concatenate(results),np.concatenate(gaps)
    names = sorted(set.intersection(*(set(p) for p in models)))
    p = {name:np.concatenate([x[name] for x in models]) for name in names}
    np.savez_compressed(out/"predictions.npz",task=task,optimizer=opt,step=t,seed=seed,H=H,**p)
    return task,opt,t,seed,b,p,dist


def summarize(raw,out,cases):
    task,opt,t,seed,b,p,dist = collect(raw,out,cases)
    # Single-factor slices and optimizer by stage. Full grid in predictions.npz.
    groups = {"all":t>0,**{key:task==key for key in np.unique(task)},
              **{key:opt==key for key in np.unique(opt)},**{str(j):t==j for j in np.unique(t)}}
    for key in np.unique(opt):
        for j in np.unique(t):
            groups[f"{key}_{j}"] = (opt==key)&(t==j)
    metrics,noise,intervals,divergence = [],[],[],[]
    for group,mask in groups.items():
        for j,h in enumerate(H):
            params = dist[mask,j]
            divergence.append(dict(group=group,H=h,mean_move=params[...,0].mean(),
                mean_separation=params[...,1].mean(),ratio=params[...,1].mean()/params[...,0].mean()))
            for kind in MEASURES:
                if "_" in group and group.split("_")[-1].isdigit() and kind not in ("gap","linear","chi"):
                    continue
                z = measure(b[mask,j],kind)
                ref,y = z[:,:16],z[:,16:]
                meta = dict(group=group,measure=kind,H=h,checkpoints=len(y))
                noise.append(dict(**meta,**uncertainty(ref,y)))
                info = risk(y)
                base = np.mean(abs(y))
                for name,v in p.items():
                    x = measure(v[mask,j],kind)
                    if np.isnan(x).all():
                        continue
                    if not np.isfinite(x).all():
                        raise ArithmeticError((name,kind,h))
                    metrics.append(dict(**meta,method=name,**score(x,y,base,info)))
        if group in ("all","sgd","adam","momentum"):
            intervals.extend(bootstrap(task,seed,mask,measure(b[:,:,16:],"gap"),
                              {key:measure(v,"gap") for key,v in p.items()},group))
    for key,rows in [("metrics",metrics),("uncertainty",noise),("intervals",intervals),
                     ("divergence",divergence)]:
        write(out/f"{key}.csv",rows)
    for row in metrics:
        if (row["group"]=="all" and row["measure"]=="gap" and row["H"] in (1,32,256)
            and row["method"] in ("frozen","local_field","local_ar","reduced","stage","rollout")):
            print(row["H"],row["method"],*(round(row[k],4) for k in ("winner","rel_l1","skill")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=HERE/"raw")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--only",choices=TASKS,nargs="+",default=TASKS)
    args = parser.parse_args()
    if len(args.only)<len(TASKS) and args.out==HERE/"results":
        parser.error("use a separate --out for subsets")
    summarize(args.raw,args.out,[(a,b) for a in args.only for b in OPTS])
