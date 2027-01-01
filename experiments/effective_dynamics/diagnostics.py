"""Order, timescale, leakage, transition, lead and probe checks."""
from pathlib import Path
import argparse
import numpy as np
from analyze import HERE, TASKS, OPTS, read, write, measure, corr
from reduction import data,H,fit_affine,apply_affine


def order_study(raw,out):
    summary,scaling,traces = [],[],[]
    for path in sorted(raw.glob("blocks_*.csv")):
        a = read(path)
        label = a["design"][0]
        for direction,block in [("trained","layer"),("trained","rows"),("random_sign","layer")]:
            for h in (1,8,32,128,256):
                m = a[(a["H"]==h)&(a["direction"]==direction)&(a["blocks"]==block)]
                z = m[m["scale"]==1]
                for t in ("all",0,32,256):
                    b = z if t=="all" else z[z["t"]==t]
                    row = dict(design=label,direction=direction,blocks=block,H=h,stage=t,n=len(b),
                               helps=(b["error2"]<b["error1"]).mean(),
                               movement=np.median(b["step_norm"]),
                               exact_max=max(b[f"error{b['count'][0]}"]))
                    for k in range(1,7):
                        for key in ("order","error"):
                            row[f"{key}{k}"] = (np.median(b[f"{key}{k}"]/b["output"])
                                                 if k<=b["count"][0] else "")
                    summary.append(row)
                if len(m)==4*len(z):
                    for k in range(1,z["count"][0]+1):
                        key = f"order{k}"
                        vals = np.stack([m[m["scale"]==s][key] for s in (1,.5,.25,.125)])
                        mask = vals.min(0)>1e-12
                        slopes = np.polyfit(np.log([1,.5,.25,.125]),np.log(vals[:,mask]),1)[0] if mask.any() else []
                        scaling.append(dict(design=label,direction=direction,H=h,order=k,
                               n=mask.sum(),slope=np.median(slopes) if len(slopes) else "",
                               scaled_strength=np.median(z[key]/z["step_norm"]**k),
                               raw=np.median(z[key])))
        tr = read(raw/f"trace_{label}.csv")
        for key in ("linear","rank","loss"):
            x = tr[key].reshape(-1,len(set(tr["seed"])))
            for stage,arr in (("all",x),("early",x[:33]),("late",x[32:])):
                for row in relaxation(arr,8):
                    traces.append(dict(design=label,measure=key,stage=stage,**row))
    write(out/"orders.csv",summary)
    write(out/"scaling.csv",scaling)
    write(out/"width_times.csv",traces)


def relaxation(series,stride):
    # A time-specific ensemble mean removes common learning curves. The
    # correlations are pooled lagged persistence, not equilibrium estimates.
    x = series-series.mean(1,keepdims=True)
    for name,v in (("level",x),("increment",np.diff(x,axis=0))):
        values = [corr(v[:-j],v[j:]) for j in range(1,min(len(v)-1,17))]
        crossing = next((i*stride for i,r in enumerate(values,1) if r<np.exp(-1)),None)
        for j,val in enumerate(values,1):
            yield dict(kind=name,lag=j*stride,acf=val,first_below=crossing or "",
                       max_lag=stride*len(values))


def slow_transfer(raw,out):
    """Same three slow variables for every extension, leaving one seed out."""
    records = []
    for path in sorted(raw.glob("trace_*.csv")):
        a = read(path)
        label = a["design"][0]
        runs = len(set(a["seed"]))
        z = np.stack([a[k].reshape(-1,runs) for k in ("linear","loss","rank")],-1)
        for h in (8,16,32,64,128,256):
            steps = np.arange(4,33,4)
            target = z[steps+h//8,:,0]-z[steps,:,0]
            for j in range(runs):
                idx = np.arange(runs)!=j
                base = target[:,idx].mean(1)
                methods = {"stage":base}
                for method,x in [("now",z[steps]),("lag",np.concatenate(
                        [z[steps],z[steps]-z[steps-1]],-1))]:
                    centered = x-x[:,idx].mean(1,keepdims=True)
                    coef = fit_affine(centered[:,idx].reshape(-1,x.shape[-1]),
                                      (target[:,idx]-base[:,None]).reshape(-1,1))
                    methods[method] = base+apply_affine(centered[:,j],coef)[:,0]
                for name,pred in methods.items():
                    for t in (32,128,256):
                        k = np.flatnonzero(steps==t//8)[0]
                        records.append(dict(design=label,H=h,seed=j,step=t,method=name,
                                            predicted=pred[k],actual=target[k,j]))
    write(out/"slow_transfer.csv",records)


def probe_study(raw,out):
    stats = []
    for task in TASKS:
        for opt in OPTS:
            a = read(raw/f"probe_{task}_{opt}.csv")
            for t,h in [(32,32),(32,256),(256,32),(256,256)]:
                def scores(kind,s):
                    vals = a[(a["step"]==s)&(a["kind"]==kind)]
                    arr = vals[np.lexsort((vals["layer"],vals["seed"],vals["degree"]))]["score"]
                    return arr.reshape(2,-1,3)
                base = scores("base",t+h)-scores("base",t)
                bg = base[1]-base[0]
                for kind in np.unique(a["kind"]):
                    v = scores(kind,t+h)-scores(kind,t)
                    g = v[1]-v[0]
                    stats.append(dict(task=task,optimizer=opt,step=t,H=h,reader=kind,
                                      sign_match=(np.sign(bg)==np.sign(g)).mean(),
                                      layer_match=(bg.argmax(1)==g.argmax(1)).mean(),
                                      corr=corr(bg,g),change=np.mean(abs(g)),
                                      gain=np.mean(g),linear=np.mean(v[0])))
    write(out/"robustness.csv",stats)


def gate_study(raw,out):
    records = []
    for path in sorted(raw.glob("gates_*.csv")):
        a = read(path)
        for h in (1,32,256):
            for k in (1,2,3,4):
                s = a[(a["H"]==h)&(a["order"]==k)]
                b = s[s["scale"]==1]
                fit = {}
                for key in ("real","fixed","switched"):
                    v = np.stack([s[s["scale"]==f][key] for f in (1,.5,.25,.125)])
                    mask = v.min(0)>1e-12
                    fit[key+"_slope"] = (np.median(np.polyfit(np.log([1,.5,.25,.125]),
                        np.log(v[:,mask]),1)[0]) if mask.any() else "")
                    fit[key+"_n"] = mask.sum()
                records.append(dict(design=b["design"][0],H=h,order=k,
                    **{key:np.median(b[key]) for key in ("real","fixed","switched","share","gap")},
                    **fit))
    write(out/"gates.csv",records)


def acquisition(raw,out):
    """First sampled crossing by a previously subthreshold linear reader."""
    p = dict(np.load(out/"predictions.npz"))
    records = []
    for task in TASKS:
        for opt in OPTS:
            for t in (32,128,256):
                b = np.load(raw/f"branch_{task}_{opt}_{t}.npz")
                future = b["future"][b["horizons"]!=3,16:,:,:3].transpose(2,1,3,0)
                idx = (p["task"]==task)&(p["optimizer"]==opt)&(p["step"]==t)
                start = b["start"][:,:3]
                for cut in (.6,.7,.8):
                    mask = start<cut
                    def crossing(arr):
                        hit = arr>=cut
                        return np.where(hit.any(-1),hit.argmax(-1),len(H))
                    truth = crossing(future.transpose(0,2,1,3)[mask])
                    for key in ("stage","frozen","reduced","local_field","moment","rollout"):
                        fc = start[:,:,None]+p[key][idx,:,:3].transpose(0,2,1)
                        pred = crossing(fc[mask])[:,None]
                        pos = truth<len(H)
                        guess = pred<len(H)
                        records.append(dict(task=task,optimizer=opt,step=t,threshold=cut,
                            method=key,n=truth.size,positive=pos.sum(),tp=(guess&pos).sum(),
                            tn=(~guess&~pos).sum(),same=((pred==truth)&pos).sum(),
                            near=((abs(pred-truth)<=1)&pos&guess).sum()))
    write(out/"acquisition.csv",records)


def empirical(raw,out):
    with np.load(out/"predictions.npz") as npz:
        p = dict(npz)
    acfs,leaks,leads,transitions,caps = [],[],[],[],[]
    for task in TASKS:
        for opt in OPTS:
            info = dict(task=task,optimizer=opt)
            fit = dict(np.load(raw/f"fit_{task}_{opt}.npz"))
            tr = data(fit,True)
            src = dict(np.load(raw/f"forecast_{task}_{opt}.npz"))
            z = data(src,False)
            ratio = np.load(raw/f"correct_{task}_{opt}.npz")["ratio"]
            for j,h in enumerate(H):
                caps.append(dict(**info,H=h,capped=np.mean(ratio[:,j]>1),
                                 max_ratio=ratio[:,j].max()))
            grid = fit["series"][fit["times"]%16==0]
            for key in ("gap","linear","quadratic","chi","competition","pair","loss","rank","missing"):
                v = measure(grid,key)
                for stage,arr in (("all",v),("early",v[:17]),("late",v[16:])):
                    for row in relaxation(arr,16):
                        acfs.append(dict(**info,measure=key,stage=stage,**row))
            b = []
            for t in src["origins"]:
                a = np.load(raw/f"branch_{task}_{opt}_{t}.npz")
                b.append((a["future"][a["horizons"]!=3]-a["start"]).transpose(2,0,1,3))
            b = np.concatenate(b)
            # A separate finite origin law for each setting. Q is fixed before
            # the branches are observed. Use independent halves to estimate
            # the squared norm of Q K^h g, since Q g vanishes.
            times,now,aux = z["t"],z["now"],z["aux"]
            clock = np.column_stack([times==t for t in src["origins"]]).astype(float)
            rg = measure(now,"gap")
            features = dict(gap=rg,readers=now[:,:6],
                            fields=np.column_stack([now[:,:6],measure(aux,"gap")]),
                            extra=now,history=np.column_stack([now[:,:6],measure(z["lag"],"gap")]))
            for j,h in enumerate(H):
                y = measure(b[:,j],"gap")
                first,last = y[:,:16].mean(1),y[:,16:].mean(1)
                for name,f in features.items():
                    x = np.column_stack([clock,f])
                    proj = x @ np.linalg.pinv(x)
                    q = np.eye(len(x))-proj
                    leaks.append(dict(**info,H=h,space=name,rank=np.linalg.matrix_rank(x),
                                      square=((q@first)*(q@last)).mean(),
                                      signal=(first*last).mean(),cases=len(x)))
                idx = (p["task"]==task)&(p["optimizer"]==opt)
                past = abs(measure(z["lag"],"linear")).max(1)
                cutoff = np.quantile(abs(measure(tr["lag"],"linear")).max(1),.75)
                for high in (0,1):
                    mask = (past>cutoff)==high
                    for method in ("local_field","frozen","reduced","moment"):
                        pred = measure(p[method][idx,j],"gap")
                        transitions.append(dict(**info,H=h,large_before=high,method=method,
                            n=mask.sum(),error=np.sum(abs(pred[mask,None]-y[mask,16:])),
                            base=np.sum(abs(y[mask,16:])),
                            hits=np.sum(pred[mask,None].argmax(-1)==y[mask,16:].argmax(-1))))
                future = b[:,j,16:].mean(1)
                # Center each measurement within task, optimizer and stage.
                residualize = lambda v:v-clock@np.linalg.lstsq(clock,v,rcond=None)[0]
                variables = {"chi":now[:,6],"dchi":z["lag"][:,6],
                    "pressure":now[:,6]+now[:,7],"missing":now[:,9],
                    "gap2":rg[:,1],"dgap2":measure(z["lag"],"gap")[:,1],
                    "gap3":rg[:,2],"dgap3":measure(z["lag"],"gap")[:,2]}
                for source,v in variables.items():
                    for target,k in [("linear3",2),("progress",12),("missing",9)]:
                        leads.append(dict(**info,H=h,source=source,target=target,
                             corr=corr(residualize(v),residualize(future[:,k]))))
    for name,records in (("times",acfs),("leakage",leaks),("leads",leads),
                         ("transitions",transitions),("caps",caps)):
        write(out/f"{name}.csv",records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=HERE/"raw")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    order_study(args.raw,args.out)
    probe_study(args.raw,args.out)
    empirical(args.raw,args.out)
    gate_study(args.raw,args.out)
    acquisition(args.raw,args.out)
    slow_transfer(args.raw,args.out)
