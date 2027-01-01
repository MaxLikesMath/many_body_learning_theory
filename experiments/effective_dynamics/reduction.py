"""Reduced observables fitted only on the independent 'fit' trajectories."""
import numpy as np

H = np.array([1,2,4,8,16,32,64,128,256])
METHODS = ("clock","slow","linear_only","readers","current","reduced","memory",
           "history","history5","no_chi","no_gap","no_labels")
ALPHA = 0.08


def rows(v):
    return v.reshape(-1,v.shape[-1])


def data(record,training):
    slots = {t:i for i,t in enumerate(record["times"])}
    origins = record["origins"]
    series = record["series"]
    idx = lambda shift: [slots[a+shift] for a in origins]
    history = [rows(series[idx(-s),:,:-1]) for s in (0,16,32)]
    t = np.repeat(origins,series.shape[1])
    out = dict(t=t,now=history[0],lag=history[0]-history[1],
               lag2=history[1]-history[2],aux=rows(record["aux"]))
    if training:
        y = np.stack([rows(series[idx(s)]-series[idx(0)]) for s in H],axis=1)
        y[:,:,-1] = record["progress"].transpose(0,2,1).reshape(len(t),len(H))
        out["y"] = y
    return out


def dictionary(a,name):
    t,x,u,d,e = (a[k] for k in ("t","now","aux","lag","lag2"))
    time = [np.log(t)[:,None],(32./t)[:,None]]
    access = x[:,:6]
    # 'no_labels' consumes activations and a clock at inference. Supervised
    # calibration on training runs is still required.
    cols = {
        "clock": [], "slow":[x[:,:3],x[:,10:]], "linear_only":[x[:,:3]],
        "readers":[access], "current":[x], "reduced":[x,u], "memory":[x,u,d],
        "history":[access,d[:,:6],e[:,:6]],
        "history5":[access,d[:,:6],e[:,:6],abs(d[:,:6]),abs(e[:,:6])],
        "no_chi":[np.delete(x,6,axis=1),u], "no_gap":[np.delete(x,[3,4,5],axis=1),u],
        "no_labels":[x[:,11:12],x[:,8:9]],
    }
    return np.column_stack(time+cols[name])


def fit_affine(x,y,alpha=ALPHA):
    """Ridge on standardized features, unpenalized intercept, all outputs."""
    mu = x.mean(0)
    sd = x.std(0)
    sd = np.where(sd < 1e-12,1.,sd)
    u = (x-mu)/sd
    y = y.reshape(len(x),-1)
    a = np.linalg.solve(u.T@u+(alpha*len(x))*np.eye(x.shape[1]),u.T@(y-y.mean(0)))
    a = a/sd[:,None]
    return np.vstack([a,y.mean(0)-mu@a])


def apply_affine(x,beta):
    return x@beta[:-1]+beta[-1]


def direct(train,test,method,mask=None):
    x,y = dictionary(train,method),train["y"]
    if mask is not None:
        x,y = x[mask],y[mask]
    b = fit_affine(x,y)
    return apply_affine(dictionary(test,method),b).reshape(len(test["t"]),len(H),-1)


def local(train,test,variant):
    """Project each reader's drift onto its own field and level at fixed stage.

    Same nuisance means per stage for all variants. The coefficients on
    deviations are shared across stages. Q = L + G is enforced.
    """
    def coords(x):
        z = x.copy()
        z[...,3:6] -= x[...,:3]
        return z
    def features(a,j):
        x,d,e,u = (coords(a[i]) for i in ("now","lag","lag2","aux"))
        if variant=="stage":
            return x[:,0:0]
        if variant=="local_ar":
            return np.column_stack([x[:,j],d[:,j],e[:,j]])
        if variant=="local_field":
            return np.column_stack([x[:,j],d[:,j],u[:,j]])
        if variant=="local_instant":
            return np.column_stack([x[:,j],u[:,j]])
        raise ValueError(variant)
    y = coords(train["y"])
    out = np.full((len(test["t"]),len(H),13),np.nan)
    for j in range(13 if variant=="stage" else 6):
        x,z = features(train,j),features(test,j)
        target = y[:,:,j].copy()
        for t in np.unique(train["t"]):
            a,b = train["t"]==t,test["t"]==t
            z[b] -= x[a].mean(0)
            x[a] -= x[a].mean(0)
            out[b,:,j] = target[a].mean(0)
            target[a] -= target[a].mean(0)
        if variant!="stage":
            out[:,:,j] += apply_affine(z,fit_affine(x,target))
    out[:,:,3:6] += out[:,:,:3]
    return out


def coarse(fit,test):
    """A single fitted 16-step operator, partitioned *after* fitting.

    Row states [R,W] have an intercept in R. W is orthogonalized on R
    over the source snapshots. Regress increments, leaving the identity
    unpenalized. This realizes MZ exactly for the fitted linear model.
    """
    series = fit["series"][fit["times"]%16==0,:,:-1]
    before = rows(series[1:-1])
    after = rows(series[2:])
    m,sd = before.mean(0),np.maximum(before.std(0),1e-12)
    def norm(x):
        return (x-m)/sd
    def resolved(z):
        return np.column_stack([z[:,:6],np.ones(len(z))])
    z = norm(before)
    regression = np.linalg.lstsq(resolved(z),z[:,6:],rcond=None)[0]
    def split(x):
        u = norm(x)
        a = resolved(u)
        return a,u[:,6:]-a@regression
    a,b = split(before)
    c,d = split(after)
    x = np.column_stack([a,b])
    y = np.column_stack([c,d])
    penalty = np.eye(x.shape[1])
    penalty[6,6] = 0
    T = np.eye(x.shape[1])+np.linalg.solve(x.T@x+ALPHA*len(x)*penalty,x.T@(y-x))
    A,B,C,D = T[:7,:7],T[:7,7:],T[7:,:7],T[7:,7:]
    start,unseen = split(test["now"])
    predictions = {}
    moments = []
    for name,keep,initial in [("iterate",0,False),("initial",0,True),("kernel1",1,True),
                              ("kernel4",4,True),("joint",16,True)]:
        hist = [start]
        result = np.full((len(start),len(H),13),np.nan)
        for j in range(16):
            next_r = hist[-1]@A
            if initial:
                next_r += unseen@np.linalg.matrix_power(D,j)@C
            for ell in range(min(keep,j)):
                next_r += hist[-2-ell]@B@np.linalg.matrix_power(D,ell)@C
            hist.append(next_r)
            if name=="joint":
                both = np.column_stack([start,unseen])@np.linalg.matrix_power(T,j+1)
                np.testing.assert_allclose(next_r,both[:,:7],atol=1e-10,rtol=1e-10)
                M = B@np.linalg.matrix_power(D,j)@C
                singular = np.linalg.svd(M,compute_uv=False)
                moments.append(dict(lag=j,frob=np.linalg.norm(M),largest=singular[0],
                                    stable_rank=np.linalg.norm(M)**2/max(1e-32,singular[0]**2),
                                    D_power=np.linalg.norm(np.linalg.matrix_power(D,j),2),
                                    D_radius=max(abs(np.linalg.eigvals(D)))))
            where = np.flatnonzero(H==16*(j+1))
            if len(where):
                result[:,where[0],:6] = (next_r-start)[:,:6]*sd[:6]
        predictions[name] = result
    return predictions,moments


def measured(task,optimizer,raw):
    fit = dict(np.load(raw/f"fit_{task}_{optimizer}.npz"))
    forecast = dict(np.load(raw/f"forecast_{task}_{optimizer}.npz"))
    train,test = data(fit,True),data(forecast,False)
    p = {method:direct(train,test,method) for method in METHODS}
    for method in ("stage","local_ar","local_field","local_instant"):
        p[method] = local(train,test,method)
    # Stress tests. The early fit uses only early origin times. Targets can
    # extend beyond those times. Stage omission hides the test origin exactly.
    p["early"] = direct(train,test,"reduced",train["t"]<=96)
    p["omit_stage"] = np.empty_like(p["reduced"])
    for t in np.unique(test["t"]):
        mask = test["t"]==t
        p["omit_stage"][mask] = direct(train,test,"reduced",train["t"]!=t)[mask]
    for name,other in [("transfer_arch",dict(digits_relu="digits_residual",
              digits_residual="digits_relu",abalone_relu="abalone_tanh",
              abalone_tanh="abalone_relu")[task]),
                       ("transfer_task","abalone_relu" if task.startswith("digits") else "digits_relu")]:
        path = raw/f"fit_{other}_{optimizer}.npz"
        if path.exists():
            p[name] = direct(data(dict(np.load(path)),True),test,"reduced")
    from_coarse,kernels = coarse(fit,test)
    p.update(from_coarse)
    for key in ("refresh","tangent","frozen","gradient"):
        v = forecast[key].transpose(0,2,1,3).reshape(len(test["t"]),len(H),-1)
        if v.shape[-1]==7:
            v = np.concatenate([v[:,:,:6],np.full(v.shape[:2]+(6,),np.nan),v[:,:,6:]],-1)
        p[key] = v
    extra = dict(np.load(raw/f"correct_{task}_{optimizer}.npz"))
    np.testing.assert_allclose(rows(extra["start"])[:,:6],test["now"][:,:6],atol=1e-9)
    for key in ("midpoint","moment"):
        if key in extra:
            p[key] = extra[key].transpose(0,2,1,3).reshape(len(test["t"]),len(H),-1)
        else:
            p[key] = p["refresh"]
    p["zero"] = np.zeros_like(p["reduced"])
    trend = test["lag"][:,None,:]*H[None,:,None]/16
    p["trend"] = np.concatenate([trend,np.full(trend.shape[:2]+(1,),np.nan)],-1)
    truth,params = [],[]
    for t in forecast["origins"]:
        with np.load(raw/f"branch_{task}_{optimizer}_{t}.npz") as b:
            np.testing.assert_allclose(b["start"][:,:-1],test["now"][test["t"]==t],
                                       atol=1e-9,rtol=1e-8)
            assert np.array_equal(b["columns"],forecast["columns"])
            index = list(b["horizons"])
            order = [index.index(s) for s in (*H,3)]
            truth.append((b["future"][order]-b["start"]).transpose(2,0,1,3))
            params.append(b["params"][order[:-1]].transpose(2,0,1,3))
    branches = np.concatenate(truth)
    assert branches.shape[2] == 32
    ref = branches[:,:,:16]
    p["rollout"] = ref[:,:-1].mean(2)
    for count in (1,4):
        p[f"rollout{count}"] = ref[:,:-1,:count].mean(2)
    one,two,three = [ref[:,i].mean(1)[:,None,:] for i in (0,1,-1)]
    n = H[None,:,None]
    p["newton2"] = n*one+n*(n-1)/2*(two-2*one)
    p["newton3"] = p["newton2"]+n*(n-1)*(n-2)/6*(three-3*two+3*one)
    return test,branches[:,:-1],p,kernels,np.concatenate(params)
