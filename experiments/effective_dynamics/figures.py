"""Render figures from the numerical summaries using only Matplotlib and NumPy."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from analyze import HERE,OPTS,H,read,write

INK = "#172d40"
GRAY = "#526475"
TEAL = "#007a72"
RED = "#c14d29"
BLUE = "#275db6"
GOLD = "#a26a0b"
PURPLE = "#75589b"
STYLES = {
    "frozen":("Frozen fields",RED,"s"),
    "moment":("Refreshed fields¹",TEAL,"o"),
    "local_field":("Three inputs per reader",BLUE,"D"),
    "rollout1":("One rollout",GOLD,"^"),
    "rollout":("Mean of 16 rollouts",PURPLE,"v")
}
mpl.rcParams.update({"font.size":10,"axes.edgecolor":"#b9c7ce","text.color":INK,
    "axes.labelcolor":GRAY,"axes.titlecolor":INK,"axes.titleweight":"bold",
    "xtick.color":GRAY,"ytick.color":GRAY,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.axisbelow":True})


def panel(ax,title,unit,horizons=True):
    ax.set_title(title,loc="left",pad=12,fontsize=13)
    ax.set_ylabel(unit,labelpad=6)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="y",lw=.65,color="#dae4ea")
    if horizons:
        ax.set_xscale("log",base=2)
        ax.set_xticks(H,labels=H)
        ax.set_xlabel("Updates ahead",labelpad=6)
        ax.minorticks_off()


def framed(title,sub):
    fig,axes = plt.subplots(2,2,figsize=(13.3,9.6))
    fig.subplots_adjust(left=.075,right=.975,bottom=.12,top=.80,hspace=.52,wspace=.22)
    fig.text(.048,.95,title,fontsize=21,fontweight="bold")
    fig.text(.05,.914,sub,fontsize=11,color=GRAY)
    return fig,axes.ravel()


def overview(out,raw):
    metrics = read(out/"metrics.csv")
    m = metrics[(metrics["group"]=="all")&(metrics["measure"]=="gap")]
    u = read(out/"uncertainty.csv")
    u = u[(u["group"]=="all")&(u["measure"]=="gap")]
    ci = read(out/"intervals.csv")
    cost = np.concatenate([read(raw/f"{key}_{name}.csv") for name in OPTS for key in ("cost","local")])
    write(out/"cost.csv",[dict(zip(cost.dtype.names,r)) for r in cost])
    fig,(a,b,c,d) = framed("Where will products of neurons become more useful?",
        "Signed change in quadratic advantage  ·  288 checkpoints  ·  16 scoring futures at each checkpoint")
    panel(a,"A    Which layer gains most?","Correct layer")
    panel(b,"B    How large is the error?","Absolute error / absolute change")
    panel(c,"C    How much of the squared change is noise?","Noise / mean squared change")
    panel(d,"D    What does a forecast cost?","Training-step equivalents")
    a.set_ylim(.30,.95)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.fill_between(H,u["winner_vote"],u["winner_upper"],color="#dce5eb",label="Bayes estimates")
    a.axhline(1/3,lw=1,ls="--",color=GRAY)
    b.set_yscale("log")
    b.axhline(1,lw=1,ls="--",color=GRAY)
    b.set_yticks([.15,.25,.5,1,2,5,10,20],labels=["0.15","0.25","0.5","1","2","5","10","20"])
    b.minorticks_off()
    d.set_yscale("log")
    d.set_yticks([1,10,100,1000],labels=["1","10","100","1,000"])
    d.minorticks_off()
    d.plot(H,H,ls="--",color=GRAY,lw=1.4)
    d.text(1.45,1.45,"Train only",rotation=24,ha="left",va="bottom",fontsize=9,color=GRAY)
    handles = []
    for method,(label,color,marker) in STYLES.items():
        z = m[m["method"]==method]
        kw = dict(color=color,lw=2,marker=marker,ms=5,mec="white",mew=.55)
        handles.append(a.plot(H,z["winner"],label=label,**kw)[0])
        b.plot(H,z["rel_l1"],**kw)
        if method in ("moment","frozen","local_field"):
            v = ci[(ci["group"]=="all")&(ci["stat"]=="winner")&
                   (ci["method"]==method)&(ci["minus"]=="")]
            a.vlines(H,v["low"],v["high"],color=color,alpha=.5,lw=1)
        key = "rollout16" if method=="rollout" else method
        s = cost[cost["method"]==key]
        d.plot(H,[np.median(s[s["H"]==j]["step_equivalents"]) for j in H],**kw)
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.04,.895),ncol=5,
               frameon=False,fontsize=10.5,handlelength=2.6,columnspacing=2.05)
    z = read(out/"uncertainty.csv")
    for key,col in [("32",TEAL),("128",PURPLE),("256",RED),("all",INK)]:
        v = z[(z["measure"]=="gap")&(z["group"]==key)]
        c.plot(H,v["noise_share"],lw=2,color=col,marker="o",ms=3.5,
               label=f"Step {key}" if key!="all" else "Pooled")
    c.set_ylim(0,.53)
    c.legend(frameon=False,fontsize=9,ncol=2,loc="upper left")
    c.yaxis.set_major_formatter(PercentFormatter(1))
    fig.text(.048,.047,"¹ Full-data updates with the minibatch second moment for Adam. Grey shading in A spans the vote and collision estimates of predictability.",fontsize=9.5,color=GRAY)
    fig.text(.048,.026,"Vertical lines show 95% paired seed bootstrap intervals. Cost includes endpoint probes or input extraction on digits, median over optimizers.",fontsize=9.5,color=GRAY)
    fig.savefig(out/"forecast.png",dpi=165,facecolor="white")
    plt.close(fig)


def structure(out,raw):
    fig,(a,b,c,d) = framed("Which interactions can we leave out?",
        "A and B use training observables. C and D reconstruct known parameter changes in independent SGD runs.")
    fig.subplots_adjust(top=.85,hspace=.54)
    panel(a,"A    Mean change outside the retained space","Squared residual / squared signal")
    leak = read(out/"leakage.csv")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    for key,label,col in [("gap","G alone",GRAY),("readers","Both readers",BLUE),
                          ("history","Readers + past ΔG",PURPLE),("fields","Readers + field",TEAL)]:
        v = leak[leak["space"]==key]
        a.plot(H,[s["square"].sum()/s["signal"].sum() for j in H for s in [v[v["H"]==j]]],
               color=col,label=label,marker="o",ms=4,lw=2)
    a.legend(frameon=False,fontsize=9,loc="upper right")
    panel(b,"B    Level persistence after removing the stage mean","Lagged correlation",False)
    b.set_xlabel("Lag in updates")
    times = read(out/"times.csv")
    for key,label,col in [("gap","G",BLUE),("pair","Data coupling",TEAL),
                          ("chi","Learnability",GOLD),("competition","Cross term",RED)]:
        s = times[(times["measure"]==key)&(times["stage"]=="all")&(times["kind"]=="level")]
        lags = np.unique(s["lag"])
        b.plot(lags,[np.median(s[s["lag"]==j]["acf"]) for j in lags],
               label=label,lw=2,marker="o",ms=3,color=col)
    b.legend(frameon=False,ncol=2,fontsize=9,loc="center right")
    b.set_ylim(-.2,1.05)
    panel(c,"C    Error after retaining layer pairs","Median relative error",False)
    c.set_xlabel("Updates between known endpoints")
    orders = read(out/"orders.csv")
    c.set_xscale("log",base=2)
    c.set_xticks([1,8,32,128,256],labels=[1,8,32,128,256])
    c.yaxis.set_major_formatter(PercentFormatter(1))
    for key,label,col in [("base","3 hidden layers",BLUE),("deep","5 hidden layers",RED),
                          ("conv","Convolution",PURPLE),("smooth","Tanh on Abalone",TEAL)]:
        s = orders[(orders["design"]==key)&(orders["blocks"]=="layer")&
                   (orders["stage"]=="all")&(orders["direction"]=="trained")]
        c.plot(s["H"],s["error2"],label=label,color=col,lw=2,marker="o",ms=4)
    c.legend(frameon=False,fontsize=9)
    panel(d,"D    Third-order change at shorter displacements","Median output norm",False)
    gate = read(raw/"gates_base.csv")
    gate = gate[(gate["order"]==3)&(gate["H"]==1)]
    scales = [.125,.25,.5,1]
    d.set_xscale("log",base=2)
    d.set_yscale("log")
    d.set_xticks(scales,labels=["1/8","1/4","1/2","1"])
    d.set_xlabel("Fraction of the observed one-step displacement")
    for key,label,col in [("real","ReLU",RED),("fixed","Hold gates fixed",BLUE)]:
        d.plot(scales,[np.median(gate[gate["scale"]==s][key]) for s in scales],
               marker="o",color=col,lw=2,label=label)
    d.legend(frameon=False,fontsize=9,loc="lower right")
    fig.text(.05,.04,"All spaces in A include stage indicators. A measures projection on the sampled checkpoints. B shows medians across settings and optimizers.",fontsize=9.5,color=GRAY)
    fig.savefig(out/"structure.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=HERE/"raw")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    overview(args.out,args.raw)
    structure(args.out,args.raw)
