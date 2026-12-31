"""Execute matched donor-heldout benchmarks and publish measured artifacts."""
import argparse,csv,json,platform
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from .data import build_data,GENES,pattern_key
from .models import DenseResponse,GraphResponse,AdditiveBaseline,features,shuffled_prior
from .training import seed_all,train,predict
from .evaluation import metrics,calibrate,coverage,donor_bootstrap

REGIMES=("nominal","new_pairs","new_targets")

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plot(out,rows,hist,uncertainty,net,scenarios):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":130})
    names=list(dict.fromkeys(r["model"] for r in rows))
    colors=["#64748b","#0b7285","#2a9d8f","#577590","#d97706","#7c3aed","#be185d"]
    fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
    x=np.arange(len(REGIMES));width=.10
    for i,name in enumerate(names):
        rr=[r for r in rows if r["model"]==name]
        ax.bar(x+(i-(len(names)-1)/2)*width,[r["latent_non_target_rmse"] for r in rr],width,label=name.replace("_"," "),color=colors[i%len(colors)])
    ax.set_xticks(x,["Familiar pool","Unseen pairs","Unseen targets"]);ax.set(ylabel="Latent non-target RMSE",title="Predicting responses beyond intervention nodes");ax.legend(ncol=4,fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"generalisation.png");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8.8,3.8),layout="constrained")
    for ax,a,title in zip(axs,[net.truth,net.prior],["Hidden simulator graph","Imperfect signed prior"]):
        m=ax.imshow(a,cmap="coolwarm",vmin=-max(abs(a).max(),1e-6),vmax=max(abs(a).max(),1e-6))
        ax.set(title=title,xlabel="Sender node",ylabel="Receiver node");fig.colorbar(m,ax=ax,shrink=.8)
    fig.savefig(out/"network.png");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for name,data in hist.items():
        if name.startswith("graph_seed") and name!="graph_seed1":continue
        ax.plot([p["epoch"] for p in data],[p["validation_loss"] for p in data],label=name.replace("_"," "))
    ax.set(xlabel="Epoch",ylabel="Weighted validation MSE",title="Model selection on independent validation donors");ax.legend();ax.grid(alpha=.2);fig.savefig(out/"learning_curves.png");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.3),layout="constrained")
    x=np.arange(3);ax.bar(x-.18,[r["entry_coverage"] for r in uncertainty],.36,label="Entry coverage",color="#2a9d8f")
    ax.bar(x+.18,[r["simultaneous_donor_coverage"] for r in uncertainty],.36,label="All entries per donor",color="#577590")
    ax.axhline(.9,ls="--",color="#c2410c",label="Calibration target")
    ax.set_xticks(x,["Familiar pool","Unseen pairs","Unseen targets"]);ax.set_ylim(0,1.07);ax.set(ylabel="Empirical coverage",title="Donor-level calibration and shifted regimes");ax.legend();fig.savefig(out/"uncertainty.png");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.4),layout="constrained")
    s=scenarios[0];x=np.arange(GENES);mu=np.array(s["prediction"]);lo=np.array(s["lower"]);hi=np.array(s["upper"])
    ax.fill_between(x,lo,hi,alpha=.16,color="#0b7285",label="Calibrated interval")
    ax.plot(x,s["observed"],"o",ms=3,color="#64748b",label="Noisy observed proxy")
    ax.plot(x,mu,color="#0b7285",label="Ensemble prediction");ax.plot(x,s["latent"],ls="--",color="#d97706",label="Simulator truth (evaluation only)")
    for idx in s["selected_nodes"]:ax.axvline(idx,alpha=.25,color="#b91c1c")
    ax.set(xlabel="Artificial network node",ylabel="Response (log-expression proxy)",title="Example held-out perturbation response");ax.legend(ncol=2,fontsize=8)
    fig.savefig(out/"response_example.png");plt.close(fig)

def main(output="results",epochs=30,threads=2,device="cpu",save_model=True):
    torch.set_num_threads(threads)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    data=build_data()
    split=data.splits;net=data.network
    dump(out/"data_audit.json",data.audit)
    dump(out/"network_prior.json",{"nodes":[f"N{i:02d}" for i in range(GENES)],"groups":net.group.tolist(),
                                 "edges":[{"receiver":int(a),"sender":int(b),"sign":int(net.prior[a,b])} for a,b in np.argwhere(net.prior!=0)]})
    ridge=Ridge(alpha=2).fit(features(split["train"]),split["train"].observed)
    add=AdditiveBaseline().fit(split["train"])
    predictions={"zero":{k:np.zeros_like(split[k].observed) for k in REGIMES},
                 "additive":{k:add.predict(split[k]) for k in REGIMES},
                 "ridge":{k:ridge.predict(features(split[k])) for k in REGIMES}}
    hist={};train_stats={};models=[]
    recipes=[("dense",41,lambda:DenseResponse()),("graph_shuffled",41,lambda:GraphResponse(net,prior=shuffled_prior(net.prior))),
             ("graph_seed1",41,lambda:GraphResponse(net)),("graph_seed2",43,lambda:GraphResponse(net)),("graph_seed3",47,lambda:GraphResponse(net))]
    for name,seed,factory in recipes:
        print("Training",name,flush=True);seed_all(seed);m=factory()
        m,h,stats=train(m,split["train"],split["validation"],epochs=epochs,seed=seed,device=device)
        hist[name]=h;train_stats[name]=stats
        if name.startswith("graph_seed"):models.append(m)
        else:predictions[name]={k:predict(m,split[k],device) for k in REGIMES}
        print(name,"best validation loss",stats["validation_loss"],"epoch",stats["best_epoch"],flush=True)
    means={};scales={}
    for k in (*REGIMES,"calibration"):
        arr=np.stack([predict(m,split[k],device) for m in models])
        means[k]=arr.mean(0);scales[k]=arr.std(0)+.055
    predictions["graph_single"]={k:predict(models[0],split[k],device) for k in REGIMES}
    predictions["graph_ensemble"]={k:means[k] for k in REGIMES}
    rows=[]
    for name,ps in predictions.items():
        for k in REGIMES:
            ci=donor_bootstrap(split[k],ps[k])
            rows.append({"model":name,"regime":k,**metrics(split[k],ps[k]),"non_target_rmse_ci_low":ci[0],"non_target_rmse_ci_high":ci[1]})
    write_csv(out/"metrics.csv",rows);dump(out/"training_history.json",hist);dump(out/"training_stats.json",train_stats)
    seed_rows=[{"seed":seed,"regime":k,**metrics(split[k],predict(m,split[k],device))}
               for seed,m in zip((41,43,47),models) for k in REGIMES]
    write_csv(out/"seed_sensitivity.csv",seed_rows)
    cal=calibrate(split["calibration"],means["calibration"],scales["calibration"])
    unc=[{"regime":k,**coverage(split[k],means[k],scales[k],cal)} for k in REGIMES]
    write_csv(out/"uncertainty.csv",unc);dump(out/"calibration.json",cal)
    # Save deterministic examples for dashboard; no cherry-picked best cases.
    scenes=[]
    for k in REGIMES:
        for i in range(4):
            s=split[k];mu=means[k][i];radius=cal["q"]*scales[k][i]
            scenes.append({"regime":k,"sample_id":str(s.sample_id[i]),"pattern":str(s.pattern[i]),
               "selected_nodes":np.flatnonzero(s.intervention[i]).tolist(),"prediction":mu.tolist(),
               "observed":s.observed[i].tolist(),"latent":s.latent[i].tolist(),
               "lower":(mu-radius).tolist(),"upper":(mu+radius).tolist(),
               "baseline":s.baseline[i].tolist(),"context":int(s.context[i].argmax()),
               "intervention":s.intervention[i].tolist()})
    dump(out/"scenarios.json",scenes)
    if save_model:
        # Portable component state; no pickled model classes or user information.
        torch.save({"states":[{k:v.detach().cpu() for k,v in m.state_dict().items()} for m in models],
                    "simulator_seed":2026,"calibration":cal,"seen_patterns":sorted(set(split["train"].pattern.tolist())),
                    "version":1},out/"synthetic_ensemble.pt")
    dump(out/"environment.json",{"python":platform.python_version(),"torch":str(torch.__version__),"device":device,"threads":threads,
                                "epochs_requested":epochs,"seed":2026,"training_samples":len(split["train"]), "calibration_donors":12})
    plot(out,rows,hist,unc,net,scenes)
    print("Wrote results to",out,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--output",default="results");a.add_argument("--epochs",type=int,default=30)
    a.add_argument("--threads",type=int,default=2);a.add_argument("--device",default="cpu");a.add_argument("--no-model",action="store_true")
    q=a.parse_args()
    if q.epochs<1: a.error("epochs must be positive")
    main(q.output,q.epochs,q.threads,q.device,not q.no_model)
