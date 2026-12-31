"""Held-out response metrics and donor-level split-conformal diagnostics."""
import math
import numpy as np
from scipy.stats import spearmanr

def metrics(s,pred):
    if pred.shape!=s.observed.shape or not np.isfinite(pred).all():raise ValueError("Invalid predictions")
    mask=s.intervention==0
    err=pred-s.observed;latent=pred-s.latent
    pred_nt=pred[mask];latent_nt=s.latent[mask]
    corr=float(spearmanr(pred_nt,latent_nt).statistic) if np.std(pred_nt)>1e-10 else 0.
    # Direction is evaluated only on simulator responses above a declared magnitude.
    relevant=mask&(np.abs(s.latent)>=.07)
    return {"rmse":float(np.sqrt(np.mean(err**2))),"non_target_rmse":float(np.sqrt(np.mean(err[mask]**2))),
            "latent_non_target_rmse":float(np.sqrt(np.mean(latent[mask]**2))),
            "mae":float(np.abs(err).mean()),"non_target_spearman":corr,
            "direction_accuracy":float((np.sign(pred[relevant])==np.sign(s.latent[relevant])).mean()) if relevant.any() else 0.,
            "direction_entries":int(relevant.sum()),"samples":len(s),"donors":len(set(s.donor))}

def calibrate(s,mean,scale,alpha=.10):
    if not 0<alpha<1 or np.any(scale<=0):raise ValueError("Invalid calibration")
    scores=np.abs(s.observed-mean)/scale
    grouped=np.array([scores[s.donor==d].max() for d in np.unique(s.donor)])
    rank=math.ceil((len(grouped)+1)*(1-alpha))
    if rank>len(grouped):raise ValueError("Too few calibration donors")
    return {"alpha":alpha,"donors":len(grouped),"rank":rank,"q":float(np.sort(grouped)[rank-1])}

def coverage(s,mean,scale,cal):
    radius=cal["q"]*scale
    within=np.abs(s.observed-mean)<=radius
    return {"entry_coverage":float(within.mean()),
            "simultaneous_donor_coverage":float(np.mean([within[s.donor==d].all() for d in np.unique(s.donor)])),
            "mean_interval_width":float((2*radius).mean()),"donors":int(len(set(s.donor)))}

def donor_bootstrap(s,pred,seed=51,n_boot=500):
    rng=np.random.default_rng(seed);donors=np.unique(s.donor)
    errs=(pred-s.observed)**2;mask=s.intervention==0
    sums=np.array([errs[s.donor==d][mask[s.donor==d]].sum() for d in donors]);counts=np.array([mask[s.donor==d].sum() for d in donors])
    sampled=rng.integers(0,len(donors),(n_boot,len(donors)))
    values=np.sqrt(sums[sampled].sum(1)/counts[sampled].sum(1))
    return [float(np.quantile(values,.025)),float(np.quantile(values,.975))]
