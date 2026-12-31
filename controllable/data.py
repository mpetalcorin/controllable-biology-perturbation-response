"""Original artificial regulatory networks, abstract interventions and split audits.

No biological sequences, clinical records, named organisms or real targets are used.
Each observation is a continuous log-expression proxy, not a sequencing read.
"""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

GENES = 48
MODULES = 4
TYPES = 3
MOTIF_LENGTH = 16
SPLITS = ("train", "validation", "calibration", "nominal", "new_pairs", "new_targets")

@dataclass
class Network:
    truth: np.ndarray
    prior: np.ndarray
    group: np.ndarray
    tokens: np.ndarray
    withheld: np.ndarray

@dataclass
class Samples:
    baseline: np.ndarray
    context: np.ndarray
    intervention: np.ndarray
    observed: np.ndarray
    latent: np.ndarray
    donor: np.ndarray
    pattern: np.ndarray
    sample_id: np.ndarray
    def __len__(self):
        return len(self.donor)

@dataclass
class ExperimentData:
    network: Network
    splits: dict[str, Samples]
    audit: dict

def generate_network(seed=51):
    rng=np.random.default_rng(seed)
    group=np.repeat(np.arange(MODULES),GENES//MODULES)
    truth=np.zeros((GENES,GENES),dtype=np.float32)
    # Directed, signed interactions: rows are receivers, columns are senders.
    for receiver in range(GENES):
        same=np.where((group==group[receiver]) & (np.arange(GENES)!=receiver))[0]
        other=np.where(group!=group[receiver])[0]
        parents=np.r_[rng.choice(same,4,replace=False),rng.choice(other,2,replace=False)]
        truth[receiver,parents]=rng.choice([-1,1],len(parents))*rng.uniform(.3,1,len(parents))
    truth *= (.88 / np.maximum(np.abs(truth).sum(1,keepdims=True),1e-8))
    prior=np.sign(truth).astype(np.float32)
    for a,b in np.argwhere(prior!=0):
        if rng.random()<.12: prior[a,b]=0
    for receiver in range(GENES):
        choices=np.where((prior[receiver]==0)&(np.arange(GENES)!=receiver))[0]
        if rng.random()<.75: prior[receiver,rng.choice(choices)]=rng.choice([-1,1])
    # Artificial four-symbol barcodes, not DNA/RNA bases. The first four tokens
    # probabilistically mark the simulated module; remaining tokens are random.
    tokens=rng.integers(0,4,(GENES,MOTIF_LENGTH),dtype=np.int64)
    tokens[:,:4]=np.where(rng.random((GENES,4))<.85,group[:,None],tokens[:,:4])
    withheld=np.array([rng.choice(np.where(group==g)[0],2,replace=False) for g in range(MODULES)]).ravel()
    return Network(truth,prior,group,tokens,np.sort(withheld))

def canonical(pairs):
    pairs=tuple(sorted((int(i),int(s)) for i,s in pairs))
    if len(pairs) not in (1,2) or len({i for i,s in pairs})!=len(pairs):
        raise ValueError("Expected one or two distinct abstract nodes")
    if any(i<0 or i>=GENES or s not in (-1,1) for i,s in pairs):
        raise ValueError("Invalid intervention")
    return pairs

def pattern_key(pairs):
    return ";".join(f"N{i:02d}:{s:+d}" for i,s in canonical(pairs))

def pattern_sets(network,seed=13):
    rng=np.random.default_rng(seed)
    known=np.setdiff1d(np.arange(GENES),network.withheld)
    singles=[((int(i),s),) for i in known for s in (-1,1)]
    pairs=[canonical(((i,s),(j,t))) for ix,i in enumerate(known) for j in known[ix+1:]
           for s,t in [(-1,-1),(-1,1),(1,-1),(1,1)]]
    rng.shuffle(pairs)
    # Pair identities, not just signed versions, are held out. Exclude every
    # sign combination of reserved pair identities from familiar patterns.
    held_ids=set()
    for pp in pairs:
        ids=tuple(i for i,_ in pp)
        held_ids.add(ids)
        if len(held_ids)==28: break
    new_pairs=[pp for pp in pairs if tuple(i for i,_ in pp) in held_ids]
    train_pairs=[pp for pp in pairs if tuple(i for i,_ in pp) not in held_ids][:112]
    new_targets=[((int(i),s),) for i in network.withheld for s in (-1,1)]
    return {"familiar":singles+train_pairs,"new_pairs":new_pairs,"new_targets":new_targets}

def mechanism(network,baseline,context,intervention):
    """Bounded dimensionless dynamics; exposed only to simulation and tests."""
    mod=network.group
    gate=.83 + .20*np.tanh(baseline) + .10*context[:,mod % TYPES]
    direct=intervention*gate
    delta=np.zeros_like(baseline,dtype=np.float32)
    for _ in range(6):
        propagated=(delta @ network.truth.T)
        delta=direct + .82*np.tanh(propagated + .14*baseline*delta)*gate
    return delta.astype(np.float32)

def _generate(network,donors,patterns,n_per_donor,seed,split):
    rng=np.random.default_rng(seed)
    pattern_rng=np.random.default_rng(seed+809)
    feature=[];ctx=[];pert=[];obs=[];latent=[];donor_out=[];keys=[];samples=[]
    for donor in donors:
        # Donor baseline is drawn independently and contributes correlated cells.
        donor_effect=rng.normal(0,.23,GENES)
        for j in range(n_per_donor):
            cell_type=int(rng.integers(TYPES))
            context=np.eye(TYPES,dtype=np.float32)[cell_type]
            baseline=(rng.normal(0,.35,GENES)+donor_effect+
                      .40*(network.group%TYPES==cell_type)).astype(np.float32)
            pair=patterns[int(pattern_rng.integers(len(patterns)))]
            z=np.zeros(GENES,np.float32)
            for i,s in pair:z[i]=s
            y=mechanism(network,baseline[None,:],context[None,:],z[None,:])[0]
            feature.append(baseline+rng.normal(0,.04,GENES))
            ctx.append(context);pert.append(z);latent.append(y)
            obs.append(y+rng.normal(0,.055,GENES))
            donor_out.append(donor);keys.append(pattern_key(pair));samples.append(f"{split}-D{donor:03d}-{j:03d}")
    fl=lambda a:np.asarray(a,dtype=np.float32)
    return Samples(fl(feature),fl(ctx),fl(pert),fl(obs),fl(latent),np.array(donor_out),
                   np.array(keys),np.array(samples))

def _digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

def build_data(seed=2026, n_train=36, n_per_train=64, n_eval=32):
    network=generate_network(seed+1);patterns=pattern_sets(network,seed+2)
    # Disjoint donors across tuning, calibration and held-out evaluation.
    # The same test donors are used in three regimes to enable a matched comparison.
    train=np.arange(n_train);val=np.arange(n_train,n_train+10)
    calib=np.arange(n_train+10,n_train+22);test=np.arange(n_train+22,n_train+38)
    specs={"train":(train,"familiar",n_per_train),"validation":(val,"familiar",n_eval),
           "calibration":(calib,"familiar",n_eval),"nominal":(test,"familiar",n_eval),
           "new_pairs":(test,"new_pairs",n_eval),"new_targets":(test,"new_targets",n_eval)}
    splits={k:_generate(network,ids,patterns[pat],n,seed+100+i if k not in ("new_pairs","new_targets") else seed+103,k)
            for i,(k,(ids,pat,n)) in enumerate(specs.items())}
    audit={"seed":seed,"nodes":GENES,"modules":MODULES,"network_prior_edges":int(np.count_nonzero(network.prior)),
           "simulator_edges":int(np.count_nonzero(network.truth)),"withheld_targets":[f"N{i:02d}" for i in network.withheld],
           "prior_sha256":_digest(network.prior),"intervention_pools":{k:len(v) for k,v in patterns.items()},
           "splits":{},"protocol":{"donor_disjoint_across_partitions":True,
           "heldout_pair_identity_disjoint":True,"heldout_targets_excluded_from_training":True,
           "same_test_donors_across_regimes":True,"calibration_never_used_for_training":True}}
    for k,s in splits.items():
        audit["splits"][k]={"samples":len(s),"donors":int(len(set(s.donor))),"patterns_observed":len(set(s.pattern)),
                           "sha256":_digest(s.observed),"mean_absolute_response":float(np.abs(s.observed).mean())}
    validate_splits(splits,network)
    return ExperimentData(network,splits,audit)

def validate_splits(splits,network):
    base=[set(splits[k].donor) for k in ("train","validation","calibration","nominal")]
    assert all(not (a&b) for i,a in enumerate(base) for b in base[i+1:])
    assert set(splits["nominal"].donor)==set(splits["new_pairs"].donor)==set(splits["new_targets"].donor)
    assert np.array_equal(splits["nominal"].baseline,splits["new_pairs"].baseline)
    assert np.array_equal(splits["nominal"].baseline,splits["new_targets"].baseline)
    ids=[str(x) for s in splits.values() for x in s.sample_id]
    assert len(set(ids))==len(ids)
    def pair_ids(s): return {tuple(np.flatnonzero(x)) for x in s.intervention if np.count_nonzero(x)==2}
    for k in ("train","validation","calibration","nominal"):
        assert not np.any(splits[k].intervention[:,network.withheld])
        assert not pair_ids(splits[k])&pair_ids(splits["new_pairs"])
    assert np.all(np.count_nonzero(splits["new_targets"].intervention[:,network.withheld],axis=1)==1)
    for s in splits.values():
        assert np.isfinite(s.baseline).all() and np.isfinite(s.observed).all()
    return True
