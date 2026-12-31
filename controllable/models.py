"""Baselines, dense neural network and signed-message graph model."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .data import GENES,TYPES,MODULES

def normalise_signed(prior):
    a=np.asarray(prior,dtype=np.float32)
    scale=np.maximum(np.abs(a).sum(axis=1,keepdims=True),1.)
    return np.maximum(a,0)/scale,np.maximum(-a,0)/scale

def shuffled_prior(prior,seed=99):
    # Simultaneous row/column permutation preserves degree distribution and signs
    # but removes the correspondence between node identities and edges.
    p=np.random.default_rng(seed).permutation(len(prior))
    return prior[np.ix_(p,p)].copy()

class BarcodeEncoder(nn.Module):
    """Sequence encoder for artificial, four-symbol node barcodes only."""
    def __init__(self,width=12):
        super().__init__()
        self.embedding=nn.Embedding(4,8)
        self.conv=nn.Conv1d(8,width,kernel_size=3,padding=1)
    def forward(self,tokens):
        return torch.relu(self.conv(self.embedding(tokens).transpose(1,2))).mean(-1)

class GraphLayer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.self_linear=nn.Linear(width,width)
        self.pos_linear=nn.Linear(width,width,bias=False)
        self.neg_linear=nn.Linear(width,width,bias=False)
        self.norm=nn.LayerNorm(width)
    def forward(self,x,pos,neg):
        m=self.self_linear(x)+self.pos_linear(pos@x)+self.neg_linear(neg@x)
        return self.norm(x+torch.nn.functional.gelu(m))

class GraphResponse(nn.Module):
    def __init__(self,network,width=24,layers=3,prior=None):
        super().__init__()
        pos,neg=normalise_signed(network.prior if prior is None else prior)
        self.register_buffer("pos",torch.tensor(pos));self.register_buffer("neg",torch.tensor(neg))
        self.register_buffer("tokens",torch.tensor(network.tokens,dtype=torch.long))
        self.register_buffer("groups",torch.eye(MODULES)[torch.tensor(network.group)])
        self.barcode=BarcodeEncoder()
        self.encoder=nn.Linear(2+TYPES+MODULES+12,width)
        self.layers=nn.ModuleList(GraphLayer(width) for _ in range(layers))
        self.head=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        self.direct=nn.Linear(2,1,bias=False)
    def forward(self,baseline,context,intervention):
        b,g=baseline.shape
        local=torch.stack([baseline,intervention],dim=-1)
        static=torch.cat([self.groups,self.barcode(self.tokens)],dim=-1)[None].expand(b,-1,-1)
        q=torch.cat([local,context[:,None,:].expand(-1,g,-1),static],dim=-1)
        x=torch.nn.functional.gelu(self.encoder(q))
        for layer in self.layers:x=layer(x,self.pos,self.neg)
        return self.head(x).squeeze(-1)+self.direct(local).squeeze(-1)

class DenseResponse(nn.Module):
    def __init__(self,width=96):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(3*GENES+TYPES,width),nn.GELU(),nn.Linear(width,width),
                               nn.GELU(),nn.Linear(width,GENES))
    def forward(self,baseline,context,intervention):
        return self.net(torch.cat([baseline,context,intervention,baseline*intervention],dim=1))

def features(s):
    return np.concatenate([s.baseline,s.context,s.intervention,s.baseline*s.intervention],axis=1)

class AdditiveBaseline:
    def fit(self,s):
        self.effects={}
        for i in range(GENES):
            for sign in (-1,1):
                m=(np.count_nonzero(s.intervention,axis=1)==1)&(s.intervention[:,i]==sign)
                self.effects[i,sign]=s.observed[m].mean(0) if np.any(m) else np.zeros(GENES,dtype=np.float32)
        return self
    def predict(self,s):
        out=np.zeros_like(s.observed)
        for ix,z in enumerate(s.intervention):
            for i in np.flatnonzero(z):
                out[ix]+=self.effects[int(i),int(z[i])]
        return out
