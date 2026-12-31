"""Fixed-seed training with validation-based early stopping and fail-fast checks."""
import copy
import time
import numpy as np
import torch
from torch import nn

def seed_all(seed):
    np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def tensors(s,device):
    return tuple(torch.as_tensor(x,dtype=torch.float32,device=device) for x in
                 (s.baseline,s.context,s.intervention,s.observed))

def masked_loss(pred,y,z):
    # Non-target responses are the key prediction task.
    weight=torch.where(z==0,2.,1.)
    return ((pred-y).square()*weight).mean()

@torch.no_grad()
def predict(model,s,device="cpu",batch_size=128):
    model.eval();a,c,z,_=tensors(s,device);out=[]
    for i in range(0,len(s),batch_size):out.append(model(a[i:i+batch_size],c[i:i+batch_size],z[i:i+batch_size]).cpu().numpy())
    return np.concatenate(out)

def train(model,train,validation,epochs=35,seed=44,device="cpu",batch_size=96):
    start=time.perf_counter();model=model.to(device);a,c,z,y=tensors(train,device)
    av,cv,zv,yv=tensors(validation,device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
    generator=torch.Generator().manual_seed(seed)
    best=float("inf");best_state=None;history=[];best_epoch=0
    for ep in range(1,epochs+1):
        model.train();order=torch.randperm(len(train),generator=generator).to(device)
        loss_total=0.
        for idx in order.split(batch_size):
            opt.zero_grad(set_to_none=True);loss=masked_loss(model(a[idx],c[idx],z[idx]),y[idx],z[idx])
            if not bool(torch.isfinite(loss)): raise FloatingPointError("Non-finite training loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            loss_total+=float(loss.detach())*len(idx)
        model.eval()
        with torch.no_grad():val=float(masked_loss(model(av,cv,zv),yv,zv))
        history.append({"epoch":ep,"train_loss":loss_total/len(train),"validation_loss":val})
        if val<best:
            best=val;best_epoch=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if ep-best_epoch>=8:break
    model.load_state_dict(best_state)
    return model,history,{"best_epoch":best_epoch,"validation_loss":best,"parameters":sum(p.numel() for p in model.parameters()),
                          "seconds":time.perf_counter()-start,"epochs_executed":len(history)}
