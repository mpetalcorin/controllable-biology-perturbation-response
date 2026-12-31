"""Read-only inference for the bundled artificial network.

This is a demonstration service: it cannot accept real gene names, connect to
laboratory equipment, or recommend biological interventions.
"""
import os
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .data import generate_network, GENES, TYPES, canonical, pattern_key
from .models import GraphResponse

class NodeChange(BaseModel):
    node: int = Field(ge=0,lt=GENES)
    sign: int

class Request(BaseModel):
    baseline: list[float] = Field(min_length=GENES,max_length=GENES)
    context: int = Field(ge=0,lt=TYPES)
    changes: list[NodeChange] = Field(min_length=1,max_length=2)

class Engine:
    def __init__(self,path):
        torch.set_num_threads(2)
        bundle=torch.load(Path(path),map_location="cpu",weights_only=True)
        if bundle["version"]!=1:raise ValueError("Unsupported bundle")
        self.network=generate_network(bundle["simulator_seed"]+1)
        self.models=[]
        for state in bundle["states"]:
            model=GraphResponse(self.network);model.load_state_dict(state);model.eval();self.models.append(model)
        self.calibration=bundle["calibration"];self.seen=set(bundle["seen_patterns"])
    @torch.inference_mode()
    def infer(self,req):
        vals=np.asarray(req.baseline,dtype=np.float32)
        if not np.isfinite(vals).all() or np.max(np.abs(vals))>4.:
            raise ValueError("Baseline must contain finite artificial proxy values within [-4,4]")
        pair=canonical([(c.node,c.sign) for c in req.changes]);key=pattern_key(pair)
        z=np.zeros((1,GENES),np.float32)
        for i,s in pair:z[0,i]=s
        x=torch.tensor(vals[None]);ctx=torch.eye(TYPES)[req.context:req.context+1]
        arr=np.stack([m(x,ctx,torch.tensor(z)).numpy()[0] for m in self.models])
        mu=arr.mean(0);radius=self.calibration["q"]*(arr.std(0)+.055)
        # Unknown patterns return diagnostic estimates but never an endorsed decision.
        status="synthetic_prediction" if key in self.seen else "review_required_unseen_pattern"
        return {"model_version":1,"scope":"artificial network only","status":status,"pattern":key,
                "nodes":[f"N{i:02d}" for i in range(GENES)],"prediction":mu.tolist(),
                "lower":(mu-radius).tolist(),"upper":(mu+radius).tolist(),
                "warning":"Intervals are calibrated only for familiar synthetic patterns. No real-world action or biological inference is supported."}


@lru_cache(maxsize=1)
def get_engine():
    return Engine(os.environ.get("SYNTHETIC_MODEL_PATH","results/synthetic_ensemble.pt"))

app=FastAPI(title="Artificial Network Response",version="1.0")
@app.get("/health")
def health():
    return {"status":"available","scope":"synthetic only"}
@app.post("/v1/predict")
def infer(req:Request):
    try:return get_engine().infer(req)
    except (ValueError,TypeError) as e:raise HTTPException(status_code=422,detail=str(e)) from e
    except FileNotFoundError as e:raise HTTPException(status_code=503,detail="Run the experiment to create the local model bundle.") from e
