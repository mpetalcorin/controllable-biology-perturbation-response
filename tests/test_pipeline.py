import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from controllable.data import build_data,generate_network,mechanism,canonical,pattern_sets,GENES,TYPES
from controllable.models import GraphResponse,DenseResponse,shuffled_prior,AdditiveBaseline
from controllable.training import seed_all,train,predict
from controllable.evaluation import metrics,calibrate,coverage,donor_bootstrap
torch.set_num_threads(1)

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=build_data(n_train=8,n_per_train=20,n_eval=8)
        cls.net=cls.data.network
    def test_deterministic_generation(self):
        other=build_data(n_train=8,n_per_train=20,n_eval=8)
        self.assertEqual(self.data.audit,other.audit)
    def test_split_leakage(self):
        s=self.data.splits
        self.assertFalse(set(s["train"].donor)&set(s["nominal"].donor))
        self.assertFalse(set(s["train"].donor)&set(s["calibration"].donor))
        self.assertFalse(np.any(s["train"].intervention[:,self.net.withheld]))
        self.assertFalse(set(s["train"].pattern)&set(s["new_pairs"].pattern))
        self.assertTrue(np.array_equal(s["nominal"].baseline,s["new_targets"].baseline))
    def test_intervention_canonical(self):
        self.assertEqual(canonical([(3,-1),(1,1)]),((1,1),(3,-1)))
        for q in [[(3,1),(3,-1)],[(48,1)],[(1,0)],[]]:
            with self.assertRaises(ValueError):canonical(q)
    def test_zero_intervention(self):
        x=np.ones((3,GENES),np.float32);c=np.eye(TYPES,dtype=np.float32)
        self.assertTrue(np.all(mechanism(self.net,x,c,np.zeros_like(x))==0))
    def test_network_sanity(self):
        self.assertTrue(np.all(np.diag(self.net.truth)==0))
        self.assertTrue(np.all(np.abs(self.net.truth).sum(1)<1))
        q=shuffled_prior(self.net.prior)
        np.testing.assert_array_equal(np.sort(q.sum(1)),np.sort(self.net.prior.sum(1)))
        self.assertFalse(np.array_equal(q,self.net.prior))
    def test_model_shape_and_gradients(self):
        for m in (GraphResponse(self.net),DenseResponse()):
            x=torch.randn(4,GENES);c=torch.eye(TYPES)[[0,1,2,0]];z=torch.zeros_like(x);z[:,0]=1
            out=m(x,c,z);self.assertEqual(out.shape,(4,GENES));out.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_reproducible_training(self):
        s=self.data.splits;models=[]
        for _ in range(2):
            seed_all(77);m,h,stats=train(GraphResponse(self.net),s["train"],s["validation"],epochs=2,seed=77)
            models.append(predict(m,s["nominal"]))
        np.testing.assert_array_equal(*models)
    def test_calibration_donor_level(self):
        s=self.data.splits["calibration"];mu=np.zeros_like(s.observed);scale=np.ones_like(mu)
        cal=calibrate(s,mu,scale);self.assertEqual(cal["donors"],12);self.assertEqual(cal["rank"],12)
        self.assertAlmostEqual(cal["q"],float(np.abs(s.observed).max()))
        self.assertEqual(coverage(s,mu,scale,cal)["simultaneous_donor_coverage"],1.)
    def test_metrics_and_bootstrap(self):
        s=self.data.splits["nominal"];m=metrics(s,s.observed)
        self.assertEqual(m["rmse"],0.);self.assertEqual(donor_bootstrap(s,s.observed),[0.,0.])
    def test_additive_baseline(self):
        a=AdditiveBaseline().fit(self.data.splits["train"])
        p=a.predict(self.data.splits["new_targets"])
        self.assertTrue(np.all(p==0))
    def test_service_synthetic_bundle(self):
        from controllable.service import Engine,Request,NodeChange
        model=GraphResponse(self.net)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"m.pt"
            torch.save({"version":1,"simulator_seed":2026,"states":[model.state_dict()],
                        "calibration":{"q":5.},"seen_patterns":["N00:+1"]},path)
            e=Engine(path);q=Request(baseline=[0.]*GENES,context=0,changes=[NodeChange(node=0,sign=1)])
            out=e.infer(q);self.assertEqual(len(out["prediction"]),GENES);self.assertEqual(out["status"],"synthetic_prediction")
            q.changes=[NodeChange(node=1,sign=-1)];self.assertIn("review_required",e.infer(q)["status"])
            q.changes=[NodeChange(node=1,sign=0)]
            with self.assertRaises(ValueError):e.infer(q)

if __name__=="__main__":unittest.main()
