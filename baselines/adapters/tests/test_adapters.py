import unittest
import numpy as np
from baselines.adapters import publication,mkp_qa,resllm
from bond_rag.options import BASELINES

class AdapterMathTests(unittest.TestCase):
    def test_only_seven_baselines(self):
        self.assertEqual(set(BASELINES),{"random","dense_centroid","ragroute","mkp_qa","ragspot_full","fedgrag_route","resllm"})

    def test_publication_sampling_is_seeded(self):
        v=np.array([[1.,0.],[.9,.1],[0.,1.],[.1,.9]],dtype=np.float32)
        a=publication.sample_indices(v,np.eye(2,dtype=np.float32),2,43)
        b=publication.sample_indices(v,np.eye(2,dtype=np.float32),2,43)
        self.assertEqual(a,b)
        self.assertEqual(len(set(a)),2)

    def test_mkp_teacher_and_gate(self):
        q=np.eye(2,dtype=np.float32)
        docs=np.array([[1.,0.],[.9,.1],[0.,1.]],dtype=np.float32)
        y=mkp_qa.teacher_labels(q,docs,[0,1,2],3,k=2)
        self.assertEqual(y.shape,(2,3))
        probs={f"client-{i:02d}":.1+i*.08 for i in range(10)}
        for budget in (2,3,4,5):
            selected,_=mkp_qa.gate(probs,budget,"fixed question",seed=43)
            self.assertEqual(len(selected),budget)
            self.assertEqual(selected,mkp_qa.gate(probs,budget,"fixed question",seed=43)[0])

    def test_mkp_head_fit(self):
        rng=np.random.default_rng(7);X=rng.normal(size=(80,4));Y=(X[:,:2]>0).astype(float)
        head=mkp_qa.fit_head(X,Y,seed=43,epochs=60)
        model={"head":head,"key":{"clients":["client-00","client-01"]}}
        scores=mkp_qa.probabilities(model,[1.,1.,0.,0.])
        self.assertEqual(set(scores),{"client-00","client-01"})
        self.assertTrue(all(0<=v<=1 for v in scores.values()))

    def test_resllm_exact_echo_logprob(self):
        choice={"logprobs":{"tokens":["prefix","yes","next"],"token_logprobs":[None,-.3,-.4]}}
        self.assertAlmostEqual(resllm.extract_logprob(choice,2,"yes"),-.3)
        with self.assertRaises(ValueError):
            resllm.extract_logprob(choice,2,"no")

if __name__=="__main__":unittest.main()
