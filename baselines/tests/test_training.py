import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from baselines.ragroute_train import train,score_model
from baselines.make_train_queries import read_examples

class FakeSystem:
    async def embed(self,texts,context='query'):
        rows=[]
        for t in texts:
            t=t.lower()
            z=np.asarray([1. if 'alpha' in t else .1, 1. if 'beta' in t else .1],np.float32)
            rows.append(z/np.linalg.norm(z))
        return np.asarray(rows,np.float32)

class TestTraining(unittest.TestCase):
    def test_disjoint_training_and_scoring(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);prep=root/'prepared';prep.mkdir()
            (prep/'queries.jsonl').write_text(json.dumps({'query_id':'eval-1','question':'unseen test'})+'\n')
            train_path=root/'train.jsonl'
            train_path.write_text(''.join(json.dumps({'query_id':f'train-{j}','question':('alpha' if j%2 else 'beta')+f' query {j}'})+'\n' for j in range(12)))
            for cid,vec in [('client-00',[1.,0.]),('client-01',[0.,1.])]:
                np.savez_compressed(root/f'{cid}.docs.npz',vectors=np.asarray([vec],np.float32))
            meta={'fingerprint':'sample-fp','_index_root':str(root),'registry':{
                'client-00':{'centroid':[1.,0.],'size':1,'density':.9},
                'client-01':{'centroid':[0.,1.],'size':1,'density':.9}}}
            cfg=SimpleNamespace(data=SimpleNamespace(prepared_dir=str(prep)),project_root=str(root))
            checkpoint=root/'ragroute.pt'
            asyncio.run(train(FakeSystem(),cfg,meta,train_path,checkpoint,epochs=2))
            self.assertTrue(checkpoint.exists())
            v=score_model(meta,np.asarray([1.,0.],np.float32),checkpoint)
            self.assertEqual(set(v),set(meta['registry']))
            self.assertTrue(all(np.isfinite(x) for x in v.values()))
    def test_overlap_is_rejected(self):
        from baselines.core import validate_test_disjoint
        with self.assertRaisesRegex(ValueError,'LEAKAGE'):
            validate_test_disjoint([{'query_id':'q'}],[{'query_id':'q'}])

if __name__=='__main__':unittest.main()
