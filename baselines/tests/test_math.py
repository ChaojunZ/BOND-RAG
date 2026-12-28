import unittest
import numpy as np
from baselines.core import top_b, normalize
from baselines.indexing import cluster
from baselines.policies import dense_centroid_scores,ragspot_scores,fedgrag_route_scores
from baselines.evaluate import rank_fuse

class TestBaselineMath(unittest.TestCase):
    def setUp(self):
        self.meta={'knn':2,'registry':{
            'client-00':{'centroid':[1.,0.], 'ragspot_centroids':[[1.,0.]],'ragspot_radii':[.3], 'fedgrag_prototypes':[[1.,0.]]},
            'client-01':{'centroid':[0.,1.], 'ragspot_centroids':[[0.,1.]],'ragspot_radii':[.3], 'fedgrag_prototypes':[[0.,1.]]},
        }}
    def test_routing_direction(self):
        d=dense_centroid_scores(self.meta,np.array([1.,0.]))
        self.assertEqual(top_b(d,1),['client-00'])
        r=ragspot_scores(self.meta,np.array([1.,0.]))
        self.assertEqual(top_b(r,1),['client-00'])
        f=fedgrag_route_scores(self.meta,np.array([1.,0.]),alpha=.75,steps=2)
        self.assertEqual(top_b(f,1),['client-00'])
    def test_clustering(self):
        v=np.array([[1.,0.],[.9,.1],[0.,1.],[.1,.9]],np.float32)
        ctr,r=cluster(v,2,seed=3)
        self.assertEqual(ctr.shape,(2,2));self.assertEqual(len(r),2)
        self.assertTrue((r>=0).all())
    def test_rank_fusion(self):
        from dataclasses import dataclass
        @dataclass
        class E:
            client_id:str;chunk_id:str;score:float;title:str
            final_score:float=0.
            file_path:str=""
            content:str=""

        es=[E('client-00','a',.9,'Doc A',file_path='hotpot://Doc A'),E('client-01','b',.8,'Doc B',file_path='hotpot://Doc B')]
        titles, selected, pool=rank_fuse(es,{'client-00':1.,'client-01':.5},top_k=2)
        self.assertEqual(len(selected),2);self.assertEqual(pool,2)

if __name__=='__main__':unittest.main()
