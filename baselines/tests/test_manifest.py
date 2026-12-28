import json, unittest
from pathlib import Path
from bond_rag.options import BASELINES

class TestManifest(unittest.TestCase):
    def test_baseline_registry(self):
        expected={"random","dense_centroid","ragroute","mkp_qa","ragspot_full","fedgrag_route","resllm"}
        self.assertEqual(set(BASELINES),expected)
        m=json.loads((Path(__file__).resolve().parents[1]/"methods.json").read_text(encoding="utf-8"))
        self.assertEqual(set(m["baselines"]),expected)


if __name__=="__main__":unittest.main()
