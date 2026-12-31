import unittest
from contrast import probes, choose, measure
from unittest.mock import Mock
import numpy as np

class ContrastTests(unittest.TestCase):
    def test_color_swaps(self):
        prompts,_=probes("Find a blue truck near the station.")
        self.assertEqual(prompts[0],"a photo of blue truck")
        self.assertIn("a photo of white truck",prompts)
        self.assertEqual(len(probes("Find a blue or red truck.")[0]),1)

    def test_mismatched_scene(self):
        m=np.eye(2)
        enc=Mock()
        enc.encode.return_value=np.array([[0.,1.]])
        r=measure({"id":"abc","text":"Show a dog on a bridge"},np.array([.31,.12]),m,
                  [("river",1),("yard",3)],"center",enc)
        self.assertEqual(choose(r,.2)[1],{"id":"abc","status":"NOT_FOUND"})

    def test_color_conflict(self):
        enc=Mock()
        enc.encode.return_value=np.array([[.20]]+[[.25]]*10)
        r=measure({"id":"x","text":"Find a green boat"},np.array([.30]),np.ones((1,1)),
                  [("pond",2)],"center",enc)
        self.assertAlmostEqual(r["support"],.20)
        self.assertEqual(choose(r,.24)[1]["status"],"NOT_FOUND")

    def test_support_does_not_rerank(self):
        record = dict(id="new", candidates=[
            dict(index=5, video_id="x", time_s=3., score=.35, support=.12),
            dict(index=8, video_id="y", time_s=7., score=.29, support=.28)])
        i,answer = choose(record,.25)
        self.assertEqual((i,answer["video_id"],answer["time_s"]),(5,"x",3.))
        self.assertEqual(choose(record,.30)[1]["status"],"NOT_FOUND")
