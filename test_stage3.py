import unittest
import numpy as np
from rejection import decide,diverse
from run_stage3 import fit,report

class RejectionTests(unittest.TestCase):
    def test_near_match(self):
        r=dict(id="other",candidates=[dict(index=0,score=.35,itm=-1.)])
        self.assertEqual(decide(r,0)[1],{"id":"other","status":"NOT_FOUND"})

    def test_second_frame_and_boundary(self):
        r=dict(id="other",candidates=[dict(index=0,itm=-1.),
               dict(index=1,video_id="clip",time_s=2.,score=.28,itm=0.)])
        self.assertEqual(decide(r,0),(1,dict(id="other",status="FOUND",video_id="clip",time_s=2.,score=.28)))

    def test_diversity(self):
        rows=[("a",1),("a",1.1),("b",1.2),("a",3)]
        self.assertEqual(diverse(np.array([4,3,2,1]),rows),[0,2,3])

    def test_no_holdout_fit(self):
        rows={"p":{"itm":2},"n":{"itm":-1},"unseen":{"itm":1.9}}
        self.assertEqual(fit(rows,{"p":True,"n":False},"itm"),.5)

    def test_missed_positive_is_lost(self):
        m=report({"a":True,"b":False},{"a":False,"b":False})
        self.assertEqual((m["FN"],m["TN"]),(1,1))
