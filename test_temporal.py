import unittest
import numpy as np
from temporal import TextCache,parse,ordered,rise,Engine

class Fake:
    def __init__(self):
        self.calls=0
    def encode(self,text):
        self.calls+=1
        return np.array([[0.,1.] if "bell" in t else [1.,0.] for t in text])

class TemporalTest(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(parse("After the bell, show a runner."),("after","a runner",["the bell"],False))
        self.assertEqual(parse("Before the rain, find a train.")[0],"before")
    def test_infix(self):
        self.assertEqual(parse("Show a runner, before the bell."),("before","a runner",["the bell"],False))
        self.assertIsNone(parse("Find a yellow taxi."))
    def test_reference_changes_target(self):
        t=np.arange(5.)
        s=np.array([0.,.8,1.,.7,0.])
        r=[np.array([0.,0.,1.,0.,0.])]
        self.assertEqual(ordered(t,s,r,"before")[0],1)
        self.assertEqual(ordered(t,s,r,"after")[0],3)
    def test_no_valid_order(self):
        self.assertIsNone(ordered(np.arange(3),np.ones(3),[np.array([0,0,1])],"after"))
    def test_clip_isolation_and_new_ids(self):
        m=np.array([[.1,1],[.2,0],[.9,0],[.8,0]])
        e=Engine(Fake(),m,[("other",0),("ref",1),("ref",2),("ref",3)],-1)
        self.assertEqual(e.query(dict(id="unseen",text="runner after bell"))[1]["status"],"NOT_FOUND")
    def test_cache(self):
        f=Fake()
        c=TextCache(f,True)
        control=TextCache(Fake(),False)
        for text in [["a"],["a"],["bell","a"]]:
            np.testing.assert_array_equal(c.encode(text),control.encode(text))
        self.assertEqual(f.calls,2)
    def test_transition(self):
        a=np.array([1,1,1,.5,0,0,0.])
        self.assertEqual(rise(np.arange(7)*.5,1-a,a,1-a),3)
