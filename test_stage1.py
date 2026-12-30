import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from argparse import Namespace
import numpy as np
from PIL import Image
import main

class Test(unittest.TestCase):
    def test_rank(self):
        rows = [["A",0],["B",2.25]]
        i, a = main.rank({"id":"test"}, np.array([0.,1.]), np.eye(2), rows)
        self.assertEqual((i,a["video_id"],a["time_s"],a["score"]), (1,"B",2.25,1.))

    def test_reload(self):
        with TemporaryDirectory() as tmp, patch("main.Encoder") as cls, patch("main.samples") as frames:
            d = Path(tmp)
            enc = cls.return_value
            enc.name, enc.device, enc.revision = "fake","cpu","test"
            enc.encode.side_effect = lambda images=None,text=None: np.eye(2) if images else np.array([[0.,1.]])
            frames.side_effect = lambda p, fps: [(0.5, Image.new("RGB",(80,60),"blue"))]
            for name in ("alpha.mp4","beta.mp4"):
                (d/name).touch()
            main.build(Namespace(videos=d, out=d/"idx", fps=4, batch=4))
            for p in d.glob("*.mp4"):
                p.unlink()
            main.save(d/"q.json", [dict(id="abc",text="test")])
            main.search(Namespace(index=d/"idx", queries=d/"q.json",out=d/"a.json"))
            self.assertEqual(main.read(d/"a.json")[0]["video_id"],"beta")
            self.assertEqual(frames.call_count,2)
            Image.open(d/"results/contact_sheet.jpg").verify()

if __name__ == "__main__":
    unittest.main()
