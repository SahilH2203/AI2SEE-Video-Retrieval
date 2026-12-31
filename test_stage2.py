import unittest
from PIL import Image, ImageOps
import numpy as np
from views import views, score_views, regions

class DetailTests(unittest.TestCase):
    def test_bottom_left_marker(self):
        # Q08: place a high-contrast target in the left strip of a 16:9 image.
        im = Image.new("RGB",(1600,900),"black")
        im.paste((255,0,0),(80,700,180,800))
        original, full, *tiles = views(im)
        center = ImageOps.fit(original,(224,224))
        self.assertEqual(center.getchannel("R").getextrema()[1],0)
        self.assertGreater(full.getchannel("R").getextrema()[1],240)
        self.assertTrue(any((np.asarray(t)[:,:,0]==255).sum()==10000 for t in tiles))

    def test_coverage(self):
        covered = np.zeros((900,1600),dtype=bool)
        for x,y,r,b in regions(1600,900):
            covered[y:b,x:r] = True
        self.assertTrue(covered.all())

    def test_rank_changes_on_local_evidence(self):
        m = np.zeros((2,8,1),dtype=float)
        m[0,:,0] = 0.25
        m[1,:,0] = [0.20,0.26,0,0,0,0.4,0,0]
        v = np.ones(1)
        self.assertEqual(score_views(m,v,"center").argmax(),0)
        fused = score_views(m,v,"fusion")
        self.assertEqual(fused.argmax(),1)
        self.assertAlmostEqual(fused[1],0.295)

    def test_selected_weights(self):
        m = np.array([[[0.2],[0.3],[0.4],[0.1],[0.1],[0.1],[0.1],[0.1]]])
        self.assertAlmostEqual(score_views(m,np.ones(1),"selected")[0],0.27)
