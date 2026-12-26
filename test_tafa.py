import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import local_shore as shore
from vision import Follow,gray

class TafaTest(unittest.TestCase):
    def test_contour(self):
        base=shore.bp.boundary('tafa')
        cell=base[0,:2]
        changed=shore.toggle(base,*cell)
        self.assertFalse(np.array_equal(changed,base))
        np.testing.assert_array_equal(shore.toggle(changed,*cell),base)
        with self.assertRaises(ValueError):shore.toggle(base,89,81)
        with self.assertRaises(ValueError):shore.validate(set(map(tuple,base[1:])))

    def test_local(self):
        base=shore.bp.boundary('tafa')
        with TemporaryDirectory() as tmp,patch.object(shore,'FILE',Path(tmp)/'test.json'):
            changed=shore.toggle(base,*base[0,:2])
            shore.save(changed)
            np.testing.assert_array_equal(shore.load(base),changed)
            shore.FILE.write_text('[[0,0,1,0]]')
            np.testing.assert_array_equal(shore.load(base),base)

    def test_weak_ground(self):
        img=np.random.default_rng(23).integers(90,123,(540,960,3),dtype=np.uint8)
        M=np.array([[32.,0.,-1800],[0.,32.,-990],[0.,0.,1.]])
        f=Follow(img,M)
        f.locked=True
        moved=np.roll(img,6,axis=1)
        moved[410:]=0
        original=f.flow
        def first_fail(now,p,seed):
            if call.call_count==1:raise ValueError('lost')
            return original(now,p,seed)
        with patch.object(f,'flow',side_effect=first_fail) as call:
            out=f.advance(moved,gray(moved))
        np.testing.assert_allclose(out[:2,2]-M[:2,2],[6,0],atol=.3)
        with self.assertRaises(ValueError):f.advance(img,gray(np.zeros_like(img)))
