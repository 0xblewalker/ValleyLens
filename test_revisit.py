import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np
from vision import Follow,gray,validate
from lattice import shift

class RevisitTest(unittest.TestCase):
    def setUp(self):
        self.img=np.random.default_rng(901).integers(0,255,(540,960,3),dtype=np.uint8)
        self.M=np.array([[32.,0,480-70*32],[0,32.,270-50*32],[0,0,1.]])
        self.t=Follow(self.img,self.M)
        self.t.locked=True

    def test_out_and_back(self):
        t=self.t
        for _ in range(9):t.step(self.img)
        self.assertEqual(len(t.memory.fixed),1)
        def pan(x):
            t.step(cv.warpAffine(self.img,np.float32([[1,0,x],[0,1,0]]),(960,540)))
        for x in range(8,97,8):pan(x)
        for _ in range(9):pan(96)
        t.M=shift(t.M,[1,-2])
        for x in range(88,-1,-8):pan(x)
        for _ in range(7):pan(0)
        np.testing.assert_allclose(validate(t.M,self.img.shape),[71,48],atol=.05)
        pan(0)
        np.testing.assert_allclose(validate(t.M,self.img.shape),[70,50],atol=.05)
        self.assertEqual(t.memory.hits,1)

    def test_reject_unreliable_jump(self):
        t=self.t
        now=gray(self.img)
        t.memory.pin(now,t.M,t.origin)
        for d in ([.5,0],[0,3],[1.45,0]):
            t.M=shift(self.M,d)
            for i in (7,8):
                t.rest_frames=i
                np.testing.assert_allclose(t.revisit(now),shift(self.M,d))
        self.assertEqual(t.memory.hits,0)

    def test_preserve_shore_and_subcell(self):
        t=self.t
        t.M=shift(self.M,[1.1,-1.92])
        t.dash_axes[0]=True
        with patch.object(t.memory,'search',return_value=self.M):
            t.revisit(gray(self.img))
        np.testing.assert_allclose(t.M,shift(self.M,[1.1,.08]),atol=.001)

    def test_no_features(self):
        t=self.t
        t.memory.pin(np.zeros_like(t.ref),t.M,t.origin)
        self.assertFalse(t.memory.fixed)
