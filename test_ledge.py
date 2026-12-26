import unittest
import cv2 as cv
import numpy as np
from vision import Follow
from lattice import project,shift
from shore_lock import ledge_offset
from shore_survey import strokes

class LedgeTest(unittest.TestCase):
    def setUp(self):
        self.img=np.full((640,960,3),(155,91,53),np.uint8)
        self.edges=np.array([[15,30,16,30]]+[[16,y,16,y+1] for y in range(25,30)]+[[15,y,15,y+1] for y in range(30,35)])
        self.M=np.array([[60.,0,306-60*14.5],[0,60,328-60*29.5],[0,0,1.]])
        self.t=Follow(self.img,self.M)
        self.t.locked=True
        self.t.shore_edges=self.edges
        for x in (312,343):
            cv.line(self.img,(x,338),(x+18,338),(70,184,225),4)
        for y in range(78,590,32):
            x=369 if y<338 else 309
            cv.line(self.img,(x,y),(x,y+18),(70,184,225),4)

    def test_moving(self):
        for i in (0,1):
            img=np.roll(self.img,4*i,axis=0)
            pose=shift(self.M,[0,-4*i/60])
            out,changed=self.t.refine_shore(img,pose,moving=True)
            self.assertEqual(changed,bool(i))
        np.testing.assert_allclose(project(out,[[14.5,29.5]])[0],[309,342],atol=1)

    def test_partial(self):
        raw=[]
        strokes(self.img,isolated=raw)
        self.assertIsNotNone(ledge_offset(self.M,self.edges,raw))
        self.assertIsNone(ledge_offset(self.M,self.edges,[raw[0][:1],raw[1]]))
        self.assertIsNone(ledge_offset(self.M,self.edges,[raw[0],raw[1][raw[1][:,0]>350]]))

    def test_brush(self):
        self.assertIs(self.t.commit_brush(self.img,shift(self.M,[.3,.25])),self.t.M)
        np.testing.assert_allclose(self.t.M,self.M)

    def test_single_dash_needs_white_grid(self):
        from unittest.mock import patch
        raw=[]
        strokes(self.img,isolated=raw)
        partial=[raw[0][:1],raw[1]]
        self.assertIsNone(ledge_offset(self.M,self.edges,partial,self.img))
        points=np.array([[309+60*i,338+60*j] for i in range(4) for j in range(4)])
        with patch('lattice.corners',return_value=points-[39,28]):
            delta=ledge_offset(self.M,self.edges,partial,self.img)
            np.testing.assert_allclose(delta,[3/60,10/60],atol=.005)
        with patch('lattice.corners',return_value=points-[39,12]):
            self.assertIsNone(ledge_offset(self.M,self.edges,partial,self.img))
