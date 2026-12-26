import unittest
import numpy as np
import cv2 as cv
from island_corners import CORNERS
from lattice import project,shift
from vision import Follow
from blueprint import boundary
from plaza import start_match

def render(edges,corner):
    name,x,y,sx,sy=corner
    H=np.eye(3)
    H[:2,:2]=[[60.8,.55],[-.55,60.8]]
    H[:2,2]=[960-sx*560,540-sy*270]-H[:2,:2]@[x-.5,y-.5]
    img=np.full((1080,1920,3),(145,92,55),np.uint8)
    for edge in edges:
        a,b=project(H,edge.reshape(2,2)-.5)
        for t in (.08,.60):
            cv.line(img,tuple(np.int32(a+(b-a)*t)),tuple(np.int32(a+(b-a)*(t+.32))),(70,184,225),4)
    return H,img

class AlignmentTests(unittest.TestCase):
    def test_shores(self):
        edges=boundary('hexia')
        for c in [('北岸',51,7,1,1),('南岸',99,124,-1,-1),
                  ('东岸',152,43,-1,-1),('西岸',16,21,1,1)]:
            with self.subTest(region=c[0]):
                H,image=render(edges,c)
                M,n,k=start_match(image,edges,c[0])
                self.assertGreaterEqual(n,10)
                probes=[c[1:3]]
                self.assertLess(np.linalg.norm(project(M,probes)-project(H,probes)),8)

    def test_corner_recovery(self):
        for planet in ('hexia','tafa'):
            edges=boundary(planet)
            for c in CORNERS:
                with self.subTest(planet=planet,region=c[0]):
                    H,image=render(edges,c)
                    M,n,kind=start_match(image,edges,c[0])
                    self.assertEqual(kind,c[0])
                    start=shift(H,[3.4,2.2])
                    tracker=Follow(image,start)
                    tracker.locked=True
                    tracker.shore_edges=edges
                    tracker.since_grid=10
                    self.assertTrue(np.allclose(tracker.step(image),start))
                    fixed=tracker.step(image)
                    probes=[c[1:3]]
                    for pose in (fixed,M):
                        self.assertLess(np.linalg.norm(project(pose,probes)-project(H,probes)),2)

    def test_wrong_corner_and_straight(self):
        e=boundary('hexia')
        _,im=render(e,CORNERS[0])
        with self.assertRaises(ValueError):start_match(im,e,'东南角')
        straight=e[(e[:,1]==7)&(e[:,3]==7)]
        _,im=render(straight,CORNERS[0])
        with self.assertRaises(ValueError):start_match(im,e,'西北角')
