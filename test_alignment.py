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

    def test_shadowed_flower_without_rectangle(self):
        from coordinates import flower_candidate
        from plaza import flower_plane
        from unittest.mock import patch
        # Green paving at hue 70 is common in shade. The mosaic sits
        # slightly below the grid centre, and the plaza is above ground.
        image=np.full((1080,1920,3),(70,105,110),np.uint8)
        cv.circle(image,(960,551),144,(20,130,145),-1)
        image=cv.cvtColor(image,cv.COLOR_HSV2BGR)
        P=np.array([[63.,0,991.5],[0,63.,571.5],[0,0,1]])
        grid=P,36
        point=flower_candidate(image,grid)
        np.testing.assert_allclose(point,[960,551],atol=1)
        pts=project(P,np.indices((6,6)).reshape(2,-1).T-3.)
        with patch('lattice.corners',return_value=pts):
            M=flower_plane(image,grid,point)
        np.testing.assert_allclose(project(M,[[89,81]]),[[960,546]],atol=1)
        self.assertIsNone(flower_candidate(np.zeros_like(image),grid))

    def test_plaza_async_and_motion(self):
        from concurrent.futures import Future
        from unittest.mock import Mock
        H,img=render(boundary('hexia'),('center',80,76,1,1))
        t=Follow(img,H)
        t.plaza_pool=Mock()
        stale=Future()
        stale.set_running_or_notify_cancel()
        jobs=[Future(),Future()]
        t.plaza_pool.submit.side_effect=[stale,*jobs]
        self.assertIs(t.plaza_fix(img,H)[0],H)
        self.assertIs(t.plaza_fix(img,H)[0],H)
        t.clear_pending()
        stale.set_result((shift(H,[4,4]),81))
        for job in jobs:
            self.assertIs(t.plaza_fix(img,H)[0],H)
            job.set_result((H,81))
            self.assertIs(t.plaza_fix(img,H)[0],H)
        self.assertEqual(t.shore_status,'友邻中心已锁定')
        self.assertIs(t.plaza_fix(img,H)[0],H)
        self.assertEqual(t.plaza_pool.submit.call_count,3)

    def test_plaza_grid_does_not_shift_ground(self):
        from unittest.mock import patch
        from lattice import locked_grid
        img=np.zeros((720,1280,3),np.uint8)
        H=np.array([[60.,0.,640-89*60],[0.,60.,360-81*60],[0.,0.,1.]])
        xy=np.indices((6,6)).reshape(2,-1).T+[86.5,78.6]
        with patch('lattice.corners',return_value=project(H,xy)):
            self.assertIsNone(locked_grid(img,H))

    def test_close_plaza_zoom(self):
        from plaza import flower_plane
        from unittest.mock import patch
        for h in (720,1080):
            s=h/1080
            image=np.zeros((h,round(1920*s),3),np.uint8)
            for pitch in (63,79,95):
                P=np.array([[pitch,0,960+pitch/2],[0,pitch,540+pitch/2],[0,0,1.]])
                P[:2]*=s
                pts=project(P,np.indices((6,6)).reshape(2,-1).T-3.)
                with patch('lattice.corners',return_value=pts):
                    M=flower_plane(image,(P,36),np.array([960,540+.17*pitch])*s)
                if pitch==95:
                    self.assertIsNone(M)
                    continue
                center,east=project(M,[[89,81],[90,81]])/s
                self.assertLess(abs(center[0]-960),1)
                self.assertAlmostEqual(np.linalg.norm(east-center),pitch/(1+pitch/1975),delta=.6)
