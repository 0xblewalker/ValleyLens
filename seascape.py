"""Original vector artwork for the ValleyLens coast."""
from PIL import Image,ImageDraw,ImageColor
from math import sin,cos,pi
from random import Random
import numpy as np

S=4
def rgb(color):return np.array(ImageColor.getrgb(color),float)
def tint(color,to,t):
    return tuple(np.uint8(rgb(color)*(1-t)+rgb(to)*t))

class Pen:
    def __init__(self,img):self.d=ImageDraw.Draw(img)
    def poly(self,points,c):
        self.d.polygon([(x*S,y*S) for x,y in points],fill=c)
    def line(self,points,c,width=1):
        self.d.line([(x*S,y*S) for x,y in points],fill=c,width=round(width*S),joint='curve')
    def dot(self,x,y,r,c):
        self.d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
    def box(self,x,y,w,h,r,c):
        self.d.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius=r*S,fill=c)
    def star(self,x,y,r,c):
        self.poly([(x+cos(i*pi/4)*r*(.26 if i%2 else .8),
                    y+sin(i*pi/4)*r*(.26 if i%2 else 1.2)) for i in range(8)],c)

def panorama():
    w,h=944,123
    rng=Random(573)
    y,x=np.ogrid[:h,:w]
    sun=np.exp(-((x-534)/198)**2-((y-73)/64)**2)
    field=np.exp(-((x-526)/330)**2)
    sky=rgb('#102638')+(rgb('#438ba1')-rgb('#102638'))*field[...,None]
    sky=sky+(rgb('#ff9679')-sky)*np.clip(sun*1.25,0,1)[...,None]
    glow=np.exp(-((x-534)/83)**2-((y-72)/46)**2)
    sky=sky+(rgb('#ffdc93')-sky)*glow[...,None]
    im=Image.fromarray(np.uint8(sky)).resize((w*S,h*S),Image.Resampling.BICUBIC)
    p=Pen(im)
    for _ in range(140):
        a=rng.uniform(0,w)
        b=rng.uniform(1,64)
        if abs(a-535)>160 or b<12:p.dot(a,b,rng.uniform(.2,.9),rng.choice(['#fff4cf','#78bac5','#accfd5']))
    for a,b,r in [(235,22,3),(259,54,4),(26,15,2),(306,14,2),(650,12,2.7),(761,30,3),(899,14,3)]:
        p.star(a,b,r,'#ffe4a2')
    for radius,col in [(30,'#ffd68f'),(26,'#ffdf9b'),(22,'#fff1bc')]:p.dot(534,69,radius,col)
    for a,b,l,c in [(416,28,65,'#ffb793'),(558,40,79,'#ffc792'),(328,44,70,'#739eb0'),
                    (487,54,30,'#ffdb99'),(640,30,34,'#ffba98'),(446,43,33,'#ffcca0')]:
        p.poly([(a,b),(a+l*.3,b-1.6),(a+l*.48,b-1.6),(a+l*.56,b-3),
                (a+l*.68,b-2.9),(a+l*.77,b-1),(a+l,b)],c)
        p.line([(a+l*.37,b+2),(a+l*.83,b+2)],c,.6)
    for a,b,r in [(589,25,6),(604,19,4),(617,25,3),(468,34,4)]:
        p.line([(a-r,b-r*.3),(a-r*.38,b-r*.28),(a,b+r*.2),(a+r*.35,b-r*.47),(a+r,b-r*.76)],'#394f67',1.2)
    def ridge(points,c):
        path=[]
        for (a,b),(u,v) in zip(points,points[1:]):
            for i in range(a,u,2):
                path.append((i,b+(v-b)*(i-a)/(u-a)+rng.uniform(-1.1,1.1)))
        p.poly(path+[(points[-1][0],85),(points[0][0],85)],c)
    ridge([(290,60),(358,47),(382,55),(427,36),(462,57),(483,55),(521,76),(555,78),(588,63),(601,66),(637,41),(690,66),(746,60)],'#ba8585')
    p.poly([(400,48),(427,36),(442,45),(427,40),(424,45),(420,42)],'#ffd199')
    ridge([(150,50),(238,66),(320,30),(364,50),(389,47),(422,59),(438,57),(474,73),(490,78),(562,80),(606,66),(624,69),(668,53),(704,64),(797,38)],'#526d87')
    p.poly([(277,49),(320,30),(352,45),(322,36),(329,44),(315,37),(301,44),(304,40)],'#95b3bc')
    ridge([(0,51),(122,59),(215,45),(248,57),(275,49),(310,57),(351,50),(394,70),(431,77),(580,81),(643,73),(668,66),(738,45),(880,25),(944,44)],'#26546b')
    for j in range(78,h):
        p.line([(0,j),(w,j)],tint('#4aa2ae','#123949',(j-78)/45),2)
        r=(46-(j-78)*.58)*(.62+.48*rng.random())
        p.line([(534-r,j),(534+r,j)],tint('#ffc58c','#356477',(j-78)/45),1.3)
    for _ in range(300):
        a=rng.randrange(210,840)
        b=rng.uniform(78,122)
        c=rng.choice(['#ffea9f','#ffae7a','#ffdfac']) if abs(a-534)<22 else rng.choice(['#69b4ba','#266276','#529195'])
        p.line([(a,b),(a+rng.uniform(2,22),b)],c,rng.uniform(.45,1.2))
    def pine(a,b,r,c):
        p.line([(a,b-r),(a,b)],c,max(1,r*.06))
        for f in (.2,.34,.49,.64,.78,.9):
            half=r*(.036+f*.21)
            p.poly([(a-half,b-r+f*r),(a,b-r+f*r-r*.33),(a+half,b-r+f*r),(a,b-r+f*r-r*.06)],c)
    for a,b,r in [(236,83,37),(256,83,27),(286,85,23),(323,89,19),(692,87,15),(757,84,34),(774,84,25),(813,83,42)]:
        pine(a,b,r,'#163f54')
    p.poly([(0,30),(166,52),(203,62),(239,70),(279,76),(325,81),(356,90),(0,90)],'#163f54')
    p.poly([(631,95),(652,87),(669,88),(679,78),(701,77),(720,70),(777,73),(820,53),(944,40),(944,102)],'#163c4b')
    # Lighthouse, balcony, lamp and adjoining keeper's cottage.
    p.poly([(709,30),(581,42),(699,24)],'#f8d995')
    p.poly([(699,78),(705,35),(717,35),(723,78)],'#fff2cb')
    p.poly([(715,35),(717,35),(723,78),(715,78)],'#d5ac97')
    for j in (43,61):
        offset=(j-35)*.14
        p.poly([(705-offset,j),(717+offset,j),(718.3+offset,j+9),(703.7-offset,j+9)],'#e76348')
    p.box(700,34,22,3,1,'#243747')
    p.box(704,24,14,10,1,'#203e52')
    p.box(706,25,10,8,1,'#ffb84c')
    p.dot(710,29,3.2,'#fff7b9')
    p.poly([(701,24),(711,16),(721,24)],'#ec6445')
    p.line([(711,17),(711,11)],'#1e3e50',1.5)
    p.dot(711,11,1.7,'#ffda84')
    for j in (39,54,70):p.box(709,j,3,4,1,'#213d4a')
    p.box(725,65,17,9,0,'#fff1ce')
    p.poly([(722,66),(730,58),(742,58),(748,66)],'#ef7654')
    p.box(729,68,4,5,0,'#2d4554')
    p.poly([(650,100),(682,80),(706,76),(713,80),(737,71),(793,73),(917,24),(945,34),(945,123),(742,123)],'#112f40')
    for a,b,r in [(57,82,42),(205,96,38),(228,102,26),(272,110,49),(292,106,30),(304,115,36),(321,114,24),(345,118,23),
                  (755,109,29),(779,111,47),(796,113,31),(831,112,60),(889,90,35),(925,108,65),(939,97,74)]:
        pine(a,b,r,'#0e293a')
    p.poly([(0,77),(130,74),(235,85),(283,98),(319,104),(344,113),(395,123),(0,123)],'#0e293a')
    # A tiny sloop with a coral pennant.
    p.line([(450,71),(450,100)],'#173949',1.3)
    p.poly([(448,73),(448,96),(431,96)],'#fff3cf')
    p.poly([(452,79),(452,95),(462,95)],'#ffa06c')
    p.poly([(450,71),(450,75),(440,72)],'#ff6251')
    p.poly([(428,98),(465,98),(457,104),(436,104)],'#183849')
    p.line([(419,105),(469,105)],'#89d6d1',1.4)
    field=np.asarray(im,dtype=np.float32)
    x=np.arange(w*S,dtype=np.float32)[None,:]/S
    shade=np.maximum(np.clip((312-x)/125,0,1),np.clip((x-756)/89,0,1))*.85
    field*=1-shade[...,None]
    field+=rgb('#102535')*shade[...,None]
    field+=np.random.default_rng(7).standard_normal((h*S,w*S,1),dtype=np.float32)*3
    return Image.fromarray(np.uint8(np.clip(field,0,255))).resize((w,h),Image.Resampling.LANCZOS)

