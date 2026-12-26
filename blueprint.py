"""Import only terrain from PetitMaker v3 RLE. No game or account data."""
from pathlib import Path
import json
import re
import numpy as np
from lattice import project

W,H=169,140
ISLANDS={'hexia':'禾夏','tafa':'塔法'}
COLORS=['#8aaea5','#a4ea86','#ffdf71','#ffac55','#ff7f82','#d69bff','#94aaff',
        '#74bfff','#5ad8ac','#ff91c5']
WATER='#40e6ff'
MODES=('全岛分色','只看水体','只看山体','本层顶面','逐层堆山')

def load(path):
    if Path(path).suffix.lower()=='.xlsx':
        from terrain_sheet import read
        island,h,w=read(path,W,H,ISLANDS)
        h[64:92,79:100]=0
        w[64:92,79:100]=False
        return island,h,w
    if Path(path).suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
        raise ValueError('分享图请先用工坊转存 JSON。普通截图没有完整地形数据。')
    with Path(path).open('rb') as f:
        raw=f.read(8_000_001)
    if len(raw)>8_000_000:raise ValueError('图纸超过 8 MB')
    try:d=json.loads(raw.decode('utf-8-sig'))
    except (UnicodeError,ValueError,RecursionError):raise ValueError('请选择谷地工坊导出的 JSON 图纸') from None
    if not isinstance(d,dict) or d.get('format')!='petitmaker.map' or d.get('version')!=3:
        raise ValueError('目前支持 PetitMaker v3 JSON 图纸')
    island=d.get('templateId')
    if island not in tuple(ISLANDS):raise ValueError('暂时只支持禾夏、塔法')
    if not isinstance(d.get('cells'),str) or d['cells'].count(',')>=W*H:
        raise ValueError('图纸格子格式错误')
    heights=np.zeros(W*H,np.uint8)
    wet=np.zeros(W*H,bool)
    i=0
    for item in d['cells'].split(','):
        m=re.fullmatch(r'(?:(\d{1,5})\*)?(?:_|t([012]):([0-9])(?::[^*,]+)?)',item)
        if not m:raise ValueError('发现无法解析的地形或高度')
        repeat,kind,level=m.groups()
        j=i+int(repeat or 1)
        if not i<j<=W*H:raise ValueError('图纸格数超出范围')
        if kind in ('1','2') and 'P' not in item.split(':'):
            heights[i:j]=int(level)
            wet[i:j]=kind=='2'
        i=j
    if i!=W*H:raise ValueError('图纸不完整')
    heights=heights.reshape(H,W)
    wet=wet.reshape(H,W)
    heights[64:92,79:100]=0
    wet[64:92,79:100]=False
    return island,heights,wet

def boundary(island):
    runs=json.loads(Path(__file__).with_name('boundaries.json').read_text('utf8'))
    def expand(name):
        return {(x,y,x+1-d,y+d) for d,n,a,b in runs[name] for i in range(a,b)
                for x,y in [(n,i) if d else (i,n)]}
    edges=expand('hexia')
    if island=='tafa':edges=(edges-expand('remove'))|expand('add')
    return np.array(sorted(edges))

def layers(plan,mode,level):
    _,h,w=plan
    if mode=='逐层堆山':
        return [(h>=max(1,level),COLORS[max(1,level)],True)]
    groups=[]
    for n in range(len(COLORS)):
        if mode=='本层顶面' and n!=level:continue
        if n and mode!='只看水体':
            groups.append((h==n,COLORS[n],True))
    if mode!='只看山体':
        water=w&(h==level) if mode=='本层顶面' else w
        groups.append((water,WATER,mode=='只看水体'))
    return groups

def polygons(groups,M,shape,brush_radius=None):
    h,w=shape[:2]
    result=[]
    for mask,color,fill in groups:
        xy=np.argwhere(mask)[:,::-1]
        if not len(xy):continue
        centers=project(M,xy)
        xy=xy[((centers>[-.1*w,-.1*h])&(centers<[1.1*w,1.1*h])).all(axis=1)]
        if not len(xy):continue
        # Keep the flat water footprint identical in outline and fill modes.
        r=.42 if color==WATER else .44
        rx,ry=brush_radius if brush_radius is not None and color==WATER else (r,r)
        quads=project(M,xy[:,None,:]+[[-rx,-ry],[rx,-ry],[rx,ry],[-rx,ry]]).reshape(-1,4,2)
        result.extend((color,q,fill) for q in quads if np.ptp(q,axis=0).max()<h*.22)
    return result

