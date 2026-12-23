import numpy as np

def visible_edges(edges,M,w,h):
    # Template boundaries use tile corners. Projection coordinates use centres.
    xy=edges.reshape(-1,2,2)-.5
    depth=xy@M[2,:2]+M[2,2]
    front=np.sign(np.linalg.inv(M)[2]@[w/2,h/2,1.])
    valid=(depth*front>1e-7).all(axis=1)
    xy=xy[valid]
    uv=(xy@M[:2,:2].T+M[:2,2])/depth[valid,:,None]
    visible=(uv.max(axis=1)>=0).all(axis=1)&(uv.min(axis=1)<[w,h]).all(axis=1)
    return uv[visible]

def paint_outline(canvas,segments,scale=1.,offset=(0,0),width=3):
    if segments is None:return
    lines=(segments*scale+offset).reshape(-1,4).tolist()
    for color,size in [('#17343f',width+2),('#ffeb72',width)]:
        for line in lines:
            canvas.create_line(*line,fill=color,width=size,capstyle='round',tags='coast')

