"""PROTOTYPE: place every Station Marker with one search and one cost, no per-station shapes."""
from __future__ import annotations
import math, os
from collections import defaultdict
import numpy as np, shapely
from shapely.geometry import LineString, Point
from .graph import fullEdge

W = dict(
    miss=7.0,        # slots of extra marker one connection is worth
    miss_own=60.0,   # the station's own routes: effectively required
    half=8.0,        # touching only one direction of a two-way route
    extra=8.0,       # covering a route that does not stop here
    gap=1.0,         # per slot a line that ends nearby must be extended
    slide=0.5,
    bend=4.0,        # a line that must bend to reach the marker
    off=0.5,         # per slot from the stops
    empty=1.0,       # per slot of pill length with no line in it
    size=1.0,        # per slot of pill length (circles: same area)
    skew=4.0,        # mean 1-|sin| between marker axis and lines (0..1)
    circle=1.0,      # small preference for pills
    prior=0.0,
)
for kv in filter(None, os.environ.get("PW","").split(",")):
    k,v=kv.split("="); W[k]=float(v)

STOPNEAR=float(os.environ.get('STOPNEAR','99'))
OFFCAP=float(os.environ.get('OFFCAP','99'))  # firm limit: slots beyond the nearest point of its own line

TILT=float(os.environ.get('TILT','20')); CROSS=float(os.environ.get('CROSS','4'))
XDEG=float(os.environ.get('XDEG','30'))
SHAPE=os.environ.get('SHAPE','')  # 'pill': never a circle; 'dirs': circle only where two or more routes cross the main direction

def _one_way(graph, fe, r):
    s={sg for _,sg in graph.edges[fe].get("routes",{}).get(r,())}
    return len(s)==1 and 0 not in s

def place(graph, config, catalog, items, item_edges, drawn, gtfs_conn, make, cap_px=None):
    slot=config.standard_slot; px=config.pixel_size
    if os.environ.get('LOOPS')=='1':
        from .lanes import drop_terminal_loops
        print('  loops dropped',drop_terminal_loops(items,catalog,slot))
    reach=min(500.0,max(150.0,6.5*slot)); max_len=min(700.0,max(150.0,14*slot)) if slot<200 else 6*slot
    step=0.35*slot
    geoms=np.array([i.geometry for i in items],dtype=object); tree=shapely.STRtree(geoms)
    ends=defaultdict(list)
    for k,i in enumerate(items):
        for e in (0,-1): ends[i.route].append((k,e,i.geometry.coords[e]))
    out=[]
    for st in catalog.stations:
        own=set(st.station_routes)&drawn
        if not own: continue
        conn=gtfs_conn[st.name]=catalog.connecting_routes_for(st,max_dist=250.0)&drawn
        want=own|conn; c=Point(st.x,st.y)
        nearest=min((items[k].geometry.distance(c) for k in range(len(items)) if items[k].route in own),default=1e9)
        if nearest>max(500.0,6.5*slot): continue
        R=nearest+reach
        ids=[k for k in tree.query(c.buffer(R+max_len))]
        root={}
        def find(x):
            while root.setdefault(x,x)!=x: x=root[x]
            return x
        two={r for r in own|conn if len(catalog.stop_route_directions(st,r))>1}
        for k in ids:
            rr=items[k].route
            if rr in two:
                ow=[(rr,fe) for fe in item_edges.get(id(items[k]),()) if _one_way(graph,fe,rr)]
                for x in ow[1:]: root[find(x)]=find(ow[0])
        num={}
        # sample every nearby line: position, direction, route, side tag
        cap0=3*slot
        P=[];T=[];Rt=[];Tag=[]
        for k in ids:
            it=items[k]; full_g=it.geometry; box=c.buffer(R+cap0)
            for g in getattr(full_g.intersection(box),'geoms',[full_g.intersection(box)]):
              if g.geom_type!='LineString' or g.length<1e-6: continue
              n=max(1,math.ceil(g.length/step))
              s=np.linspace(0,g.length,n+1); pts=shapely.get_coordinates(shapely.line_interpolate_point(g,s))
              t=np.gradient(pts,axis=0) if len(pts)>1 else np.zeros_like(pts)
              t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
              tag=-1
              if it.route in two:
                  ow=[fe for fe in item_edges.get(id(it),()) if _one_way(graph,fe,it.route)]
                  if ow: # heading in travel direction bins the two branches apart
                      tag=num.setdefault(find((it.route,ow[0])),len(num))
              P.append(pts);T.append(t);Rt+= [it.route]*len(pts);Tag+=[tag]*len(pts)
        P=np.vstack(P);T=np.vstack(T);Rt=np.array(Rt);Tag=np.array(Tag)
        d0=np.hypot(P[:,0]-st.x,P[:,1]-st.y)
        # a connection only counts where the line is drawn near that route's own stop
        ids_=catalog.connecting_stop_ids_for(st); near_stop=np.ones(len(P),bool)
        spots=defaultdict(set)
        for ents in list(catalog._stop_ids_by_key.values())+[()]:
            for sid,x,y,rs in ents:
                if sid in ids_:
                    for r in rs: spots[r].add((x,y))
        lim=max(75.0,STOPNEAR*slot)
        for r in want-own:
            m=Rt==r
            if spots[r] and m.any():
                q=np.array(sorted(spots[r])); d=np.min(np.hypot(P[m][:,:1]-q[:,0],P[m][:,1:]-q[:,1]),axis=1); near_stop[m]=d<=lim
        # loose ends of wanted routes
        thick={r:max((items[k].stroke_width for k in ids if items[k].route==r),default=0) for r in want}
        cap=(max(thick.values())/2+config.spacing)*px
        want_near=sorted(r for r in want if (Rt==r).any() and d0[Rt==r].min()<=R+max_len/2)
        tipreach=min(500.0,8.5*slot)
        E={}   # straight extensions of lines that end near the station: (points, dirs, gap)
        for r in want_near:
            q=[];tq=[];gq=[]
            for k,x,xy in ends[r]:
                if math.hypot(xy[0]-st.x,xy[1]-st.y)>R+max_len: continue
                pt=Point(xy)
                if any(k2!=k and items[k2].geometry.distance(pt)<=0.1*slot for k2 in ids): continue
                g=items[k].geometry; back=g.interpolate(min(slot,g.length) if x==0 else max(0,g.length-slot))
                d=np.array([xy[0]-back.x,xy[1]-back.y]); d/=max(np.linalg.norm(d),1e-9)
                ss=np.arange(step,tipreach+step,step)
                q.append(np.array(xy)+ss[:,None]*d); tq.append(np.tile(d,(len(ss),1))); gq.append(ss)
            if q: E[r]=(np.vstack(q),np.vstack(tq),np.concatenate(gq))
        partner=defaultdict(set)
        for k in ids:
            il=getattr(items[k],'interline',None)
            if il and il[0]!=il[1]: partner[il[0]].add(il[1]); partner[il[1]].add(il[0])
        # candidate spine endpoints: thinned samples of wanted lines
        cand=[]
        per=max(10,150//max(1,len(want_near)))
        for r in want_near:
            m=(Rt==r)&(d0<=R); q=P[m]
            if r in E:
                qe=E[r][0]; q=np.vstack([q,qe[np.hypot(qe[:,0]-st.x,qe[:,1]-st.y)<=R]])
            if not len(q): continue
            key=np.round(q/(0.5*slot)).astype(int); _,u=np.unique(key,axis=0,return_index=True); q=q[np.sort(u)]
            q=q[np.argsort(np.hypot(q[:,0]-st.x,q[:,1]-st.y),kind='stable')]
            near=q[:per//2]; far=q[per//2:]; st_=max(1,math.ceil(len(far)/(per/2)))
            cand+= [near, far[::st_]]
        cand=np.vstack(cand)
        ii,jj=np.triu_indices(len(cand)); A=cand[ii];B=cand[jj]
        L=np.hypot(*(B-A).T); k=L<=max_len; A,B,L=A[k],B[k],L[k]
        # keep spines with at least one end near, then prune by off
        def seg_d(A,B,Q):
            v=B-A; ll=np.maximum((v**2).sum(1),1e-9)
            w=Q[None]-A[:,None]; t=np.clip((w*v[:,None]).sum(2)/ll[:,None],0,1)
            return np.hypot(*(np.moveaxis(w-t[...,None]*v[:,None],2,0)))
        off=seg_d(A,B,np.array([[st.x,st.y]]))[:,0]
        k=off<=min(R,nearest+OFFCAP*slot); A,B,L,off=A[k],B[k],L[k],off[k]
        base=off/slot*W["off"]+L/slot*W["size"]
        others=sorted(set(Rt)-want)
        def evaluate(dist_fn,rad,base,axis,n):
            """cost for n candidates; dist_fn(Q)->(n,len(Q)) distances to spine/centre."""
            cost=base.copy(); ext=np.zeros(n); skew=np.zeros(n); ns=np.zeros(n); touched=np.zeros((n,len(want_near)),bool)
            for q,r in enumerate(want_near):
                m=(Rt==r)&near_stop
                if not m.any(): m=Rt==r; dead=True
                else: dead=False
                D=dist_fn(P[m]); hit=(not dead)&(D<=(rad*0.6 if np.isscalar(rad) else rad[:,None]-0.4*cap))
                h=hit.any(1); touched[:,q]=h
                p=W["miss_own"] if r in own else W["miss"]
                # a line that ends nearby can be drawn up to the marker
                miss=np.full(n,p)
                if r in E:
                    Q,TQ,GQ=E[r]; DQ=dist_fn(Q); hq=DQ<=(rad*0.6 if np.isscalar(rad) else rad[:,None]-0.4*cap)
                    gg=np.where(hq,GQ[None],1e9); jq=gg.argmin(1); gm=gg[np.arange(n),jq]; ok=(gm<1e8)&~h
                    miss=np.where(ok,np.minimum(p,gm/slot*W["gap"]),p)
                    # not in line with the marker: the line has to bend to get there
                    near=dist_fn(Q[:1])[:,0]-(rad if np.isscalar(rad) else rad)
                    bend=~h&~ok&(near<=tipreach); miss=np.where(bend,np.minimum(p,W["bend"]+np.maximum(near,0)/slot*W["gap"]),miss)
                    ext+=ok
                    if axis is not None:
                        tt=TQ[jq]; sn=np.abs(axis[:,0]*tt[:,1]-axis[:,1]*tt[:,0]); skew+=np.where(ok,1-sn,0); ns+=ok
                for pr in partner.get(r,()):  # a handoff can slide along to the marker
                    mp=Rt==pr
                    if mp.any():
                        Dp=dist_fn(P[mp]); hp=(Dp<=(rad*0.6 if np.isscalar(rad) else rad[:,None]-0.4*cap)).any(1)
                        miss=np.where(hp,np.minimum(miss,W["slide"]),miss)
                cost+=np.where(h,0,miss)
                if r in two and r in own:
                    tg=Tag[m]; full=(hit&(tg<0)).any(1); ut=[x for x in np.unique(tg) if x>=0]
                    if len(ut)>1:
                        nb=sum((hit&(tg==x)).any(1).astype(int) for x in ut)
                        cost+=np.where(h&~full&(nb<2),W["half"],0)
                if axis is not None:
                    dd=np.where(hit,D,1e9); j=dd.argmin(1); tt=T[m][j]
                    sn=np.abs(axis[:,0]*tt[:,1]-axis[:,1]*tt[:,0]); skew+=np.where(h,1-sn,0); ns+=h
            for r in others:
                m=Rt==r; D=dist_fn(P[m]).min(1); cost+=np.where(D<=(rad if np.isscalar(rad) else rad),W["extra"],0)
            if axis is not None: cost+=W['empty']*np.maximum(L_/slot-touched.sum(1)-ext,0)
            if axis is not None: cost+=np.where(L_>1e-6,W["skew"]*skew/np.maximum(ns,1),0)
            return cost
        # coarse-to-fine: evaluate in chunks, cheapest base first, stop when base exceeds best
        o=np.argsort(base); best=None
        for a in range(0,len(o),1500):
            q=o[a:a+1500]
            if best is not None and base[q[0]]>=best[0]: break
            A_,B_,L_=A[q],B[q],L[q]; ax=(B_-A_)/np.maximum(L_,1e-9)[:,None]
            cst=evaluate(lambda Q:seg_d(A_,B_,Q),cap,base[q],ax,len(q))
            j=int(cst.argmin())
            if best is None or cst[j]<best[0]: best=(float(cst[j]),"pill",A_[j],B_[j],cap)
        pill=best; best=(1e18,)+pill[1:] if SHAPE else pill; full_c=None
        if SHAPE=='square':
            # main direction: the axis the fewest routes cross, on the lines around the cheapest pill
            wm=np.isin(Rt,want_near)&near_stop
            q=seg_d(pill[2][None],pill[3][None],P[wm])[0]<=pill[4]+2*slot
            an=np.arctan2(T[wm][q][:,1],T[wm][q][:,0])%math.pi; rq=Rt[wm][q]
            def crossing(ax_):
                o_=np.abs((an-ax_+math.pi/2)%math.pi-math.pi/2)>math.radians(XDEG)
                return sorted(r for r in set(rq) if (o_&(rq==r)).sum()>=4)
            def fit(ax_): return np.abs(np.cos(an-ax_)).sum()
            dirs=[0.5*math.atan2(np.sin(2*an[rq==r]).mean(),np.cos(2*an[rq==r]).mean())%math.pi for r in sorted(set(rq))]
            main=max(dirs,key=lambda x:(-len(crossing(x)),fit(x))) if len(an) else 0.0
            cr=crossing(main) if len(an) else []
            v=(B-A)/np.maximum(L,1e-9)[:,None]
            sq=(L<0.5*slot)|(np.abs(v[:,0]*math.cos(main)+v[:,1]*math.sin(main))<=math.sin(math.radians(TILT)))
            As,Bs,Ls,bs=A[sq],B[sq],L[sq],base[sq]; o=np.argsort(bs); sp=None
            for a in range(0,len(o),1500):
                q=o[a:a+1500]
                if sp is not None and bs[q[0]]>=sp[0]: break
                A_,B_,L_=As[q],Bs[q],Ls[q]; ax=(B_-A_)/np.maximum(L_,1e-9)[:,None]
                cst=evaluate(lambda Q:seg_d(A_,B_,Q),cap,bs[q],ax,len(q)); j=int(cst.argmin())
                if sp is None or cst[j]<sp[0]: sp=(float(cst[j]),"pill",A_[j],B_[j],cap)
            free=pill; pill=sp or pill
        # circles: any centre, radius just large enough for a prefix of nearest routes
        xs=np.arange(-reach,reach+1,max(0.5*slot,reach/12)); G=np.array([(st.x+x,st.y+y) for x in xs for y in xs if math.hypot(x,y)<=reach])
        G=np.vstack([G,cand]) if len(cand) else G
        Dr=np.array([np.min(np.hypot(P[Rt==r][:,0][None]-G[:,:1],P[Rt==r][:,1][None]-G[:,1:2]),axis=1) for r in want_near]).T
        rmax=(cap_px*px) if cap_px else 6*slot
        radii=np.sort(np.maximum(cap,Dr+0.5*cap),axis=1)
        for q in range(radii.shape[1]):
            rad=radii[:,q]; k=(rad<=max(rmax,cap))&(rad<=5.5*slot)&(np.hypot(G[:,0]-st.x,G[:,1]-st.y)-rad<=nearest+OFFCAP*slot)
            if not k.any(): continue
            G_,rd=G[k],rad[k]
            b=np.maximum(np.hypot(G_[:,0]-st.x,G_[:,1]-st.y)-rd,0)/slot*W["off"]+W["circle"]+W["size"]*(math.pi*(rd**2-cap**2))/(2*cap*slot)
            L_=None; cst=evaluate(lambda Q:np.hypot(Q[None,:,0]-G_[:,:1],Q[None,:,1]-G_[:,1:2]),rd,b,None,len(G_))
            j=int(cst.argmin())
            if cst[j]<best[0]: best=(float(cst[j]),"circle",G_[j],G_[j],float(rd[j]))
        if SHAPE=='square':
            circ=best if best[1]=='circle' else None
            if circ and len(cr)>=2: circ=(circ[0]-CROSS,)+circ[1:]
            best=pill if not circ or (not cr) else min(pill,circ,key=lambda z:z[0])
            if os.environ.get('SHOW'): print('   shape',st.name[:28],'cross',[str(x) for x in cr],'main %d'%math.degrees(main),best[1],'free %.1f square %.1f'%(free[0],pill[0]),'circle %.1f r %.1f'%(circ[0],circ[4]/slot) if circ else '-')
        elif SHAPE:
            circ=best if best[1]=='circle' else None
            # how many routes cross the main direction, counted on the lines around the best pill
            wm=np.isin(Rt,want_near)&near_stop
            dn=seg_d(pill[2][None],pill[3][None],P[wm])[0]; q=dn<=pill[4]+2*slot
            an=np.arctan2(T[wm][q][:,1],T[wm][q][:,0])%math.pi; rq=Rt[wm][q]
            def crossing(ax_):
                o_=np.abs((an-ax_+math.pi/2)%math.pi-math.pi/2)>math.radians(50)
                return sorted(r for r in set(rq) if (o_&(rq==r)).sum()>=4)
            cr=min((crossing(x) for x in np.linspace(0,math.pi,36,endpoint=False)),key=len) if len(an) else []
            def reached(z):
                D=seg_d(z[2][None],z[3][None],P)[0]; hit=near_stop&(D<=z[4]-0.4*cap)
                return {r for r in want_near if hit[Rt==r].any()}
            loses=bool(circ) and bool(reached(pill)-reached(circ))
            if SHAPE=='pill' or loses or not circ or len(cr)==0: best=pill
            elif len(cr)==1: best=min(pill,circ,key=lambda z:z[0])
            else: best=circ
            if os.environ.get('SHOW'): print('   shape',st.name[:28],'cross',cr,best[1],'pill %.1f'%pill[0],'circle %.1f'%circ[0] if circ else '-')
        cost,kind,a,b,rad=best
        ln=math.dist(a,b)
        if kind=="circle" or ln<1e-3: poly=Point(a).buffer(rad,quad_segs=32); kind="circle"; half=rad; ang=(0,1)
        else: poly=LineString([a,b]).buffer(rad,quad_segs=32); half=ln/2+rad; ang=(-(b-a)[1],(b-a)[0])
        rts={items[k].route for k in ids if items[k].route in want and items[k].geometry.intersects(poly)}|own
        out.append(make(st,poly,sorted(rts),kind,ang,half,cost))
    return out
