"""PROTOTYPE: place every Station Marker with one search and one cost, no per-station shapes."""
from __future__ import annotations
import math, os
from collections import defaultdict
import numpy as np, shapely
from scipy.spatial import cKDTree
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
    offm=0.06,       # SHAPE=perp: per metre from the stops, after 1.5 slots
    tail=0.5,        # SHAPE=perp: per slot between a line's loose end and the marker, either way
    bent=1.0,        # SHAPE=perp: a pill crossing a line on a bend
    jog=2.5,         # SHAPE=perp: a line's sideways step left showing beside the marker
    slant=4.0,      # SHAPE=perp: a pill slanted across the station's own line
    crowd=5.0,       # SHAPE=perp: a line drawn straight on that runs into its neighbour
    lonely=10.0,     # SHAPE=perp: a station with connections that shows none
    tilt=3.0,        # SHAPE=perp: at the limit of the allowed tilt
)
for kv in filter(None, os.environ.get("PW","").split(",")):
    k,v=kv.split("="); W[k]=float(v)

STOPNEAR=float(os.environ.get('STOPNEAR','99'))
OFFCAP=float(os.environ.get('OFFCAP','99'))  # firm limit: slots beyond the nearest point of its own line

TILT=float(os.environ.get('TILT','20')); CROSS=float(os.environ.get('CROSS','4'))
XDEG=float(os.environ.get('XDEG','30'))
SHAPE=os.environ.get('SHAPE','')  # 'pill': never a circle; 'dirs': circle only where two or more routes cross the main direction

SQUARE=math.radians(float(os.environ.get('SQUARE','8')))  # SHAPE=perp: how far from square to its lines a pill may be
OFFM=float(os.environ.get('OFFM','0'))     # the same firm limit in metres; the larger one applies
CROSSN=int(os.environ.get('CROSSN','2'))   # routes that must cross the main direction before a circle is allowed
OWNLIM=float(os.environ.get('OWNLIM','110')) # metres from a route's own stop that still count
TPOW=float(os.environ.get('TPOW','0.8'))
CMAX=float(os.environ.get('CMAX','5.5'))   # largest circle, slots
HIT=float(os.environ.get('HIT','0.6'))     # share of the marker's half width a line's centre must be inside

def _one_way(graph, fe, r):
    s={sg for _,sg in graph.edges[fe].get("routes",{}).get(r,())}
    return len(s)==1 and 0 not in s

def place(graph, config, catalog, items, item_edges, drawn, gtfs_conn, make, cap_px=None):
    slot=config.standard_slot; px=config.pixel_size
    handoff=defaultdict(set)
    for i in items:
        il=getattr(i,'interline',None)
        if il and il[0]!=il[1]: handoff[il[0]].add(il[1]); handoff[il[1]].add(il[0])
    if os.environ.get('LOOPS') in ('1','2'):
        from .lanes import drop_terminal_loops
        print('  loops dropped',drop_terminal_loops(items,catalog,slot))
    if os.environ.get('SPURS')=='1':
        from .lanes import drop_spurs
        print('  spurs dropped',drop_spurs(items,slot))
    if os.environ.get('NOINTER')=='1':
        from .lanes import drop_station_interlines
        print('  interlines dropped',drop_station_interlines(items,catalog,slot))
    if os.environ.get('RAW'):
        import pickle
        pickle.dump([(i.route,i.stroke_width,i.geometry) for i in items],open(os.environ['RAW'],'wb'))
    reach=min(500.0,max(150.0,6.5*slot)); max_len=min(700.0,max(150.0,14*slot)) if slot<200 else 6*slot
    step=0.35*slot
    geoms=np.array([i.geometry for i in items],dtype=object); tree=shapely.STRtree(geoms)
    ends=defaultdict(list)
    for k,i in enumerate(items):
        for e in (0,-1): ends[i.route].append((k,e,i.geometry.coords[e]))
    out=[]; shown_=[]; seeds_=[]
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
        solo={r for r in own if SHAPE=='perp' and len(catalog.stop_route_directions(st,r))==1}
        for k in ids:
            rr=items[k].route
            if rr in two or rr in solo:
                ow=[(rr,fe) for fe in item_edges.get(id(items[k]),()) if _one_way(graph,fe,rr)]
                for x in ow[1:]: root[find(x)]=find(ow[0])
        for e_ in graph.edges:  # pieces that meet end to end without a drawn curve are one branch too
            if graph.edges[e_]['junction']:
                f1,f2=fullEdge(e_[0]),fullEdge(e_[1])
                for r in two|solo:
                    if r in graph.edges[e_].get('routes',{}) and _one_way(graph,f1,r) and _one_way(graph,f2,r): root[find((r,f1))]=find((r,f2))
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
              if it.route in two or it.route in solo:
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
        lim=max(OWNLIM if SHAPE=='perp' else 75.0,STOPNEAR*slot)
        for r in want-own:
            m=Rt==r
            if spots[r] and m.any():
                q=np.array(sorted(spots[r])); d=np.min(np.hypot(P[m][:,:1]-q[:,0],P[m][:,1:]-q[:,1]),axis=1); near_stop[m]=d<=lim
        # loose ends of wanted routes
        thick={r:max((items[k].stroke_width for k in ids if items[k].route==r),default=0) for r in want}
        cap=(max(thick.values())/2+config.spacing)*px
        want_near=sorted(r for r in want if (Rt==r).any() and d0[Rt==r].min()<=R+max_len/2)
        tipreach=min(500.0,8.5*slot)
        tips_={}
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
                tips_.setdefault(r,[]).append(xy)
                q.append(np.array(xy)+ss[:,None]*d); tq.append(np.tile(d,(len(ss),1))); gq.append(ss)
            if q: E[r]=(np.vstack(q),np.vstack(tq),np.concatenate(gq))
        partner=defaultdict(set)
        for k in ids:
            il=getattr(items[k],'interline',None)
            if il and il[0]!=il[1]: partner[il[0]].add(il[1]); partner[il[1]].add(il[0])
        # candidate spine endpoints: thinned samples of wanted lines
        cand=[]
        per=max(26,320//max(1,len(want_near))) if SHAPE=='perp' else max(10,150//max(1,len(want_near)))
        for r in want_near:
            m=(Rt==r)&(d0<=R); q=P[m]
            if r in E:
                qe=E[r][0]; q=np.vstack([q,qe[np.hypot(qe[:,0]-st.x,qe[:,1]-st.y)<=R]])
            if not len(q): continue
            key=np.round(q/(0.5*slot)).astype(int); _,u=np.unique(key,axis=0,return_index=True); q=q[np.sort(u)]
            q=q[np.argsort(np.hypot(q[:,0]-st.x,q[:,1]-st.y),kind='stable')]
            near=q[:per//2]; far=q[per//2:]; st_=max(1,math.ceil(len(far)/(per/2)))
            cand+= [near, far[::st_]]
        # a pill crosses lines where they run straight: mark samples on a bend
        bent=np.zeros(len(P),bool); jog={}
        if SHAPE=='perp':
            for r in want_near:
                m=np.flatnonzero((Rt==r)&(d0<=R)); kd=cKDTree(P[m]) if len(m) else None
                for a_,nb in zip(m,kd.query_ball_point(P[m],1.3*slot) if kd else ()):
                    bent[a_]=np.abs(T[m[nb]]@T[a_]).min()<math.cos(math.radians(14))
                jp=[]
                for a_ in m[bent[m]]:  # a sideways step: same heading on both sides
                    dd=np.hypot(*(P[m]-P[a_]).T); far_=m[(dd>2.0*slot)&(dd<3.6*slot)]
                    if len(far_)>5 and np.abs(T[far_]@T[far_[0]]).min()>math.cos(math.radians(12)): jp.append(a_)
                if jp: bent[jp]=False; jog[r]=P[jp]
        if jog:  # places that could hide a sideways step
            J=np.vstack(list(jog.values())); pool=P[np.isin(Rt,want_near)]; d_=cKDTree(J).query(pool)[0]; q=pool[d_<=2.0*slot]
            _,u=np.unique(np.round(q/(0.5*slot)).astype(int),axis=0,return_index=True); q=q[np.sort(u)]; cand.append(q[::max(1,math.ceil(len(q)/200))])
        if SHAPE=='perp' and tips_:
            tp=np.array([t for v in tips_.values() for t in v]); tp=tp[np.hypot(tp[:,0]-st.x,tp[:,1]-st.y)<=R]
            if len(tp):
                pool=np.vstack([P[np.isin(Rt,want_near)]]+[E[r][0] for r in E]); d_=np.min(np.hypot(pool[:,:1]-tp[:,0],pool[:,1:]-tp[:,1]),axis=1); q=pool[d_<=1.5*slot]
                _,u=np.unique(np.round(q/(0.5*slot)).astype(int),axis=0,return_index=True); q=q[np.sort(u)]; cand.append(q[::max(1,math.ceil(len(q)/250))])
        cand=np.vstack(cand)
        ii,jj=np.triu_indices(len(cand)); A=cand[ii];B=cand[jj]
        L=np.hypot(*(B-A).T); k=L<=max_len; A,B,L=A[k],B[k],L[k]
        # keep spines with at least one end near, then prune by off
        def seg_d(A,B,Q):
            v=B-A; ll=np.maximum((v**2).sum(1),1e-9)
            w=Q[None]-A[:,None]; t=np.clip((w*v[:,None]).sum(2)/ll[:,None],0,1)
            return np.hypot(*(np.moveaxis(w-t[...,None]*v[:,None],2,0)))
        off=seg_d(A,B,np.array([[st.x,st.y]]))[:,0]
        k=off<=min(R,nearest+max(OFFM,OFFCAP*slot)); A,B,L,off=A[k],B[k],L[k],off[k]
        far=(lambda x: x/slot*W["off"]+W["offm"]*np.maximum(x-1.5*slot,0)) if SHAPE=='perp' else (lambda x: x/slot*W["off"])
        if SHAPE=='perp': off=0.5*(off+np.hypot((A[:,0]+B[:,0])/2-st.x,(A[:,1]+B[:,1])/2-st.y))
        base=far(off)+L/slot*W["size"]
        wrong=np.zeros(len(P),bool)
        for r in solo:
            m=(Rt==r)&(Tag>=0)
            if m.any():
                here=Tag[m][d0[m].argmin()]
                # judge the side by where the road really is, before wobbles were taken out
                real=[(graph.edges[fe]['geom0'].distance(c),num.get(find((r,fe)),-1)) for k in ids if items[k].route==r
                      for fe in item_edges.get(id(items[k]),()) if _one_way(graph,fe,r) and 'geom0' in graph.edges[fe]]
                real=[x for x in real if x[1]>=0]
                if real: here=min(real)[1]
                if d0[m].min()<=d0[Rt==r].min()+slot: wrong|=m&(Tag!=here)
        if os.environ.get('DBG') and os.environ['DBG'] in st.name:
            for r in solo:
                for tg in sorted(set(Tag[Rt==r])): q_=(Rt==r)&(Tag==tg); print('  TAG',r,tg,'n',q_.sum(),'near',round(float(d0[q_].min())),'wrong',bool(wrong[q_].any()),'box',P[q_].min(0)-[st.x,st.y],P[q_].max(0)-[st.x,st.y])
        tight={}
        if SHAPE=='perp':
            for r in E:
                m=Rt!=r
                if not m.any(): continue
                for_,ix=cKDTree(P[m]).query(E[r][0]); tight[r]=(for_<0.8*slot)&(np.abs((T[m][ix]*E[r][1]).sum(1))>math.cos(math.radians(50)))
        others=sorted(set(Rt)-want); conn_q=[q for q,r in enumerate(want_near) if r not in own]
        def evaluate(dist_fn,rad,base,axis,n):
            """cost for n candidates; dist_fn(Q)->(n,len(Q)) distances to spine/centre."""
            shown=np.zeros((n,len(want_near)),bool); dev=np.full((n,len(want_near)),np.nan)
            cost=base.copy(); ext=np.zeros(n); skew=np.zeros(n); ns=np.zeros(n); touched=np.zeros((n,len(want_near)),bool)
            for q,r in enumerate(want_near):
                m=(Rt==r)&near_stop
                if not m.any(): m=Rt==r; dead=True
                else: dead=False
                D=dist_fn(P[m]); hit=(not dead)&(D<=(rad*HIT if np.isscalar(rad) else rad[:,None]-(1-HIT)*cap))
                h=hit.any(1); touched[:,q]=h
                p=W["miss_own"] if r in own else W["miss"]
                # a line that ends nearby can be drawn up to the marker
                miss=np.full(n,p)
                if r in E:
                    Q,TQ,GQ=E[r]; DQ=dist_fn(Q); hq=DQ<=(rad*HIT if np.isscalar(rad) else rad[:,None]-(1-HIT)*cap)
                    gg=np.where(hq,GQ[None],1e9); jq=gg.argmin(1); gm=gg[np.arange(n),jq]; ok=(gm<1e8)&~h
                    miss=np.where(ok,np.minimum(p,gm/slot*W["gap"]),p)
                    # not in line with the marker: the line has to bend to get there
                    near=dist_fn(Q[:1])[:,0]-(rad if np.isscalar(rad) else rad)
                    bend=~h&~ok&(near<=tipreach); miss=np.where(bend,np.minimum(p,W["bend"]+np.maximum(near,0)/slot*W["gap"]),miss)
                    ext+=ok
                    if r in tight:  # drawn straight on, it would run into its neighbour before the marker
                        cost+=np.where(ok&(tight[r][None]&(GQ[None]<gm[:,None])&(DQ>(rad if np.isscalar(rad) else rad[:,None]))).any(1),W['crowd'],0)
                    if axis is not None:
                        tt=TQ[jq]; sn=np.abs(axis[:,0]*tt[:,1]-axis[:,1]*tt[:,0]); skew+=np.where(ok,1-sn,0); ns+=ok; dev[:,q]=np.where(ok,np.arccos(np.clip(sn,0,1)),dev[:,q])
                for pr in partner.get(r,()):  # a handoff can slide along to the marker
                    mp=Rt==pr
                    if mp.any():
                        Dp=dist_fn(P[mp]); hp=(Dp<=(rad*HIT if np.isscalar(rad) else rad[:,None]-(1-HIT)*cap)).any(1)
                        miss=np.where(hp,np.minimum(miss,W["slide"]),miss)
                cost+=np.where(h,0,miss); shown[:,q]=h|(miss<p)
                if r in two and r in own:
                    tg=Tag[m]; full=(hit&(tg<0)).any(1); ut=[x for x in np.unique(tg) if x>=0]
                    if len(ut)>1:
                        nb=sum((hit&(tg==x)).any(1).astype(int) for x in ut)
                        cost+=np.where(h&~full&(nb<2),W["half"],0)
                if axis is not None:
                    dd=np.where(hit,D,1e9); j=dd.argmin(1); tt=T[m][j]
                    sn=np.abs(axis[:,0]*tt[:,1]-axis[:,1]*tt[:,0]); skew+=np.where(h,1-sn,0); ns+=h; cost+=np.where(h&bent[m][j]&(L_>1e-6),W['bent'],0) if SHAPE=='perp' else 0; dev[:,q]=np.where(h,np.arccos(np.clip(sn,0,1)),dev[:,q])
            for r in others:
                m=Rt==r; D=dist_fn(P[m]).min(1); cost+=np.where(D<=(rad if np.isscalar(rad) else rad),W["extra"],0)
            if wrong.any(): cost+=np.where(dist_fn(P[wrong]).min(1)<=rad+max(40.0,slot),W['extra']*float(os.environ.get('WRONG','6')),0)
            if axis is not None: cost+=W['empty']*np.maximum(L_/slot-touched.sum(1)-ext,0)
            if axis is not None: cost+=np.where(L_>1e-6,W["skew"]*skew/np.maximum(ns,1),0)
            if SHAPE=='perp':
                for q,r in enumerate(want_near):
                    if r in tips_:
                        dt=np.maximum(dist_fn(np.array(tips_[r]))-(rad if np.isscalar(rad) else rad[:,None]),0)/slot
                        cost+=np.where(shown[:,q],W['tail']*(np.minimum(np.maximum(dt-0.5,0),8)**TPOW).sum(1)+(W['half']*(dt>float(os.environ.get('ENDGAP','2.5'))).any(1) if len(tips_[r])==2 else 0),0)
                for r,J in jog.items():  # hide a sideways step under the marker rather than beside it
                    q=want_near.index(r); dj=dist_fn(J)-(rad if np.isscalar(rad) else rad[:,None])
                    cost+=np.where(shown[:,q]&(dj.min(1)<4*slot),W['jog']*(dj>0).mean(1),0)
            if SHAPE=='perp' and len(conn_q): cost+=np.where(shown[:,conn_q].any(1),0,W['lonely'])
            if axis is not None and SHAPE=='perp':
                # square to most of the routes it crosses, and as square as possible to those
                for q_,r in enumerate(want_near):
                    if r in own: cost+=np.where((L_>1e-6)&touched[:,q_]&(dev[:,q_]>math.radians(20))&(dev[:,q_]<math.radians(float(os.environ.get('SLANTTO','75')))),W['slant'],0)
                al=dev<=SQUARE; k_=al.sum(1); t_=(~np.isnan(dev)).sum(1)
                cost+=np.where(L_>1e-6,np.where((2*k_>=t_)&(k_>0),W['tilt']*np.where(dev<=math.radians(30),dev,0).sum(1)/np.maximum((dev<=math.radians(30)).sum(1),1)/SQUARE,40.0),0)
            return cost
        if os.environ.get('DBG') and os.environ['DBG'] in st.name:
            x0,y0,x1,y1=map(float,os.environ['PILL'].split(',')); A_=np.array([[x0,y0]]);B_=np.array([[x1,y1]]);L_=np.hypot(*(B_-A_).T)
            o_=float(LineString([A_[0],B_[0]]).distance(c)); print('DBG base',far(0.5*(np.array([o_])+math.hypot((x0+x1)/2-st.x,(y0+y1)/2-st.y)))+L_/slot,'off',o_,'nearest',nearest,'len',L_/slot,'cap/slot',cap/slot,'max_len',max_len)
            for w0 in [None]+[k_ for k_ in W if W[k_]]:
                keep=dict(W)
                if w0: W[w0]=0
                v=evaluate(lambda Q:seg_d(A_,B_,Q),cap,np.zeros(1),(B_-A_)/L_[:,None],1); W.update(keep); print('  DBG without',w0,v) if not w0 or not hasattr(place,'v0') or abs(place.v0-v[0])>.01 else None; place.v0=v[0] if not w0 else place.v0
            print('  DBG',[(r,round(float(seg_d(A_,B_,P[Rt==r]).min()/cap),2), r in E and [round(float(seg_d(A_,B_,E[r][0]).min()/cap),2)]) for r in want_near])
        # coarse-to-fine: evaluate in chunks, cheapest base first, stop when base exceeds best
        o=np.argsort(base); best=None
        for a in range(0,len(o),1500):
            q=o[a:a+1500]
            if best is not None and base[q[0]]>=best[0]: break
            A_,B_,L_=A[q],B[q],L[q]; ax=(B_-A_)/np.maximum(L_,1e-9)[:,None]
            cst=evaluate(lambda Q:seg_d(A_,B_,Q),cap,base[q],ax,len(q))
            j=int(cst.argmin())
            if best is None or cst[j]<best[0]: best=(float(cst[j]),"pill",A_[j],B_[j],cap)
        pill=best; best=(1e18,)+pill[1:] if SHAPE and SHAPE!='perp' else pill; full_c=None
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
        radii=np.sort(np.maximum(cap,Dr+(1.1-HIT)*cap),axis=1)
        for q in range(radii.shape[1]):
            rad=radii[:,q]; k=(rad<=max(rmax,cap))&(rad<=CMAX*slot)&(np.hypot(G[:,0]-st.x,G[:,1]-st.y)-rad<=nearest+max(OFFM,OFFCAP*slot))
            if not k.any(): continue
            G_,rd=G[k],rad[k]
            b=far(np.maximum(np.hypot(G_[:,0]-st.x,G_[:,1]-st.y)-rd,0))+W["circle"]*(np.minimum(1,(rd/(3*slot))**2) if SHAPE=='perp' else 1)+W["size"]*(1.5*2*(rd-cap)/slot if SHAPE=='perp' else (math.pi*(rd**2-cap**2))/(2*cap*slot))
            L_=None; cst=evaluate(lambda Q:np.hypot(Q[None,:,0]-G_[:,:1],Q[None,:,1]-G_[:,1:2]),rd,b,None,len(G_))
            j=int(cst.argmin())
            if cst[j]<best[0]: best=(float(cst[j]),"circle",G_[j],G_[j],float(rd[j]))
        if SHAPE=='square':
            circ=best if best[1]=='circle' else None
            if circ and len(cr)>=2: circ=(circ[0]-CROSS,)+circ[1:]
            best=pill if not circ or (not cr) else min(pill,circ,key=lambda z:z[0])
            if os.environ.get('SHOW'): print('   shape',st.name[:28],'cross',[str(x) for x in cr],'main %d'%math.degrees(main),best[1],'free %.1f square %.1f'%(free[0],pill[0]),'circle %.1f r %.1f'%(circ[0],circ[4]/slot) if circ else '-')
        elif SHAPE and SHAPE!='perp':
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
        nx_=None
        if SHAPE=='perp' and best[1]=='circle' and pill[0]<39 and math.dist(pill[2],pill[3])>1e-6:
            # drop one route: if nothing crosses any more, one route crosses a bundle and a pill does the job
            ar=Point(best[2]).buffer(best[4]+slot); gs=defaultdict(list)
            for k in ids:
                if items[k].route in want_near and not any(ar.contains(Point(t)) for t in tips_.get(items[k].route,())) and items[k].geometry.intersects(ar): gs[items[k].route].append(items[k].geometry.intersection(ar))
            gs={r:shapely.union_all(v) for r,v in gs.items()}; rl=sorted(gs); pr_=[(r,o) for i_,r in enumerate(rl) for o in rl[i_+1:] if gs[r].crosses(gs[o])]
            nx_=0
            while pr_:
                cn=defaultdict(int)
                for r,o in pr_: cn[r]+=1; cn[o]+=1
                x_=max(sorted(cn),key=cn.get); pr_=[z for z in pr_ if x_ not in z]; nx_+=1
            if nx_<(1 if best[4]<=2.4*slot else CROSSN): best=pill
        if SHAPE=='perp' and best[1]=='pill' and 1e-6<math.dist(best[2],best[3])<1.6*slot:
            # nothing runs past, one line from each side: a plain dot
            hit=near_stop&np.isin(Rt,want_near)&(seg_d(best[2][None],best[3][None],P)[0]<=best[4])
            rs=set(Rt[hit])|{r for r in tips_ if min(math.dist(t,z) for t in tips_[r] for z in best[2:4])<=3*slot}; m_=(best[2]+best[3])/2
            if all(r in tips_ and min(math.dist(t,m_) for t in tips_[r])<=3*slot for r in rs) and len(rs)==2: best=(best[0],'circle',m_,m_,best[4]+math.dist(best[2],best[3])/4)
        if os.environ.get('SHOW'): print('  ',st.name[:26],best[1],'r %.1f'%(best[4]/slot),'%.1f'%best[0],'cross',nx_,'pill %.1f len %.1f'%(pill[0],math.dist(pill[2],pill[3])/slot),'tips',{str(r):len(v) for r,v in tips_.items()})
        cost,kind,a,b,rad=best
        ln=math.dist(a,b)
        if kind=="circle" or ln<1e-3: poly=Point(a).buffer(rad,quad_segs=32); kind="circle"; half=rad; ang=(0,1)
        else: poly=LineString([a,b]).buffer(rad,quad_segs=32); half=ln/2+rad; ang=(-(b-a)[1],(b-a)[0])
        if SHAPE=='perp':
            # draw every line that stops short straight on to the marker
            sp=LineString([a,b]) if ln>=1e-3 else Point(a)
            for r in E:
                for k,x,xy in ends[r]:
                    if xy not in tips_.get(r,()): continue
                    g=items[k].geometry; cs=list(g.coords)
                    if math.dist(cs[x],xy)>1e-6: continue
                    back=g.interpolate(min(slot,g.length) if x==0 else max(0,g.length-slot)); v=np.array([xy[0]-back.x,xy[1]-back.y]); v/=max(np.linalg.norm(v),1e-9)
                    if poly.contains(Point(xy)): continue
                    q=LineString([xy,np.array(xy)+v*(tipreach+rad)]).intersection(poly)
                    if q.is_empty or q.length<0.5*rad:
                        # a line that stops just beside the marker takes one gentle turn into it
                        near_=sp.interpolate(sp.project(Point(xy))) if ln>=1e-3 else Point(a); w_=np.array([near_.x-xy[0],near_.y-xy[1]]); wl=np.linalg.norm(w_)
                        if wl-rad>float(os.environ.get('TURNIN','3'))*slot or wl<1e-6 or w_@v/wl<0.5: continue
                        items[k].geometry=LineString(([(near_.x,near_.y)]+cs) if x==0 else (cs+[(near_.x,near_.y)])); continue
                    m_=q.intersection(sp) if kind!='circle' else None
                    e_=(m_.x,m_.y) if m_ is not None and m_.geom_type=='Point' and not m_.is_empty else q.interpolate(0.5,normalized=True).coords[0]
                    items[k].geometry=LineString(([e_]+cs) if x==0 else (cs+[e_]))
        rts={items[k].route for k in ids if items[k].route in want and items[k].geometry.intersects(poly)}|own
        seeds_.append((st,poly,{items[k].route for k in ids if items[k].route in want and items[k].geometry.distance(poly)<=1.5*slot},cap,(st,poly,sorted(rts),kind,ang,half,cost),{items[k].route for k in ids if items[k].route in want and items[k].geometry.distance(poly)<=2.6*slot},{r:min(items[k].geometry.distance(poly) for k in ids if items[k].route==r) for r in {items[k].route for k in ids if items[k].route in want}}))
        shown_.append((st.name,poly,LineString([a,b]) if ln>=1e-3 else Point(a),rts))
        out.append(make(st,poly,sorted(rts),kind,ang,half,cost))
    if os.environ.get('BUILD') in ('1','2'):
        from .station_build import rebuild
        if os.environ['BUILD']=='2': from .station_solve import solve as rebuild
        done,log=rebuild(catalog,[(q[0],q[1],q[2],q[3],q[5],q[6]) for q in seeds_],items,slot,config.spacing,px,handoff)
        for l in log: print('   build',*l)
        out=[]
        for st_,poly_,rts_,hw_,args,_,_ in seeds_:
            if st_.name not in done: out.append(make(*args)); continue
            mk,kind,rt,sp,rad=done[st_.name]
            if sp.length>1e-6: u=np.array(sp.coords[-1])-np.array(sp.coords[0]); ag=(-u[1],u[0]); hf=sp.length/2+rad
            else: ag=(0,1); hf=rad
            out.append(make(st_,mk,sorted(set(rt)|(set(st_.station_routes)&drawn)),kind,ag,hf,0.0))
        return out
    if os.environ.get('TUCK')=='1':
        from .lanes import tuck_crossings
        print('  tucked',tuck_crossings(items,shown_,slot))
    return out
