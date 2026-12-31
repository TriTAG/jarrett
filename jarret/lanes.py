"""PROTOTYPE: drop terminal loops that carry no information, and bring every line into its marker in its own lane."""
from __future__ import annotations
import math, os
from collections import defaultdict
from dataclasses import replace
import networkx as nx, numpy as np, shapely
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, substring, unary_union
from shapely.strtree import STRtree


def drop_terminal_loops(items, catalog, slot, max_len=700.0, reach=300.0):
    """Remove balloon loops at a station: they hang off a route at one point and only turn the vehicle."""
    by=defaultdict(list)
    for i in items: by[i.route].append(i)
    drop=set(); hurt=set(); keepers=[]; log=[]
    def through(r,at,want,c,loopy):
        # the marker can sit at the loop's gate only where another stopping route runs past it
        for o in want-{r}:
            its=[i.geometry for i in by.get(o,())]
            if min((x.distance(at) for x in its),default=1e9)>4*slot: continue
            tips=[Point(x.coords[e]) for x in its for e in (0,-1)]
            loose=[t for k,t in enumerate(tips) if t.distance(c)<reach and not any(j!=k//2 and x.distance(t)<=0.12*slot for j,x in enumerate(its))]
            if not loose and o not in loopy: return True
        return False
    for st in catalog.stations:
        c=Point(st.x,st.y); want=set(st.station_routes)|catalog.connecting_routes_for(st,max_dist=250.0)
        cands=[]
        for r in sorted(want):
            loc=[i for i in by.get(r,()) if i.geometry.distance(c)<reach]
            g=nx.MultiGraph(); nodes=[]
            def node(p):
                for k,q in enumerate(nodes):
                    if math.dist(p,q)<=0.12*slot: return k
                nodes.append(p); return len(nodes)-1
            tips=[p for i in loc for p in (i.geometry.coords[0],i.geometry.coords[-1])]
            for i in loc:  # a branch can leave part way along a curve: split it there
                gg=i.geometry; at=sorted({0.0,gg.length}|{x for p in tips if gg.distance(Point(p))<=0.12*slot for x in [gg.project(Point(p))] if 0.15*slot<x<gg.length-0.15*slot})
                for x,y in zip(at,at[1:]):
                    q=substring(gg,x,y); g.add_edge(node(q.coords[0]),node(q.coords[-1]),item=(i,q))
            if not g.number_of_edges(): continue
            sg=nx.Graph(g); br=set(map(frozenset,nx.bridges(sg))) if sg.number_of_edges() else set()
            h=nx.MultiGraph(); 
            for u,v,k,d in g.edges(keys=True,data=True):
                if frozenset((u,v)) not in br or g.number_of_edges(u,v)>1 or u==v: h.add_edge(u,v,item=d['item'])
            for comp in nx.connected_components(h):
                its=[d['item'] for _,_,d in h.subgraph(comp).edges(data=True)]
                gate=[n for n in comp if g.degree(n)>h.degree(n)]
                ln=sum(q.length for _,q in its)
                if len(gate)==1 and 2*slot<ln<=max_len and all(q.hausdorff_distance(c)<=reach for _,q in its):
                    cands.append((r,Point(nodes[gate[0]]),its,[d['item'] for _,_,d in g.edges(data=True)],round(ln)))
        loopy={x[0] for x in cands}
        for r,at,its,every,ln in cands:
            if os.environ.get('LOOPS')=='2' and not through(r,at,want,c,loopy): continue
            drop|={(id(i),q.wkb) for i,q in its}; hurt|={id(i) for i,_ in its}
            keepers+=every; log.append((st.name,r,ln))
    items[:]=[i for i in items if id(i) not in hurt]
    seen=set()
    for i,q in keepers:
        k=(id(i),q.wkb)
        if id(i) in hurt and k not in drop and k not in seen: seen.add(k); items.append(replace(i,geometry=q))
    return log


def drop_spurs(items, slot, max_slots=4.0):
    """Remove short dead ends that hang off a route whose line carries on both ways."""
    by=defaultdict(list); log=[]
    for i in items: by[i.route].append(i)
    drop=set()
    for r,its in by.items():
        for i in its:
            for e in (0,-1):
                tip=Point(i.geometry.coords[e])
                if any(j is not i and j.geometry.distance(tip)<=0.12*slot for j in its): continue
                run=[i]; ln=i.geometry.length; at=Point(i.geometry.coords[-1-e])
                while ln<=max_slots*slot:
                    nxt=[j for j in its if j not in run and j.geometry.distance(at)<=0.12*slot]
                    if len(nxt)==1 and min(math.dist(at.coords[0],nxt[0].geometry.coords[x]) for x in (0,-1))<=0.12*slot:
                        j=nxt[0]; x=min((0,-1),key=lambda x:math.dist(at.coords[0],j.geometry.coords[x]))
                        run.append(j); ln+=j.geometry.length; at=Point(j.geometry.coords[-1-x]); continue
                    if len(nxt)>=2 or (nxt and nxt[0].geometry.length>2*slot):
                        # the rest must still carry on in two directions
                        rest=[j.geometry for j in its if j not in run]; ring=at.buffer(2.0*slot).exterior
                        cross=shapely.union_all([g.intersection(ring) for g in rest]).buffer(0.3*slot)
                        if len(getattr(cross,'geoms',[cross]))>=2: drop|={id(j) for j in run}; log.append((r,round(ln/slot,1),round(at.x),round(at.y)))
                    break
    items[:]=[i for i in items if id(i) not in drop]
    return log


def tuck_crossings(items, markers, slot):
    """Bring a line straight into its marker where that hides crossings that now show just beside it."""
    log=[]
    for name,poly,spine,routes in markers:
        area=poly.buffer(5*slot); loc=[i for i in items if i.route in routes and i.geometry.intersects(area)]
        rest={r:shapely.union_all([i.geometry for i in loc if i.route==r]).intersection(area).difference(poly.buffer(-0.1*slot)) for r in {i.route for i in loc}}
        for r in sorted(rest):
            others=[g for o,g in rest.items() if o!=r]
            crosses=lambda g: sum(len(getattr(x,'geoms',[x])) for o in others for x in [g.intersection(o)] if not x.is_empty)
            mine=[i for i in loc if i.route==r]; m=linemerge([i.geometry for i in mine]) if len(mine)>1 else mine[0].geometry
            for path in getattr(m,'geoms',[m]):
                if path.geom_type!='LineString' or not path.intersects(poly): continue
                inside=path.intersection(poly); at=[path.project(Point(p)) for p in shapely.get_coordinates(inside)]
                for side,edge in ((-1,min(at)),(1,max(at))):
                    room=min(5*slot,edge if side<0 else path.length-edge)
                    if room<0.6*slot: continue
                    old=substring(path,edge-room,edge) if side<0 else substring(path,edge,edge+room); n0=crosses(old)
                    if not n0: continue
                    best=None
                    for t in np.arange(0.5*slot,room,0.25*slot):
                        s_=edge+side*t; q=path.interpolate(s_); b=path.interpolate(min(max(s_+side*0.4*slot,0),path.length))
                        v=np.array([q.x-b.x,q.y-b.y]); v/=max(np.linalg.norm(v),1e-9)
                        ray=LineString([(q.x,q.y),(q.x+v[0]*7*slot,q.y+v[1]*7*slot)]); hit=ray.intersection(spine if spine.length>1e-6 else poly)
                        if hit.is_empty: hit=ray.intersection(poly.buffer(-0.3*slot))
                        if hit.is_empty: continue
                        h=hit.coords[0] if hit.geom_type in ('Point','LineString') else hit.geoms[0].coords[0]
                        far=substring(path,edge-room,s_) if side<0 else substring(path,s_,edge+room)
                        new=LineString([(q.x,q.y),h]).difference(poly)
                        squeezed=sum(o.distance(new)<float(os.environ.get("SQD","0.7"))*slot for o in others) if new.length>0.2*slot else 0
                        if squeezed: continue
                        n=crosses(far)+crosses(new)+float(os.environ.get("SQZ","0.5"))*squeezed
                        if n<=n0-1 and (best is None or n<best[0]): best=(n,s_,(q.x,q.y),h)
                    # or keep beside the line it already runs next to, all the way in
                    for o,g in rest.items():
                        if o==r: continue
                        for run in getattr(linemerge(g) if g.geom_type=='MultiLineString' else g,'geoms',[linemerge(g) if g.geom_type=='MultiLineString' else g]):
                            if run.geom_type!='LineString' or run.length<slot or run.distance(poly)>0.05*slot: continue
                            for t in np.arange(0.5*slot,room+0.1*slot,0.5*slot):
                                s_=edge+side*min(t,room); q=path.interpolate(s_); u=run.project(q); d=run.distance(q)
                                if not 0.6*slot<=d<=1.3*slot: continue
                                m0,m1=run.interpolate(max(0,u-0.2*slot)),run.interpolate(min(run.length,u+0.2*slot)); b0,b1=path.interpolate(s_-0.2*slot),path.interpolate(s_+0.2*slot)
                                v0=np.array([m1.x-m0.x,m1.y-m0.y]); v1=np.array([b1.x-b0.x,b1.y-b0.y]); 
                                if abs(v0@v1)<0.94*max(np.linalg.norm(v0)*np.linalg.norm(v1),1e-9): continue
                                sg=1 if v0[0]*(q.y-m0.y)-v0[1]*(q.x-m0.x)>0 else -1; lane=run.offset_curve(sg*d,quad_segs=16)
                                if lane.geom_type!='LineString' or lane.is_empty: continue
                                e0,e1=lane.coords[0],lane.coords[-1]; in0=Point(run.coords[0]).distance(poly)<Point(run.coords[-1]).distance(poly)
                                w=lane.project(q); piece=substring(lane,w,0) if in0 else substring(lane,w,lane.length)
                                if piece.geom_type!='LineString' or piece.length<0.3*slot: continue
                                cs=list(piece.coords); z=np.array(cs[-1]); y=np.array(piece.interpolate(max(0,piece.length-0.3*slot)).coords[0]); k_=(z-y)/max(np.linalg.norm(z-y),1e-9)
                                hit=LineString([tuple(z),tuple(z+k_*4*slot)]).intersection(spine if spine.length>1e-6 else poly)
                                if hit.is_empty: continue
                                h=hit.coords[0] if hit.geom_type in ('Point','LineString') else hit.geoms[0].coords[0]
                                new=LineString([(q.x,q.y)]+cs[1:]+[h]); out=new.difference(poly)
                                far=substring(path,edge-room,s_) if side<0 else substring(path,s_,edge+room)
                                n=crosses(far)+crosses(out)
                                if any(x.distance(out)<0.59*slot for x in others): continue
                                if n<=n0-1 and (best is None or n<best[0]): best=(n,s_,[(q.x,q.y)]+cs[1:],h)
                    if best is None: continue
                    n,s_,q,h=best; lo,hi=(s_,edge) if side<0 else (edge,s_)
                    # cut the old stretch out of every piece, and put the straight one in
                    gone=substring(path,lo,hi).buffer(0.02*slot); done=False
                    for i in [i for i in items if i.route==r and i.geometry.intersects(gone)]:
                        left=i.geometry.difference(gone)
                        if left.length>i.geometry.length-0.1*slot: continue
                        parts=[g for g in getattr(left,'geoms',[left]) if g.length>0.05*slot]
                        if not done: items.append(replace(i,geometry=LineString((q if isinstance(q,list) else [q])+[h]))); done=True
                        k=next(k for k,x in enumerate(items) if x is i)
                        items[k:k+1]=[replace(i,geometry=g) for g in parts]
                    log.append((name[:14],r,n0,n))
                    end=path.interpolate(edge); items.append(replace(mine[0],geometry=LineString([h,(end.x,end.y)])))
    return log


def _steps_aside(i, items, slot):
    """Whether a handoff between two routes shifts sideways instead of running straight on."""
    for j in items:
        if j is i or getattr(j,'interline',None)!=i.interline or j.route==i.route: continue
        a,b=i.geometry.coords,j.geometry.coords
        for x in (0,-1):
            for y in (0,-1):
                if math.dist(a[x],b[y])<=0.05*slot:
                    p,q=a[-1-x],b[-1-y]; p1=a[1] if x==-1 else a[-2]; L=max(math.dist(p,p1),1e-9)
                    return abs((q[0]-p[0])*(p1[1]-p[1])-(q[1]-p[1])*(p1[0]-p[0]))/L>0.4*slot
    return True


def drop_station_interlines(items, catalog, slot):
    """At a station, end each route at the marker instead of drawing it into the route its vehicle becomes."""
    drop=set(); log=set()
    for st in catalog.stations:
        c=Point(st.x,st.y); want=set(st.station_routes)|catalog.connecting_routes_for(st,max_dist=250.0)
        for i in items:
            il=getattr(i,'interline',None)
            if il and il[0]!=il[1] and not _steps_aside(i,items,slot): continue
            if il and il[0]!=il[1] and set(il)<=want and i.geometry.distance(c)<=max(float(os.environ.get('INTERM','150')),float(os.environ.get('INTERS','6.5'))*slot):
                drop.add(id(i)); log.add((st.name[:14],)+tuple(il))
    items[:]=[i for i in items if id(i) not in drop]
    return sorted(log)


def _spread(ideal,need,per,at):
    """Closest positions to *ideal* on a closed edge of length *per* that keep *need* between neighbours."""
    n=len(ideal)
    if n<2: return list(ideal)
    k=max(1.0,sum(need)/(0.98*per)); need=[x/k for x in need]
    gaps=[(at[(i+1)%n]-at[i])%per for i in range(n)]; cut=int(np.argmax([g-x for g,x in zip(gaps,need)]))
    o=[(cut+1+i)%n for i in range(n)]
    un=[ideal[o[0]]]
    for a in o[1:]:
        d=(ideal[a]-un[-1]+per/2)%per-per/2; un.append(un[-1]+d)
    off=np.concatenate([[0],np.cumsum([need[a] for a in o[:-1]])])
    bl=[]
    for x in np.array(un)-off:
        bl.append([x,1])
        while len(bl)>1 and bl[-2][0]>=bl[-1][0]:
            b=bl.pop(); a=bl[-1]; a[0]=(a[0]*a[1]+b[0]*b[1])/(a[1]+b[1]); a[1]+=b[1]
    flat=[b[0] for b in bl for _ in range(b[1])]
    room=per-need[o[-1]]; pos=[f+x for x,f in zip(flat,off)]; span=pos[-1]-pos[0]
    if span>room:  # squeeze the slack, never the needed gaps
        slack=span-off[-1]; f_=max(0.0,(room-off[-1])/slack) if slack>1e-9 else 0; mid=np.mean(flat); flat=[mid+(x-mid)*f_ for x in flat]
    out=[0.0]*n
    for a,x,f in zip(o,flat,off): out[a]=x+f
    return out


def _way_in(loc,ring,M,p,slot):
    """The line's own path from the ring to the marker, if it is direct and nearly straight."""
    ins=[]
    for _,i in loc:
        g=i.geometry.intersection(ring)
        ins+=[q for q in getattr(g,'geoms',[g]) if q.geom_type=='LineString' and q.length>1e-6]
    path=[tuple(p[:2])]; left=list(ins)
    for _ in range(12):
        best=None
        for q in left:
            for cs in (list(q.coords),list(q.coords)[::-1]):
                dd=math.dist(cs[0],path[-1])
                if dd<=0.1*slot and (best is None or dd<best[0]): best=(dd,q,cs)
        if best is None: return None
        left=[q for q in left if q is not best[1]]; path+=[tuple(c[:2]) for c in best[2]]
        g=LineString(path)
        if g.intersects(M):
            out=g.difference(M); out=out.geoms[0] if hasattr(out,'geoms') else out
            if out.is_empty or out.length<1e-6: return None
            c=np.array(out.coords); st=np.diff(c,axis=0); ln=np.hypot(*st.T); st=st[ln>1e-3*slot]; ang=np.unwrap(np.arctan2(st[:,1],st[:,0]))
            if len(ang) and ang.max()-ang.min()>math.radians(35): return None
            v=c[-1]-c[-2]; v=v/max(np.linalg.norm(v),1e-9)
            return LineString(np.vstack([c,c[-1]+v*0.3*slot]))
    return None


def assign_lanes(items, markers, catalog, slot, px, gap_px, k=4.0):
    """Re-draw each line between a ring around the marker and its own port on the marker's edge."""
    recs={s.name:s for s in catalog.stations}
    for m in markers:
        M=m.polygon; st=recs.get(m.name)
        want=set(m.routes)|(catalog.connecting_routes_for(st,max_dist=250.0) if st else set())
        others=[o.polygon for o in markers if o is not m]
        clear=min((M.distance(o) for o in others),default=1e9)
        K=min(k*slot,0.6*clear)
        if K<0.5*slot: continue
        ring=M.buffer(K,quad_segs=32); edge=M.exterior; per=edge.length; arms=[]; gone=[]; add=[]
        for r in sorted(want):
            loc=[(j,i) for j,i in enumerate(items) if i.route==r and i.geometry.intersects(ring)]
            if not loc: continue
            glued=unary_union([i.geometry.intersection(ring).buffer(0.1*slot) for _,i in loc])
            comps=list(getattr(glued,'geoms',[glued])); touch=[c for c in comps if c.intersects(M)]
            near=touch or [min(comps,key=lambda c:c.distance(M))]
            # a loose end just outside another strand's reach is pulled in too
            near=near+[c for c in comps if c not in near and any(Point(p).within(c.buffer(1e-6)) and not Point(p).buffer(0.1*slot).intersects(ring.exterior) and sum(math.dist(p,q)<0.1*slot for _,o in loc for q in (o.geometry.coords[0],o.geometry.coords[-1]))==1 for _,i in loc for p in (i.geometry.coords[0],i.geometry.coords[-1]))]
            zone=unary_union(near).buffer(0.02*slot); mine=[]
            for j,i in loc:
                g=i.geometry; inside=g.intersection(ring)
                parts=[p for p in getattr(inside,'geoms',[inside]) if p.geom_type=='LineString' and p.length>0]
                cutp=[p for p in parts if p.interpolate(0.5,normalized=True).within(zone)]
                if not cutp: continue
                rest=g.difference(ring) if len(cutp)==len(parts) else g.difference(unary_union(cutp).buffer(1e-6))
                keep=[q for q in getattr(rest,'geoms',[rest]) if q.geom_type=='LineString' and q.length>1e-6]
                gone.append(j)
                for q in keep:
                    slotno=len(add); add.append(replace(i,geometry=q))
                    cs=list(q.coords)
                    for e in (0,-1):
                        p=Point(cs[e])
                        if p.distance(ring.exterior)>1e-3*slot: continue
                        s=q.length; b=q.interpolate(min(0.8*slot,s)) if e==0 else q.interpolate(max(0,s-0.8*slot))
                        d=np.array([p.x-b.x,p.y-b.y]); n=np.linalg.norm(d)
                        if n<1e-9: continue
                        if any(math.dist(cs[e],a[0])<0.3*slot for a in mine): continue
                        mine.append((np.array(cs[e][:2]),d/n,r,i,slotno,e,_way_in(loc,ring,M,cs[e],slot)))
                # a line that already ends on the ring from outside
            arms+=mine
        if not arms: continue
        if m.marker_kind=='circle':  # room for every lane on the edge
            c0=M.centroid; r0=per/(2*math.pi); r1=sum(a[3].stroke_width*px+gap_px*px for a in arms)*1.15/(2*math.pi)
            if r1>r0: M=m.polygon=c0.buffer(min(r1,r0+0.6*K),quad_segs=32); edge=M.exterior; per=edge.length; m.pill_half_len_m=min(r1,r0+0.6*K)
        elif len(m.polygon.exterior.coords)>8:  # a pill: long enough that each side's lanes fit on its straight part
            bx=np.array(M.minimum_rotated_rectangle.exterior.coords); s1,s2=bx[1]-bx[0],bx[2]-bx[1]
            ax_,sh=(s1,np.linalg.norm(s2)) if np.linalg.norm(s1)>np.linalg.norm(s2) else (s2,np.linalg.norm(s1))
            ln=np.linalg.norm(ax_); ax_=ax_/ln; c0=np.array(M.centroid.coords[0]); side={1:[],-1:[]}
            for a in arms:
                v=a[0]-c0; side[1 if ax_[0]*v[1]-ax_[1]*v[0]>0 else -1].append(a[3].stroke_width*px+gap_px*px)
            nd=max(sum(x)-(max(x) if x else 0) for x in side.values()); str_=ln-sh
            if str_>0.3*slot and nd>str_:
                h_=min(nd,str_+1.2*K)/2; M=m.polygon=LineString([c0-ax_*h_,c0+ax_*h_]).buffer(sh/2,quad_segs=32); edge=M.exterior; per=edge.length; m.pill_half_len_m=h_+sh/2
        base_arms=arms
        def solve(M):
            edge=M.exterior; per=edge.length
            def cut(w_):
                if w_ is None: return None
                if not w_.intersects(M): return w_
                g_=w_.difference(M); g_=list(getattr(g_,'geoms',[g_]))[0]
                if g_.is_empty or g_.length<1e-6: return None
                c_=np.array(g_.coords); v_=c_[-1]-c_[-2]; return LineString(np.vstack([c_,c_[-1]+v_/max(np.linalg.norm(v_),1e-9)*0.3*slot]))
            arms=[a[:6]+(cut(a[6]),) for a in base_arms]
            q=[edge.project(Point(a[0])) for a in arms]; o=sorted(range(len(arms)),key=lambda x:q[x]); arms=[arms[x] for x in o]; q=[q[x] for x in o]
            ideal=[]
            for (p,d,_,_,_,_,way),qq in zip(arms,q):
                if way is not None:
                    s=edge.project(Point(way.coords[-2])); ideal.append(qq+((s-qq+per/2)%per-per/2)); continue
                hit=LineString([p,p+d*(2*K+per)]).intersection(edge)
                hs=[h for h in getattr(hit,'geoms',[hit]) if not h.is_empty]
                s=edge.project(min(hs,key=lambda h:h.distance(Point(p)))) if hs else qq
                s=qq+((s-qq+per/2)%per-per/2)
                ideal.append(qq+max(-2.5*slot,min(2.5*slot,s-qq)))
            w=[a[3].stroke_width*px for a in arms]
            need=[(w[x]+w[(x+1)%len(w)])/2+gap_px*px for x in range(len(w))]
            port=_spread(ideal,need,per,q)
            bend=sum(min(1.5,abs(x-y)/slot) for x,y in zip(port,ideal) if abs(x-y)>=0.12*slot)
            return bend,M,edge,per,arms,q,ideal,need,port
        sols=[solve(M)]
        if m.marker_kind=='circle' and sols[0][0]>0:  # a slightly larger circle can hide a crossing instead of bending it
            r0=per/(2*math.pi)
            for f_ in (1.15,1.3,1.45,1.6,1.8):
                if r0*f_-r0<0.6*K and r0*f_<=5*slot:
                    x=solve(M.centroid.buffer(r0*f_,quad_segs=32)); sols.append((x[0]+1.5*(r0*f_-r0)/slot,)+x[1:])
        _,M,edge,per,arms,q,ideal,need,port=min(sols,key=lambda x:x[0])
        if len(sols)>1: m.polygon=M; m.pill_half_len_m=per/(2*math.pi)
        trim=defaultdict(lambda:[0.0,0.0])
        for (p,d,r,i,n_,e_,way),s,s0 in zip(arms,port,ideal):
            if way is not None and abs(s-s0)<0.12*slot:  # already fine: leave it alone
                add.append(replace(i,geometry=way)); continue
            e=np.array(edge.interpolate(s%per).coords[0]); v=(e-p)/max(math.dist(p,e),1e-9)
            turn=math.acos(max(-1,min(1,float(np.dot(d,v))))); q_=add[n_].geometry
            f=min(slot*(0.8+2*turn),0.45*math.dist(p,e),0.45*q_.length)   # one bend, rounded
            back=q_.interpolate(f) if e_==0 else q_.interpolate(q_.length-f); a0=np.array(back.coords[0]); a1=p+v*f
            u=np.linspace(0,1,13)[:,None]; pts=np.vstack([(1-u)**2*a0+2*(1-u)*u*p+u*u*a1,e,e+v*0.25*slot])
            trim[n_][0 if e_==0 else 1]=f; add.append(replace(i,geometry=LineString(pts)))
        for n_,(x,y) in trim.items():
            g=add[n_].geometry; add[n_]=replace(add[n_],geometry=substring(g,x,g.length-y))
        gs=set(gone); items[:]=[i for j,i in enumerate(items) if j not in gs]+add
        m.lane_gaps=[(arms[x][2],arms[(x+1)%len(arms)][2],((port[(x+1)%len(port)]-port[x])%per)/need[x]) for x in range(len(arms))] if hasattr(m,'__dict__') else None
    return items
