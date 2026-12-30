"""PROTOTYPE: drop terminal loops that carry no information, and bring every line into its marker in its own lane."""
from __future__ import annotations
import math
from collections import defaultdict
from dataclasses import replace
import networkx as nx, numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, substring, unary_union
from shapely.strtree import STRtree


def drop_terminal_loops(items, catalog, slot, max_len=700.0, reach=300.0):
    """Remove balloon loops at a station: they hang off a route at one point and only turn the vehicle."""
    by=defaultdict(list)
    for i in items: by[i.route].append(i)
    drop=set(); hurt=set(); keepers=[]; log=[]
    for st in catalog.stations:
        c=Point(st.x,st.y); want=set(st.station_routes)|catalog.connecting_routes_for(st,max_dist=250.0)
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
                    drop|={(id(i),q.wkb) for i,q in its}; hurt|={id(i) for i,_ in its}
                    keepers+=[(i,q) for _,_,d in g.edges(data=True) for i,q in [d['item']]]; log.append((st.name,r,round(ln)))
    items[:]=[i for i in items if id(i) not in hurt]
    seen=set()
    for i,q in keepers:
        k=(id(i),q.wkb)
        if id(i) in hurt and k not in drop and k not in seen: seen.add(k); items.append(replace(i,geometry=q))
    return log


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
                gone.append(j); add+=[replace(i,geometry=q) for q in keep]
                for q in keep:
                    cs=list(q.coords)
                    for e in (0,-1):
                        p=Point(cs[e])
                        if p.distance(ring.exterior)>1e-3*slot: continue
                        s=q.length; b=q.interpolate(min(0.8*slot,s)) if e==0 else q.interpolate(max(0,s-0.8*slot))
                        d=np.array([p.x-b.x,p.y-b.y]); n=np.linalg.norm(d)
                        if n<1e-9: continue
                        if any(math.dist(cs[e],a[0])<0.3*slot for a in mine): continue
                        mine.append((np.array(cs[e][:2]),d/n,r,i))
                # a line that already ends on the ring from outside
            arms+=mine
        if not arms: continue
        if m.marker_kind=='circle':  # room for every lane on the edge
            c0=M.centroid; r0=per/(2*math.pi); r1=sum(a[3].stroke_width*px+gap_px*px for a in arms)*1.15/(2*math.pi)
            if r1>r0: M=m.polygon=c0.buffer(min(r1,r0+0.6*K),quad_segs=32); edge=M.exterior; per=edge.length; m.pill_half_len_m=min(r1,r0+0.6*K)
        q=[edge.project(Point(a[0])) for a in arms]; o=sorted(range(len(arms)),key=lambda x:q[x]); arms=[arms[x] for x in o]; q=[q[x] for x in o]
        ideal=[]
        for (p,d,_,_),qq in zip(arms,q):
            hit=LineString([p,p+d*(2*K+per)]).intersection(edge)
            hs=[h for h in getattr(hit,'geoms',[hit]) if not h.is_empty]
            s=edge.project(min(hs,key=lambda h:h.distance(Point(p)))) if hs else qq
            s=qq+((s-qq+per/2)%per-per/2)
            ideal.append(qq+max(-2.5*slot,min(2.5*slot,s-qq)))
        w=[a[3].stroke_width*px for a in arms]
        need=[(w[x]+w[(x+1)%len(w)])/2+gap_px*px for x in range(len(w))]
        port=_spread(ideal,need,per,q)
        for (p,d,r,i),s in zip(arms,port):
            s%=per; e=np.array(edge.interpolate(s).coords[0]); t=np.array(edge.interpolate((s+1e-3*per)%per).coords[0])-np.array(edge.interpolate((s-1e-3*per)%per).coords[0]); t/=np.linalg.norm(t)
            nrm=np.array([-t[1],t[0]]); 
            if not M.contains(Point(e+nrm*1e-3*per)): nrm=-nrm
            v=d if np.dot(d,nrm)>0.75 else (d+1.2*nrm)/np.linalg.norm(d+1.2*nrm)
            L=math.dist(p,e); c1=p+d*0.42*L; c2=e-v*0.42*L; u=np.linspace(0,1,25)[:,None]
            pts=(1-u)**3*p+3*(1-u)**2*u*c1+3*(1-u)*u*u*c2+u**3*e
            pts=np.vstack([pts,e+v*0.4*slot]); add.append(replace(i,geometry=LineString(pts)))
        gs=set(gone); items[:]=[i for j,i in enumerate(items) if j not in gs]+add
        m.lane_gaps=[(arms[x][2],arms[(x+1)%len(arms)][2],((port[(x+1)%len(port)]-port[x])%per)/need[x]) for x in range(len(arms))] if hasattr(m,'__dict__') else None
    return items
