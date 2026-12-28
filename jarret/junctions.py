"""Junction curve synthesis: circular-arc/Bezier curve construction and branch-crossing resolution."""
import math
from itertools import combinations

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import substring

from .corridors import LayoutConfig
from .graph import junction_route_pairs
from .util import cubic_bezier_points, firstNode, fullEdge, intersection

# Junction curve tolerances expressed as multiples of the standard Route Slot
# (config.standard_slot = (standard_line_thickness + spacing) * pixel_size).
# Multipliers preserve legacy GRT z_ML=14 behaviour (S ≈ 13.87 m) across Zoom Bands.
# Minimum chord, fillet setback, or excess length to synthesize/expand a curve (~1 m at z14).
JUNCTION_MIN_CHORD_SLOTS = 0.08
# Maximum lateral deviation from the chord below which a multi-point junction collapses to a
# straight 2-point chord (~0.11 px / ~2 MVT grid units at tile_max_zoom with detail=12; ~0.35 m at z14).
JUNCTION_FLATNESS_TOL_SLOTS = 0.025
JUNCTION_FLATNESS_TOL_LEGACY_M = 0.35
# Minimum cubic Bezier handle length for sharp-turn fallbacks (~5 m at z14).
JUNCTION_HANDLE_FLOOR_SLOTS = 0.35
# Endpoint-coincidence tolerance for crossing checks and min corner-rounding setback (~0.5 m at z14).
JUNCTION_ENDPOINT_TOL_SLOTS = 0.04
JUNCTION_ENDPOINT_TOL_MIN_M = 0.5
# Colinear tangent intersection tolerance when checking sibling fillets (~0.1 m at z14).
JUNCTION_LINE_TOL_SLOTS = 0.008
JUNCTION_LINE_TOL_MIN_M = 0.1
# Dot of the two corridors' directions away from a junction above which the turn between them is a
# hairpin: corridors under 60 degrees apart (cos(60 deg) = 0.5).
HAIRPIN_MIN_TANGENT_DOT = 0.5
# Bezier handle length of a skewed hairpin, as a fraction of the distance between its two ends.
HAIRPIN_HANDLE_CHORDS = 0.6
# Least sideways separation of a hairpin's two ends, as a fraction of the distance between them.
# With less room than this, a curve would fold back onto itself.
HAIRPIN_MIN_LATERAL = 0.25
# Factor for halving an angle or centre-to-centre distance.
_HALF_FACTOR = 0.5
# Minimum dot product between forward endpoint tangents for a multi-route fallback bundle to be
# synthesized as a shared parallel-offset bi-arc S-curve (~45 deg max deflection; matches the
# is_s_bend guard in resolve_branch_crossings).
S_CURVE_MIN_TANGENT_DOT = 0.7
# Minimum dot product between each forward endpoint tangent and the chord direction for a
# fallback curve to take the S-curve path (matches build_junction_points).
S_CURVE_MIN_CHORD_DOT = 0.1
# Maximum sweep angle (radians) of either half-arc in a bi-arc S-curve so curves remain
# monotonic along the chord and never double back.
S_CURVE_MAX_ARC_SWEEP = _HALF_FACTOR * math.pi
# Target angular spacing (radians) when sampling half-arcs of a bi-arc S-curve (matches
# round_corridor_corners).
S_CURVE_ARC_STEP_RAD = math.radians(6.0)
# Minimum number of chord segments per half-arc in a bi-arc S-curve.
S_CURVE_MIN_ARC_STEPS = 4
# Minimum innermost lane radius of a bi-arc S-curve as a fraction of config.min_radius so tight
# lateral shifts never cusp or invert an inner lane. A lane tighter than an ordinary corner
# (route 206 at Fairway was drawn with a ~3 m kink) falls back to Bezier curves instead.
S_CURVE_MIN_INNER_RADIUS_FRAC = 1.0
# Steepest angle between the chord of a bi-arc S-curve and its end tangents before the trim pass
# asks for a longer chord. A steeper S leaves the inner lanes of a wide bundle turning hard; 25 deg
# was tuned on the eight-route S-curve on the GRT street band.
S_CURVE_TARGET_CHORD_ANGLE = math.radians(25.0)
# Multiplier relating equal-radius bi-arc radius to centre-to-centre tangent distance (2 * r).
_BIARC_CENTER_DIST_FACTOR = 2.0
# Taper length (px at the band's Reference Zoom) over which a route shrinks on the thinner side
# of a Service Level width change (from issue #110 and the #11 prototype).
TAPER_LENGTH_PX = 8.0
# Number of short shrinking-width pieces drawn along one taper (as tested in #11; odd so the
# middle piece sits at the midpoint width between the wider and narrower Service Levels).
TAPER_PIECE_COUNT = 7
# Length of the sideways shift on the straight-through side of a branch, per metre of shift.
BRANCH_SHIFT_LENGTH_PER_LATERAL = 10.0
# Cubic Bezier handle length of that shift, as a fraction of the distance between its ends.
BRANCH_SHIFT_HANDLE_CHORDS = 0.35
# Shortest such shift, in Service Level width tapers, so a taper never fills the whole of it.
BRANCH_SHIFT_MIN_TAPERS = 3.0
# Forks this close to a Station are left alone: its marker is placed against the lanes as trimmed.
BRANCH_STATION_CLEARANCE_M = 100.0


def _cross2d(a, b):
    """Return 2D scalar cross product of vectors *a* and *b*."""
    return float(a[0] * b[1] - a[1] * b[0])


def _max_chord_deviation(pts):
    """Return max perpendicular distance of interior points from the chord ``pts[0] -> pts[-1]``."""
    if len(pts) <= 2:
        return 0.0
    start = np.asarray(pts[0], dtype=float)
    chord = np.asarray(pts[-1], dtype=float) - start
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-9:
        return max(float(np.linalg.norm(np.asarray(p, dtype=float) - start)) for p in pts[1:-1])
    u_chord = chord / chord_len
    return max(abs(_cross2d(np.asarray(p, dtype=float) - start, u_chord)) for p in pts[1:-1])


def split_polyline_midpoint(pts):
    """Split polyline *pts* at its arc-length midpoint into ``(first_half, second_half)``."""
    if len(pts) < 2:
        return pts, pts
    arr = [np.asarray(p, dtype=float) for p in pts]
    seg_lens = [float(np.linalg.norm(b - a)) for a, b in zip(arr[:-1], arr[1:])]
    total = sum(seg_lens)
    if total < 1e-9:
        return arr, arr
    half = total * 0.5
    acc = 0.0
    for idx, slen in enumerate(seg_lens):
        if acc + slen >= half:
            t = (half - acc) / slen if slen > 1e-9 else 0.0
            mid = arr[idx] + t * (arr[idx + 1] - arr[idx])
            first = arr[: idx + 1] + [mid]
            second = [mid] + arr[idx + 1 :]
            return first, second
        acc += slen
    return arr, arr


def is_hairpin(dA, dB):
    """Return True if a curve joining two ends with inward tangents *dA* and *dB* doubles back."""
    return float(np.dot(dA, dB)) > HAIRPIN_MIN_TANGENT_DOT


def build_junction_points(
    ptA, dA, ptB, dB, radius, right, angle, max_angle, *, slot_width=None
):
    """Build smooth, non-folding junction points connecting *ptA* to *ptB*.

    Returns ``(pts, used_fallback)`` or ``(None, False)`` when endpoints coincide.
    """
    min_chord = 1.0 if slot_width is None else JUNCTION_MIN_CHORD_SLOTS * slot_width
    flatness_tol = (
        JUNCTION_FLATNESS_TOL_LEGACY_M
        if slot_width is None
        else JUNCTION_FLATNESS_TOL_SLOTS * slot_width
    )
    handle_floor = 5.0 if slot_width is None else JUNCTION_HANDLE_FLOOR_SLOTS * slot_width
    chord = ptB - ptA
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-3:
        return None, False
    if chord_len < min_chord:
        return [ptA, ptB], False

    def _finish(pts, used_fallback):
        if len(pts) > 2 and _max_chord_deviation(pts) < flatness_tol:
            return [ptA, ptB], used_fallback
        return pts, used_fallback

    sin_angle = abs(np.sin(angle))
    tan_half = np.tan(angle / 2.0)
    corner = None
    if sin_angle >= np.sin(max_angle) and abs(tan_half) > 1e-9 and abs(_cross2d(dA, dB)) > 1e-9:
        corner = intersection(ptA, dA, ptB, dB)
    if corner is not None and np.isfinite(corner).all():
        setback = radius / tan_half
        delta = abs(setback - radius) / radius
        endA = corner + dA * setback
        endB = corner + dB * setback
        if (
            delta <= 1.0
            and np.dot(endA - ptA, -dA) >= -1e-3
            and np.dot(ptB - endB, dB) >= -1e-3
        ):
            if right:
                dAR = np.array([-dA[1], dA[0]])
                dBR = np.array([dB[1], -dB[0]])
                angleA = np.arctan2(-dAR[1], -dAR[0])
                angleB = np.arctan2(-dBR[1], -dBR[0])
                if angleB > angleA:
                    angleB -= 2.0 * np.pi
            else:
                dAR = np.array([dA[1], -dA[0]])
                dBR = np.array([-dB[1], dB[0]])
                angleA = np.arctan2(-dAR[1], -dAR[0])
                angleB = np.arctan2(-dBR[1], -dBR[0])
                if angleB < angleA:
                    angleB += 2.0 * np.pi
            if abs(angleA - angleB) <= np.pi + 1e-3:
                centre = endA + radius * dAR
                steps = int(abs(angleA - angleB) * 4)
                angles = np.linspace(angleA, angleB, steps + 2)
                pts = [centre + [radius * np.cos(a), radius * np.sin(a)] for a in angles]
                if np.linalg.norm(pts[0] - ptA) > 1e-3:
                    pts.insert(0, ptA)
                else:
                    pts[0] = ptA
                if np.linalg.norm(pts[-1] - ptB) > 1e-3:
                    pts.append(ptB)
                else:
                    pts[-1] = ptB
                return _finish(pts, False)

    u_chord = chord / chord_len
    tA = -dA
    tB = dB
    dotA = float(np.dot(tA, u_chord))
    dotB = float(np.dot(tB, u_chord))
    if dotA > S_CURVE_MIN_CHORD_DOT and dotB > S_CURVE_MIN_CHORD_DOT:
        handle = chord_len * 0.35
        return _finish(cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True)
    if dotA >= -0.2 and dotB >= -0.2 and np.dot(tA, tB) < 0.2:
        handle = min(chord_len * 0.6, max(radius, handle_floor))
        return _finish(cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True)
    lateral = min(abs(_cross2d(tA, u_chord)), abs(_cross2d(tB, u_chord)))
    if is_hairpin(dA, dB) and lateral >= HAIRPIN_MIN_LATERAL:
        # Skewed hairpin: a straight chord would cut across the turn and kink at both ends.
        handle = chord_len * HAIRPIN_HANDLE_CHORDS
        return _finish(cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True)
    return [ptA, ptB], True


def _min_polyline_dot(pts):
    """Return minimum dot product between consecutive unit segments of *pts*."""
    segs = []
    for p1, p2 in zip(pts[:-1], pts[1:]):
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        length = math.hypot(dx, dy)
        if length > 1e-6:
            segs.append((dx / length, dy / length))
    min_dot = 1.0
    for (ux1, uy1), (ux2, uy2) in zip(segs[:-1], segs[1:]):
        min_dot = min(min_dot, ux1 * ux2 + uy1 * uy2)
    return min_dot


def _min_polyline_radius(pts):
    """Return minimum discrete circumradius (Menger curvature radius) along *pts*."""
    min_r = float("inf")
    for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
        ax, ay = float(p0[0]), float(p0[1])
        bx, by = float(p1[0]), float(p1[1])
        cx, cy = float(p2[0]), float(p2[1])
        ab = math.hypot(bx - ax, by - ay)
        bc = math.hypot(cx - bx, cy - by)
        ca = math.hypot(cx - ax, cy - ay)
        area2 = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        if area2 > 1e-9:
            r = (ab * bc * ca) / (2.0 * area2)
            if r < min_r:
                min_r = r
    return min_r


def _has_interior_intersection(geom, endpoints, endpoint_tol):
    """Return True if *geom* contains any point further than *endpoint_tol* from *endpoints*."""
    if geom.is_empty:
        return False
    gtype = geom.geom_type
    if gtype == "Point":
        return all(math.hypot(geom.x - ex, geom.y - ey) > endpoint_tol for ex, ey in endpoints)
    if gtype == "LineString":
        mid = geom.interpolate(0.5, normalized=True)
        pts = list(geom.coords) + [(mid.x, mid.y)]
        return any(
            all(math.hypot(x - ex, y - ey) > endpoint_tol for ex, ey in endpoints)
            for x, y in pts
        )
    if gtype in ("MultiPoint", "MultiLineString", "GeometryCollection"):
        return any(_has_interior_intersection(sub, endpoints, endpoint_tol) for sub in geom.geoms)
    return False


def _intersection_on_line(geom, pt_origin, d_unit, tol=0.1):
    """Return True if every point of *geom* lies within *tol* of the line through *pt_origin* along *d_unit*."""
    if geom.is_empty:
        return True
    gtype = geom.geom_type
    if gtype == "Point":
        return abs(_cross2d((geom.x - pt_origin[0], geom.y - pt_origin[1]), d_unit)) <= tol
    if gtype == "LineString":
        return all(
            abs(_cross2d((x - pt_origin[0], y - pt_origin[1]), d_unit)) <= tol
            for x, y in geom.coords
        )
    if gtype in ("MultiPoint", "MultiLineString", "GeometryCollection"):
        return all(_intersection_on_line(sub, pt_origin, d_unit, tol) for sub in geom.geoms)
    return False


def curves_strictly_cross(ls1, ls2, endpoint_tol=0.5):
    """Return True if *ls1* and *ls2* cross or intersect away from shared endpoints."""
    if not ls1.intersects(ls2):
        return False
    inter = ls1.intersection(ls2)
    endpoints = (ls1.coords[0], ls1.coords[-1], ls2.coords[0], ls2.coords[-1])
    return _has_interior_intersection(inter, endpoints, endpoint_tol)


def oriented_offset_curve(centre_geom, offset):
    """Offset *centre_geom* by *offset* and ensure coordinates run start-to-end."""
    if abs(offset) < 1e-6:
        return centre_geom
    geom = centre_geom.offset_curve(offset)
    if geom.is_empty or geom.geom_type != "LineString":
        return centre_geom
    g0, g1 = geom.coords[0], geom.coords[-1]
    c0, c1 = np.array(centre_geom.coords[0]), np.array(centre_geom.coords[-1])
    if np.linalg.norm(c1 - c0) > 4 * abs(offset):
        direct_dist = np.linalg.norm(np.array(g0) - c0) + np.linalg.norm(np.array(g1) - c1)
        swapped_dist = np.linalg.norm(np.array(g1) - c0) + np.linalg.norm(np.array(g0) - c1)
        keep_order = direct_dist <= swapped_dist
    else:
        keep_order = shapely.geos_version >= (3, 11, 0) or offset >= 0
    if not keep_order:
        return LineString(list(reversed(geom.coords)))
    return geom


def round_corridor_corners(centre_geom, offsets, config: LayoutConfig):
    """Fillet sharp interior bends on *centre_geom* so all offset routes stay smoothly concentric.

    Any interior vertex whose turn exceeds ``config.max_angle`` is replaced with a circular arc
    whose radius clears the innermost offset route by at least
    ``max(config.min_radius, 1.5 * config.standard_slot)``, capped so adjacent fillets never
    overlap and corridor endpoint positions and tangents remain unchanged.
    """
    raw_coords = list(centre_geom.coords)
    if len(raw_coords) < 3:
        return centre_geom
    pts = [np.asarray(p, dtype=float) for p in raw_coords]
    seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    off_vals = list(offsets) if offsets else [0.0]
    min_off = min(off_vals)
    max_off = max(off_vals)
    base_r = max(config.min_radius, 1.5 * config.standard_slot)
    min_turn = config.max_angle

    out_pts = [pts[0]]
    changed = False
    for i in range(1, len(pts) - 1):
        l1, l2 = seg_lens[i - 1], seg_lens[i]
        if l1 < 1e-3 or l2 < 1e-3:
            out_pts.append(pts[i])
            continue
        u1 = (pts[i] - pts[i - 1]) / l1
        u2 = (pts[i + 1] - pts[i]) / l2
        dot = max(-1.0, min(1.0, float(np.dot(u1, u2))))
        theta = math.acos(dot)
        cross = _cross2d(u1, u2)
        if theta <= min_turn or theta >= math.pi - 1e-3 or abs(cross) < 1e-9:
            out_pts.append(pts[i])
            continue
        if cross > 0.0:
            inner_off = max(0.0, float(max_off))
            n1 = np.array([-u1[1], u1[0]])
            n2 = np.array([-u2[1], u2[0]])
        else:
            inner_off = max(0.0, float(-min_off))
            n1 = np.array([u1[1], -u1[0]])
            n2 = np.array([u2[1], -u2[0]])

        target_r = base_r + inner_off
        tan_half = math.tan(theta / 2.0)
        endpoint_margin = JUNCTION_MIN_CHORD_SLOTS * config.standard_slot
        min_setback = JUNCTION_ENDPOINT_TOL_SLOTS * config.standard_slot
        max_prev = 0.45 * l1
        if i == 1:
            max_prev = min(max_prev, max(0.0, l1 - endpoint_margin))
        max_next = 0.45 * l2
        if i == len(pts) - 2:
            max_next = min(max_next, max(0.0, l2 - endpoint_margin))
        setback = min(target_r * tan_half, max_prev, max_next)
        if setback < min_setback:
            out_pts.append(pts[i])
            continue
        eff_r = setback / tan_half
        t1 = pts[i] - setback * u1
        centre = t1 + eff_r * n1
        ang1 = math.atan2(-n1[1], -n1[0])
        ang2 = math.atan2(-n2[1], -n2[0])
        if cross > 0.0:
            if ang2 < ang1:
                ang2 += 2.0 * math.pi
        else:
            if ang2 > ang1:
                ang2 -= 2.0 * math.pi
        steps = max(4, int(math.ceil(theta / math.radians(6.0))))
        for a in np.linspace(ang1, ang2, steps + 1):
            out_pts.append(centre + eff_r * np.array([math.cos(a), math.sin(a)]))
        changed = True
    out_pts.append(pts[-1])
    if not changed:
        return centre_geom
    return LineString([(float(p[0]), float(p[1])) for p in out_pts])


def _fit_fillet_with_radius(str_pts, ptB, dB, radius, *, slot_width=None):
    """Fit a *radius* circular fillet peeling off *str_pts* onto ray *(ptB, dB)*.

    Returns ``(pts, ls, r_eff)`` or ``None`` if no valid fillet fits.
    """
    min_setback = 1.0 if slot_width is None else JUNCTION_MIN_CHORD_SLOTS * slot_width
    if len(str_pts) < 2:
        return None
    str_arr = [np.asarray(p, dtype=float) for p in str_pts]
    dB = np.asarray(dB, dtype=float)
    ptB = np.asarray(ptB, dtype=float)

    cum = 0.0
    hit = None
    for i in range(len(str_arr) - 1):
        p0, p1 = str_arr[i], str_arr[i + 1]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            continue
        u_seg = seg / seg_len
        denom = _cross2d(u_seg, dB)
        if abs(denom) > 1e-6:
            t_seg = _cross2d(ptB - p0, dB) / denom
            if -1e-6 <= t_seg <= seg_len + 1e-6:
                t_clamped = max(0.0, min(seg_len, t_seg))
                c_pt = p0 + t_clamped * u_seg
                dist_b = float(np.dot(ptB - c_pt, dB))
                if dist_b > 1e-3:
                    hit = (cum + t_clamped, c_pt, -u_seg, dist_b)
                    break
        cum += seg_len

    if hit is None:
        return None

    s_hit, c_pt, d_str, dist_b = hit
    sinAB = _cross2d(d_str, dB)
    cosAB = float(np.dot(d_str, dB))
    angle = float(np.arctan2(abs(sinAB), cosAB))
    tan_half = float(np.tan(angle / 2.0))
    if abs(sinAB) < 1e-6 or abs(tan_half) < 1e-6:
        return None
    setback = radius / tan_half
    eff_setback = min(setback, s_hit, dist_b)
    if eff_setback < min_setback:
        return None

    s_end = max(0.0, s_hit - eff_setback)
    prefix = [str_arr[0]]
    acc = 0.0
    endA = str_arr[0]
    u_end = -d_str
    for i in range(len(str_arr) - 1):
        p0, p1 = str_arr[i], str_arr[i + 1]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            continue
        if acc + seg_len >= s_end - 1e-9:
            frac = max(0.0, min(1.0, (s_end - acc) / seg_len))
            endA = p0 + frac * seg
            u_end = seg / seg_len
            if np.linalg.norm(endA - prefix[-1]) > 1e-6:
                prefix.append(endA)
            break
        prefix.append(p1)
        acc += seg_len

    denom2 = _cross2d(u_end, dB)
    if abs(denom2) < 1e-6:
        return None
    d_a = _cross2d(ptB - endA, dB) / denom2
    c_pt2 = endA + d_a * u_end
    d_b = float(np.dot(ptB - c_pt2, dB))
    if d_a <= 1e-3 or d_b <= 1e-3:
        return None

    d_str2 = -u_end
    sinAB2 = _cross2d(d_str2, dB)
    cosAB2 = float(np.dot(d_str2, dB))
    angle2 = float(np.arctan2(abs(sinAB2), cosAB2))
    tan_half2 = float(np.tan(angle2 / 2.0))
    if abs(sinAB2) < 1e-6 or abs(tan_half2) < 1e-6:
        return None
    setback2 = min(d_a, d_b)
    if setback2 < min_setback:
        return None
    r_eff = setback2 * tan_half2
    arc_start = endA if abs(setback2 - d_a) < 1e-3 else (c_pt2 + d_str2 * setback2)

    right = sinAB2 > 0
    if right:
        dAR = np.array([-d_str2[1], d_str2[0]])
        dBR = np.array([dB[1], -dB[0]])
        angleA = np.arctan2(-dAR[1], -dAR[0])
        angleB = np.arctan2(-dBR[1], -dBR[0])
        if angleB > angleA:
            angleB -= 2.0 * np.pi
    else:
        dAR = np.array([d_str2[1], -d_str2[0]])
        dBR = np.array([-dB[1], dB[0]])
        angleA = np.arctan2(-dAR[1], -dAR[0])
        angleB = np.arctan2(-dBR[1], -dBR[0])
        if angleB < angleA:
            angleB += 2.0 * np.pi
    if abs(angleA - angleB) > np.pi + 1e-3:
        return None

    centre = arc_start + r_eff * dAR
    steps = max(2, int(abs(angleA - angleB) * 4))
    angles = np.linspace(angleA, angleB, steps + 2)
    arc_pts = [centre + np.array([r_eff * np.cos(a), r_eff * np.sin(a)]) for a in angles]
    arc_pts[0] = arc_start

    pts = ([endA] + arc_pts if arc_start is not endA else arc_pts) + [ptB]
    ls = LineString(pts)
    if not ls.is_simple:
        return None
    return pts, ls, float(r_eff)


def fit_fillet_off_sibling(str_pts, ptB, dB, radius, *, slot_width=None):
    """Build a *radius* circular fillet peeling off sibling curve *str_pts* onto ray *(ptB, dB)*.

    *str_pts* must be oriented starting at the shared endpoint ``ptA``.
    Returns ``(pts, ls)`` or ``None`` if no valid fillet fits.
    """
    res = _fit_fillet_with_radius(str_pts, ptB, dB, radius, slot_width=slot_width)
    return res[:2] if res is not None else None


def _fit_non_crossing_bezier(ptA, dA, ptB, dB, obstacles, *, slot_width=None):
    """Find a smooth C1 cubic Bézier from *(ptA, -dA)* to *(ptB, dB)* avoiding *obstacles*."""
    min_chord = 1.0 if slot_width is None else JUNCTION_MIN_CHORD_SLOTS * slot_width
    endpoint_tol = (
        JUNCTION_ENDPOINT_TOL_MIN_M
        if slot_width is None
        else max(JUNCTION_ENDPOINT_TOL_MIN_M, JUNCTION_ENDPOINT_TOL_SLOTS * slot_width)
    )
    chord = ptB - ptA
    chord_len = float(np.linalg.norm(chord))
    if chord_len < min_chord:
        return None
    tA = -dA
    tB = dB
    best = None
    f_vals = (0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    f_pairs = sorted(
        ((f0, f1, (f0 - 0.35) ** 2 + (f1 - 0.35) ** 2) for f0 in f_vals for f1 in f_vals),
        key=lambda item: item[2],
    )
    for f0, f1, base_score in f_pairs:
        if best is not None and base_score >= best[0]:
            break
        p1 = ptA + (f0 * chord_len) * tA
        p2 = ptB - (f1 * chord_len) * tB
        pts = cubic_bezier_points(ptA, p1, p2, ptB, steps=14)
        ls = LineString(pts)
        ls_len = ls.length
        if ls_len / chord_len > 1.55:
            continue
        score = base_score + 0.5 * (ls_len / chord_len - 1.0)
        if best is not None and score >= best[0]:
            continue
        if not ls.is_simple:
            continue
        if _min_polyline_dot(pts) < 0.0:
            continue
        if any(
            curves_strictly_cross(ls, obs, endpoint_tol=endpoint_tol) or ls.crosses(obs)
            for obs in obstacles
        ):
            continue
        best = (score, pts, ls)
    if best is None:
        return None
    return best[1], best[2]


def are_non_crossing_at_node(graph, node, r1, o1, r2, o2):
    """Return True if curves *(node, r1) -> o1* and *(node, r2) -> o2* do not need to cross."""
    if o1 == o2:
        return True
    order = graph.nodes[node]["order"]
    if o1 not in order or o2 not in order:
        return False
    edge_data = graph.edges[fullEdge(node)]
    if r1 not in edge_data["offsets"] or r2 not in edge_data["offsets"]:
        return False
    off1 = edge_data["offsets"][r1]
    off2 = edge_data["offsets"][r2]
    if not firstNode(node):
        off1, off2 = -off1, -off2
    i1, i2 = order.index(o1), order.index(o2)
    return (i1 < i2 and off1 > off2) or (i1 > i2 and off1 < off2)


def target_curve_spacing(graph, node, r1, r2, config: LayoutConfig):
    """Return the nominal center-to-center spacing between *r1* and *r2* leaving *node*."""
    fe = fullEdge(node)
    edge_data = graph.edges[fe]
    sep = abs(edge_data["offsets"][r1] - edge_data["offsets"][r2])
    min_pair = 0.5 * (
        config.corridor_route_total_thickness(fe, r1)
        + config.corridor_route_total_thickness(fe, r2)
    )
    return min(sep, min_pair)


def junction_curve_radius(edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list, rA, rB, base_r):
    """Return corner radius for *(rA, rB)*, skipping nesting expansion when curves cross."""
    ia, ib = idxA.get(rA), idxB.get(rB)
    if ia is not None and ib is not None:
        crosses = any(
            (ia - idxA[oA]) * (ib - idxB[oB]) < 0
            for oA, oB in pair_list
            if oA in idxA and oB in idxB
        )
        if crosses:
            return base_r
    offsetA = abs(offsetA0 - edgeA["offsets"][rA])
    offsetB = abs(offsetB0 - edgeB["offsets"][rB])
    return base_r + min(offsetA, offsetB)


def curves_topologically_cross(info1, info2):
    """Return True if two curves on the same junction edge reverse relative route order."""
    seqA = list(info1["edgeA"]["sequence"])
    seqB = list(info1["edgeB"]["sequence"])
    if firstNode(info1["A"]) == firstNode(info1["B"]):
        seqB.reverse()
    r1a, r1b = info1["routeA"], info1["routeB"]
    r2a, r2b = info2["routeA"], info2["routeB"]
    if r1a not in seqA or r2a not in seqA or r1b not in seqB or r2b not in seqB:
        return False
    return (seqA.index(r1a) - seqA.index(r2a)) * (seqB.index(r1b) - seqB.index(r2b)) < 0


def curve_route_endpoints(info):
    """Return the two ``(node, route)`` corridor lane endpoints of junction curve *info*."""
    return ((info["A"], info["routeA"]), (info["B"], info["routeB"]))


def shares_route_endpoint(info1, info2):
    """Return True if *info1* and *info2* terminate at the same ``(node, route)`` lane endpoint."""
    ep1 = curve_route_endpoints(info1)
    ep2 = curve_route_endpoints(info2)
    return ep1[0] in ep2 or ep1[1] in ep2


def index_junction_curves(junc_curves):
    """Index *junc_curves* into ``(by_node_route, by_node, by_junc)`` adjacency tables."""
    by_node_route = {}
    by_node = {}
    by_junc = {}
    for key, info in junc_curves.items():
        edge = key[0]
        by_node_route.setdefault((info["A"], info["routeA"]), []).append(
            (key, info["B"], info["routeB"])
        )
        by_node_route.setdefault((info["B"], info["routeB"]), []).append(
            (key, info["A"], info["routeA"])
        )
        by_node.setdefault(info["A"], []).append(
            (key, info["routeA"], info["B"], info["routeB"])
        )
        by_node.setdefault(info["B"], []).append(
            (key, info["routeB"], info["A"], info["routeA"])
        )
        by_junc.setdefault(edge, []).append(key)
    return by_node_route, by_node, by_junc


def _expand_tortuous_bundle(built, dA, dB, angle, right, max_angle, *, slot_width=None):
    """Expand concentric arc radii uniformly into surplus leg setbacks when curves detour >1.45x."""
    if not built or any(fb for _, _, _, _, _, _, _, fb in built):
        return built
    min_chord = 1.0 if slot_width is None else JUNCTION_MIN_CHORD_SLOTS * slot_width
    sin_angle = abs(np.sin(angle))
    tan_half = np.tan(angle / 2.0)
    if sin_angle < np.sin(max_angle) or abs(tan_half) <= 1e-9 or abs(_cross2d(dA, dB)) <= 1e-9:
        return built
    ratios = []
    excesses = []
    for _, _, _, radius, ptA, ptB, pts, _ in built:
        chord = float(np.linalg.norm(ptB - ptA))
        if chord < min_chord:
            return built
        ratios.append(LineString(pts).length / chord)
        corner = intersection(ptA, dA, ptB, dB)
        if corner is None or not np.isfinite(corner).all():
            return built
        setback = radius / tan_half
        endA = corner + dA * setback
        endB = corner + dB * setback
        excesses.append(min(float(np.dot(endA - ptA, -dA)), float(np.dot(ptB - endB, dB))))
    max_ratio = max(ratios)
    min_excess = min(excesses)
    if max_ratio <= 1.45 or min_excess <= min_chord:
        return built
    extra = min_excess * tan_half
    expanded = []
    for rA, rB, is_il, radius, ptA, ptB, _, _ in built:
        new_r = radius + extra
        pts, fb = build_junction_points(
            ptA, dA, ptB, dB, new_r, right, angle, max_angle, slot_width=slot_width
        )
        if pts is None or fb:
            return built
        # Keep the nominal concentric radius so Pass-1 sibling filleting does
        # not inherit the tortuosity-expanded radius when peeling off a straight branch.
        expanded.append((rA, rB, is_il, radius, ptA, ptB, pts, fb))
    new_max_ratio = max(
        LineString(pts).length / float(np.linalg.norm(ptB - ptA))
        for _, _, _, _, ptA, ptB, pts, _ in expanded
    )
    return expanded if new_max_ratio < max_ratio - 1e-3 else built


def _directed_arc_sweep(a_start: float, a_end: float, direction: float) -> float:
    """Return the positive angular sweep from *a_start* to *a_end* turning in *direction* (+1 CCW, -1 CW)."""
    diff = a_end - a_start
    full_turn = _BIARC_CENTER_DIST_FACTOR * math.pi
    if direction > 0.0:
        while diff < 0.0:
            diff += full_turn
        while diff >= full_turn:
            diff -= full_turn
        return diff
    while diff > 0.0:
        diff -= full_turn
    while diff <= -full_turn:
        diff += full_turn
    return -diff


def _build_scurve_bundle(built, dA, dB, idxA, idxB, config: LayoutConfig):
    """Replace independent cubic Bézier S-curves in a non-crossing bundle with a concentric bi-arc.

    Independent Béziers steepen at mid-curve and pinch adjacent lanes to ~0.75x nominal spacing.
    An equal-radius tangent bi-arc through the bundle midpoint yields exact concentric circular
    half-arcs with constant ~1.0x perpendicular spacing across every route, landing exactly on
    each route's endpoint even when *dA* and *dB* differ slightly or offsets shift modestly.

    Return ``(built, chord_shortfall)``, where *chord_shortfall* is how much longer (measured
    along the tangent) a synthesized S-curve's chord must be to reach
    ``S_CURVE_TARGET_CHORD_ANGLE``, or 0 if it is long enough or nothing was synthesized.
    """
    if len(built) < 2 or not all(fb for _, _, _, _, _, _, _, fb in built):
        return built, 0.0
    if not all(rA in idxA and rB in idxB for rA, rB, _, _, _, _, _, _ in built):
        return built, 0.0
    for item1, item2 in combinations(built, 2):
        if (idxA[item1[0]] - idxA[item2[0]]) * (idxB[item1[1]] - idxB[item2[1]]) < 0:
            return built, 0.0

    tA = -np.asarray(dA, dtype=float)
    tB = np.asarray(dB, dtype=float)
    if float(np.dot(tA, tB)) < S_CURVE_MIN_TANGENT_DOT:
        return built, 0.0

    min_chord = JUNCTION_MIN_CHORD_SLOTS * config.standard_slot
    flatness_tol = JUNCTION_FLATNESS_TOL_SLOTS * config.standard_slot
    endpoint_tol = max(
        JUNCTION_ENDPOINT_TOL_MIN_M, JUNCTION_ENDPOINT_TOL_SLOTS * config.standard_slot
    )

    ptAs = [np.asarray(item[4], dtype=float) for item in built]
    ptBs = [np.asarray(item[5], dtype=float) for item in built]
    for pA, pB in zip(ptAs, ptBs):
        ch = pB - pA
        ch_len = float(np.linalg.norm(ch))
        if ch_len < min_chord:
            return built, 0.0
        u_ch = ch / ch_len
        if (
            float(np.dot(tA, u_ch)) <= S_CURVE_MIN_CHORD_DOT
            or float(np.dot(tB, u_ch)) <= S_CURVE_MIN_CHORD_DOT
        ):
            return built, 0.0

    nA = np.array([-tA[1], tA[0]], dtype=float)
    nB = np.array([-tB[1], tB[0]], dtype=float)
    baseA = np.mean(ptAs, axis=0)
    baseB = np.mean(ptBs, axis=0)
    if any(abs(float(np.dot(pA - baseA, tA))) > endpoint_tol for pA in ptAs):
        return built, 0.0
    if any(abs(float(np.dot(pB - baseB, tB))) > endpoint_tol for pB in ptBs):
        return built, 0.0

    chord = baseB - baseA
    crossA = _cross2d(tA, chord)
    crossB = _cross2d(tB, chord)
    if (
        abs(crossA) < flatness_tol
        and abs(crossB) < flatness_tol
    ) or crossA * crossB <= 0.0:
        return built, 0.0

    s0 = 1.0 if crossA > 0.0 else -1.0
    s1 = -s0
    m0 = s0 * nA
    m1 = s1 * nB
    v = m1 - m0
    a = float(np.dot(v, v)) - _BIARC_CENTER_DIST_FACTOR * _BIARC_CENTER_DIST_FACTOR
    b = _BIARC_CENTER_DIST_FACTOR * float(np.dot(chord, v))
    c = float(np.dot(chord, chord))
    if abs(a) < 1e-9:
        if b >= -1e-9:
            return built, 0.0
        radius_c = -c / b
    else:
        disc = b * b - (_BIARC_CENTER_DIST_FACTOR * _BIARC_CENTER_DIST_FACTOR) * a * c
        if disc < 0.0:
            return built, 0.0
        radius_c = (-b - math.sqrt(disc)) / (_BIARC_CENTER_DIST_FACTOR * a)
    if not math.isfinite(radius_c) or radius_c <= 1e-6:
        return built, 0.0

    c0 = baseA + radius_c * m0
    c1 = baseB + radius_c * m1
    diff_c = c1 - c0
    dist_c = float(np.linalg.norm(diff_c))
    if abs(dist_c - _BIARC_CENTER_DIST_FACTOR * radius_c) > 1e-4 * max(1.0, radius_c):
        return built, 0.0
    u_mid = diff_c / dist_c

    a0s = math.atan2(-m0[1], -m0[0])
    a0e = math.atan2(u_mid[1], u_mid[0])
    a1s = math.atan2(-u_mid[1], -u_mid[0])
    a1e = math.atan2(-m1[1], -m1[0])
    sweep0 = _directed_arc_sweep(a0s, a0e, s0)
    sweep1 = _directed_arc_sweep(a1s, a1e, s1)
    if not (
        0.0 < sweep0 <= S_CURVE_MAX_ARC_SWEEP
        and 0.0 < sweep1 <= S_CURVE_MAX_ARC_SWEEP
    ):
        return built, 0.0

    total_sweep = sweep0 + sweep1
    f_mid = sweep0 / total_sweep
    min_lane_r = S_CURVE_MIN_INNER_RADIUS_FRAC * config.min_radius
    steps0 = max(S_CURVE_MIN_ARC_STEPS, int(math.ceil(sweep0 / S_CURVE_ARC_STEP_RAD)))
    steps1 = max(S_CURVE_MIN_ARC_STEPS, int(math.ceil(sweep1 / S_CURVE_ARC_STEP_RAD)))

    offsets_ab = [
        (float(np.dot(pA - baseA, nA)), float(np.dot(pB - baseB, nB)))
        for pA, pB in zip(ptAs, ptBs)
    ]
    for offA, offB in offsets_ab:
        off_mid = offA + f_mid * (offB - offA)
        if min(
            radius_c - s0 * offA,
            radius_c - s0 * off_mid,
            radius_c - s1 * off_mid,
            radius_c - s1 * offB,
        ) < min_lane_r:
            return built, 0.0

    rebuilt = []
    for (rA, rB, is_il, radius, ptA, ptB, _, used_fallback), (offA, offB) in zip(
        built, offsets_ab
    ):
        off_mid = offA + f_mid * (offB - offA)
        pts = []
        for idx in range(steps0 + 1):
            frac = idx / steps0
            ang = a0s + s0 * frac * sweep0
            off = offA + (frac * f_mid) * (offB - offA)
            rad = radius_c - s0 * off
            pts.append(c0 + rad * np.array([math.cos(ang), math.sin(ang)]))
        for idx in range(1, steps1 + 1):
            frac = idx / steps1
            ang = a1s + s1 * frac * sweep1
            off = off_mid + frac * (offB - off_mid)
            rad = radius_c - s1 * off
            pts.append(c1 + rad * np.array([math.cos(ang), math.sin(ang)]))
        pts[0] = ptA
        pts[-1] = ptB
        if len(pts) > 2 and _max_chord_deviation(pts) < flatness_tol:
            pts = [ptA, ptB]
        rebuilt.append((rA, rB, is_il, radius, ptA, ptB, pts, used_fallback))
    along = float(np.dot(chord, tA))
    shortfall = abs(crossA) / math.tan(S_CURVE_TARGET_CHORD_ANGLE) - along
    return rebuilt, max(0.0, shortfall)


def _is_turn(info, max_angle):
    """Return True if *info* is a same-route filleted turn between two corridors."""
    return (
        not info["is_interline"]
        and not info["used_fallback"]
        and abs(_cross2d(info["dA"], info["dB"])) >= math.sin(max_angle)
    )


def _keep_turns_matched(junc_curves, nominal, max_angle):
    """Undo tortuosity expansion where it would mismatch the other side of a branch.

    *nominal* maps a junction edge to its ``{curve key: points}`` before expansion. A junction
    edge keeps its nominal radius when every one of its curves turns into a lane that another,
    unexpanded turn of the same route also turns into.
    """
    tight_ends = {
        (info[end], info[route])
        for key, info in junc_curves.items()
        if key[0] not in nominal and _is_turn(info, max_angle)
        for end, route in (("A", "routeA"), ("B", "routeB"))
    }
    for curves in nominal.values():
        if all(
            (junc_curves[k]["A"], junc_curves[k]["routeA"]) in tight_ends
            or (junc_curves[k]["B"], junc_curves[k]["routeB"]) in tight_ends
            for k in curves
        ):
            for k, pts in curves.items():
                junc_curves[k]["pts"], junc_curves[k]["ls"] = pts, LineString(pts)


def _turn_lead(info, side):
    """Return ``(distance, straight)`` from a turn's corridor end to where its fillet begins.

    *straight* is False when the turn does not leave that end along its own lane (branch-crossing
    resolution filleted it off the straight-through curve), so the distance comes from the corner
    where the two lanes meet.
    """
    pts = list(info["pts"]) if side == 0 else list(info["pts"])[::-1]
    end, other = ("A", "B") if side == 0 else ("B", "A")
    pt, d = info["pt" + end], info["d" + end]
    if len(pts) <= 2:
        return 0.0, True
    step = pts[1] - pt
    if abs(_cross2d(step, d)) <= JUNCTION_LINE_TOL_MIN_M:
        return max(0.0, float(np.dot(step, -d))), True
    corner = intersection(pt, d, info["pt" + other], info["d" + other])
    angle = math.atan2(abs(_cross2d(d, info["d" + other])), float(np.dot(d, info["d" + other])))
    if corner is None or not np.isfinite(corner).all():
        return 0.0, False
    setback = info["radius"] / math.tan(angle * _HALF_FACTOR)
    return max(0.0, float(np.dot(corner - pt, -d)) - setback), False


def _move_turn_end(info, side, new_pt, moved, config: LayoutConfig):
    """Restart one end of a turn at *new_pt*, *moved* metres along its lane toward the node."""
    end = "AB"[side]
    pt, d = info["pt" + end], info["d" + end]
    _, straight = _turn_lead(info, side)
    info["pt" + end] = new_pt
    if straight:
        pts = list(info["pts"]) if side == 0 else list(info["pts"])[::-1]
        rest = [
            q for q in pts[1:-1]
            if float(np.dot(q - pt, -d)) > moved + JUNCTION_LINE_TOL_MIN_M
            or abs(_cross2d(q - pt, d)) > JUNCTION_LINE_TOL_MIN_M
        ]
        pts = [new_pt, *rest, pts[-1]]
        pts = pts if side == 0 else pts[::-1]
    else:
        sin_ab = _cross2d(info["dA"], info["dB"])
        angle = math.atan2(abs(sin_ab), float(np.dot(info["dA"], info["dB"])))
        pts, _ = build_junction_points(
            info["ptA"], info["dA"], info["ptB"], info["dB"], info["radius"], sin_ab > 0,
            angle, config.max_angle, slot_width=config.standard_slot,
        )
    info["pts"], info["ls"] = pts, LineString(pts)


def _fit_turn_off_through(info, side, through_pts, config: LayoutConfig):
    """Redraw a turn to follow *through_pts* from their shared end, then fillet off them."""
    far = "BA"[side]
    fitted = fit_fillet_off_sibling(
        through_pts, info["pt" + far], info["d" + far], info["radius"],
        slot_width=config.standard_slot,
    )
    if fitted is None:
        return
    pts = fitted[0] if side == 0 else fitted[0][::-1]
    info["pts"], info["ls"] = pts, LineString(pts)


def align_branch_points(junc_curves, seg_geoms, config: LayoutConfig, station_points=()):
    """Fork a route where its turn begins, not where its corridor was trimmed.

    A route that both turns and continues straight at a junction is carried along its own lane
    up to the start of the turn's fillet, and only then shifts sideways into the lane it
    continues in. Adjusts *junc_curves* in place and returns the corridor lanes that changed, as
    ``{(corridor edge, route): geometry}``.
    """
    turns, throughs = {}, []
    through_count = {}
    min_dot = math.cos(config.max_angle)
    for info in junc_curves.values():
        if info["is_interline"]:
            continue
        ends = ((info["A"], info["routeA"]), (info["B"], info["routeB"]))
        if _is_turn(info, config.max_angle):
            for side, end in enumerate(ends):
                turns.setdefault(end, []).append((info, side))
        elif float(np.dot(info["dA"], info["dB"])) < -min_dot:
            throughs.append(info)
            for end in ends:
                through_count[end] = through_count.get(end, 0) + 1

    def _side(info, side):
        name = "AB"[side]
        return info[name], info["route" + name], info["pt" + name], info["d" + name]

    def _oriented(info, side):
        return list(info["pts"]) if side == 0 else list(info["pts"])[::-1]

    min_keep = config.standard_slot
    taper_len = TAPER_LENGTH_PX * config.pixel_size
    # Straight-through curves between the same two corridors, which shift sideways together.
    bundles = {}
    for info in throughs:
        sides = [_side(info, 0), _side(info, 1)]
        if any(through_count[(node, route)] > 1 for node, route, _, _ in sides):
            continue
        if any((fullEdge(node), route) not in seg_geoms for node, route, _, _ in sides):
            continue
        pair = frozenset(fullEdge(node) for node, _, _, _ in sides)
        bundles.setdefault(pair, []).append((info, sides))

    lanes = {}
    for members in bundles.values():
        # The wider trunk is held; only a fork off a wider trunk draws two visibly separate
        # lines. Each member's lead is how far up the held lane its turn begins.
        trunk, forked = None, []
        for info, sides in members:
            widths = [
                config.corridor_route_line_thickness(fullEdge(node), route)
                for node, route, _, _ in sides
            ]
            if widths[0] == widths[1]:
                continue
            held = 0 if widths[0] > widths[1] else 1
            node, route, pt, d = sides[held]
            lead = min(
                (_turn_lead(turn, side)[0] for turn, side in turns.get((node, route), ())),
                default=0.0,
            )
            if lead >= config.standard_slot:
                trunk = trunk or fullEdge(node)
                forked.append(lead)
        if trunk is None or any(
            math.dist(pt, station) < BRANCH_STATION_CLEARANCE_M
            for _, sides in members
            for _, _, pt, _ in sides
            for station in station_points
        ):
            continue

        ordered = []
        for info, sides in members:
            held = 0 if fullEdge(sides[0][0]) == trunk else 1
            (_, _, pt_h, d_h), (_, _, pt_o, _) = sides[held], sides[1 - held]
            span = float(np.dot(pt_o - pt_h, -d_h))
            lateral = abs(_cross2d(pt_o - pt_h, d_h))
            ordered.append((info, sides, held, span, lateral))
        # Every member stays parallel until past the last fork, then all narrow over the same
        # stretch.
        shift_start = max(forked)
        shift_len = max(
            BRANCH_SHIFT_MIN_TAPERS * taper_len,
            BRANCH_SHIFT_LENGTH_PER_LATERAL * max(member[4] for member in ordered),
        )
        for info, sides, held, span, _ in ordered:
            other = 1 - held
            node_h, route_h, pt_h, d_h = sides[held]
            node_o, route_o, pt_o, d_o = sides[other]
            key_h, key_o = (fullEdge(node_h), route_h), (fullEdge(node_o), route_o)
            lane_h = lanes.get(key_h, seg_geoms[key_h])
            lane_o = lanes.get(key_o, seg_geoms[key_o])
            leads = [
                min(
                    (_turn_lead(turn, side)[0] for turn, side in turns.get((node, route), ())),
                    default=0.0,
                )
                for node, route, _, _ in sides
            ]

            # Distance the other lane end moves away from the node (negative: toward it).
            retreat = shift_start + shift_len - span
            retreat = min(retreat, max(0.0, lane_o.length - min_keep))
            if leads[other] >= config.standard_slot:
                retreat = max(retreat, -leads[other])
            else:
                retreat = max(retreat, 0.0)
            start = max(0.0, min(shift_start, span + retreat - taper_len))
            hold = min(leads[held], start)
            if hold < config.standard_slot:
                hold = 0.0

            new_h = pt_h - hold * d_h
            bend = pt_h - max(hold, start) * d_h
            new_o = pt_o + retreat * d_o
            handle = float(np.linalg.norm(new_o - bend)) * BRANCH_SHIFT_HANDLE_CHORDS
            shift = list(
                cubic_bezier_points(bend, bend - handle * d_h, new_o - handle * d_o, new_o)
            )
            if start > hold:
                shift.insert(0, new_h)
            info["pts"] = shift if held == 0 else shift[::-1]
            info["ls"] = LineString(info["pts"])

            # Held lane runs on to the fork.
            if hold > 0.0:
                coords = list(lane_h.coords)
                if firstNode(node_h):
                    coords.insert(0, tuple(new_h))
                else:
                    coords.append(tuple(new_h))
                lanes[key_h] = LineString(coords)

            if retreat > 0.0:
                start, stop = (
                    (retreat, lane_o.length)
                    if firstNode(node_o)
                    else (0.0, lane_o.length - retreat)
                )
                lane = substring(lane_o, start, stop)
                new_o = np.array(lane.coords[0 if firstNode(node_o) else -1])
            else:
                coords = list(lane_o.coords)
                if retreat < 0.0:
                    if firstNode(node_o):
                        coords.insert(0, tuple(new_o))
                    else:
                        coords.append(tuple(new_o))
                lane = LineString(coords)
            lanes[key_o] = lane

            for (node, route, pt, d), new_pt in ((sides[held], new_h), (sides[other], new_o)):
                moved = float(np.dot(new_pt - pt, -d))
                for turn, side in turns.get((node, route), ()):
                    _move_turn_end(turn, side, new_pt, moved, config)
            info["pt" + "AB"[held]] = new_h
            info["pt" + "AB"[other]] = new_o
            # A turn from the far side rides the shifted line and leaves it beside the junction,
            # rather than running on down its old lane into the next fork.
            shifted = _oriented(info, other)
            for turn, side in turns.get((node_o, route_o), ()):
                _fit_turn_off_through(turn, side, shifted, config)
    return lanes


def build_junction_curves(graph, node_points, node_dirs, config: LayoutConfig):
    """Build initial junction curves keyed by ``(edge, route_or_pair)``."""
    junc_curves = {}
    nominal = {}
    for edge in graph.edges:
        if not graph.edges[edge]["junction"]:
            continue
        A, B = edge
        if A not in node_points or B not in node_points:
            continue
        current_edge = graph.edges[edge]
        edgeA = graph.edges[fullEdge(A)]
        edgeB = graph.edges[fullEdge(B)]
        seqA = list(edgeA["sequence"])
        seqB = list(edgeB["sequence"])
        if firstNode(A) == firstNode(B):
            seqB.reverse()
        dA = node_dirs[A]
        dB = node_dirs[B]
        sinAB = _cross2d(dA, dB)
        cosAB = np.dot(dA, dB)
        angle = np.arctan2(abs(sinAB), cosAB)
        right = sinAB > 0
        if right and firstNode(A) or not right and not firstNode(A):
            seqA.reverse()
            seqB.reverse()
        raw_pairs = [
            (rA, rB, is_il)
            for rA, rB, is_il in junction_route_pairs(current_edge, A, B)
            if rA in edgeA["offsets"] and rB in edgeB["offsets"]
        ]
        if not raw_pairs:
            continue
        rA_set = {rA for rA, _, _ in raw_pairs}
        rB_set = {rB for _, rB, _ in raw_pairs}
        routesA = [r for r in seqA if r in rA_set]
        routesB = [r for r in seqB if r in rB_set]
        if not routesA or not routesB:
            continue
        offsetA0 = edgeA["offsets"][routesA[0]]
        offsetB0 = edgeB["offsets"][routesB[0]]
        base_r = config.min_radius + current_edge.get("extra_radius", 0.0)
        idxA = {r: i for i, r in enumerate(routesA)}
        idxB = {r: i for i, r in enumerate(routesB)}
        pair_list = [(rA, rB) for rA, rB, _ in raw_pairs]
        built = []
        for rA, rB, is_il in raw_pairs:
            if rA not in node_points[A] or rB not in node_points[B]:
                continue
            radius = junction_curve_radius(
                edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list, rA, rB, base_r
            )
            ptA = np.array(node_points[A][rA])
            ptB = np.array(node_points[B][rB])
            pts, used_fallback = build_junction_points(
                ptA, dA, ptB, dB, radius, right, angle, config.max_angle,
                slot_width=config.standard_slot,
            )
            if pts is None:
                continue
            built.append((rA, rB, is_il, radius, ptA, ptB, pts, used_fallback))
        built, chord_shortfall = _build_scurve_bundle(built, dA, dB, idxA, idxB, config)
        unexpanded = built
        built = _expand_tortuous_bundle(
            built, dA, dB, angle, right, config.max_angle, slot_width=config.standard_slot
        )
        for rA, rB, is_il, radius, ptA, ptB, pts, used_fallback in built:
            curve_key = (edge, (rA, rB) if is_il else rA)
            junc_curves[curve_key] = {
                "pts": pts,
                "ls": LineString(pts),
                "used_fallback": used_fallback,
                "radius": float(radius),
                "A": A,
                "B": B,
                "routeA": rA,
                "routeB": rB,
                "is_interline": is_il,
                "ptA": ptA,
                "ptB": ptB,
                "dA": dA,
                "dB": dB,
                "edgeA": edgeA,
                "edgeB": edgeB,
                "n_routes": len(raw_pairs),
                "chord_shortfall": chord_shortfall,
            }
        if any(a[6] is not b[6] for a, b in zip(unexpanded, built)):
            nominal[edge] = {
                (edge, (rA, rB) if is_il else rA): pts
                for rA, rB, is_il, _, _, _, pts, _ in unexpanded
            }
    _keep_turns_matched(junc_curves, nominal, config.max_angle)
    return junc_curves


def _endpoints_forward(pts, tA, tB, min_dot=0.5):
    """Return True if *pts* starts along *tA* and finishes along *tB* without kinks."""
    if len(pts) < 2:
        return False
    v0 = np.asarray(pts[1], dtype=float) - np.asarray(pts[0], dtype=float)
    v1 = np.asarray(pts[-1], dtype=float) - np.asarray(pts[-2], dtype=float)
    n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
    if n0 < 1e-9 or n1 < 1e-9:
        return False
    return float(np.dot(v0 / n0, tA)) > min_dot and float(np.dot(v1 / n1, tB)) > min_dot


def _pair_target_spacing(graph, info1, info2, config: LayoutConfig):
    """Return minimum nominal spacing expected between same-junction curves *info1* and *info2*."""
    reqs = []
    for node_k, route_k in (("A", "routeA"), ("B", "routeB")):
        node = info1[node_k]
        r1, r2 = info1[route_k], info2[route_k]
        fe = fullEdge(node)
        offsets = graph.edges[fe].get("offsets", {}) if graph.has_edge(*fe) else {}
        if r1 != r2 and r1 in offsets and r2 in offsets:
            reqs.append(target_curve_spacing(graph, node, r1, r2, config))
    return min(reqs) if reqs else 0.0


def _target_fillet_radius(graph, by_junc, junc_curves, k_adj, config: LayoutConfig):
    """Return nominal corner radius for *k_adj*, inferring concentric offset if absent."""
    info = junc_curves[k_adj]
    if "radius" in info:
        return float(info["radius"])
    edge_adj = k_adj[0]
    edgeA, edgeB = info["edgeA"], info["edgeB"]
    base_r = config.min_radius + (
        graph.edges[edge_adj].get("extra_radius", 0.0) if graph.has_edge(*edge_adj) else 0.0
    )
    peers = [junc_curves[k] for k in by_junc.get(edge_adj, ())]
    seqA = list(edgeA.get("sequence", ()))
    seqB = list(edgeB.get("sequence", ()))
    if firstNode(info["A"]) == firstNode(info["B"]):
        seqB.reverse()
    right = _cross2d(info["dA"], info["dB"]) > 0
    if right and firstNode(info["A"]) or not right and not firstNode(info["A"]):
        seqA.reverse()
        seqB.reverse()
    pair_list = [(p["routeA"], p["routeB"]) for p in peers]
    rA_set = {rA for rA, _ in pair_list}
    rB_set = {rB for _, rB in pair_list}
    routesA = [r for r in seqA if r in rA_set]
    routesB = [r for r in seqB if r in rB_set]
    if (
        not routesA
        or not routesB
        or info["routeA"] not in edgeA.get("offsets", {})
        or info["routeB"] not in edgeB.get("offsets", {})
    ):
        return float(base_r)
    offsetA0 = edgeA["offsets"][routesA[0]]
    offsetB0 = edgeB["offsets"][routesB[0]]
    idxA = {r: i for i, r in enumerate(routesA)}
    idxB = {r: i for i, r in enumerate(routesB)}
    return float(
        junction_curve_radius(
            edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list,
            info["routeA"], info["routeB"], base_r,
        )
    )


def _fillet_preserves_bundle(
    graph, junc_curves, by_junc, by_node, k_adj, k_sib, shared_node, fillet_res, target_r, config
):
    """Validate candidate Pass-1 fillet against target radius, crossing invariants, and bundle clearance."""
    fillet_pts, fillet_ls, r_eff = fillet_res
    info = junc_curves[k_adj]
    info_sib = junc_curves[k_sib]
    edge_adj = k_adj[0]
    if target_r > config.min_radius + 1e-3 and r_eff < target_r * 0.9:
        return False

    tail_pts = fillet_pts[1:] if shared_node == info["A"] else fillet_pts[:-1]
    fillet_tail = LineString(tail_pts) if len(tail_pts) >= 2 else fillet_ls
    if fillet_tail.crosses(info_sib["ls"]):
        return False

    endpoint_tol = max(
        JUNCTION_ENDPOINT_TOL_MIN_M, JUNCTION_ENDPOINT_TOL_SLOTS * config.standard_slot
    )
    line_tol = max(JUNCTION_LINE_TOL_MIN_M, JUNCTION_LINE_TOL_SLOTS * config.standard_slot)
    for k_other in by_junc.get(edge_adj, ()):
        if k_other == k_adj:
            continue
        other_info = junc_curves[k_other]
        if curves_topologically_cross(info, other_info):
            continue
        other_ls = other_info["ls"]
        if curves_strictly_cross(fillet_ls, other_ls, endpoint_tol=endpoint_tol):
            return False
        req = _pair_target_spacing(graph, info, other_info, config)
        old_dist = info["ls"].distance(other_ls)
        if req > 1e-6 and fillet_ls.distance(other_ls) < min(old_dist, req) * 0.9:
            return False

    same_junc_keys = set(by_junc.get(edge_adj, ()))
    for end_node, _ in curve_route_endpoints(info):
        for k_node, _, _, _ in by_node.get(end_node, ()):
            if k_node in (k_adj, k_sib) or k_node in same_junc_keys:
                continue
            other_info = junc_curves[k_node]
            other_ls = other_info["ls"]
            # Two same-route branches merging collinearly onto their shared leg form a clean
            # symmetric Y-fillet even if floating-point rounding causes collinear crossings.
            if shares_route_endpoint(info, other_info):
                pt_end = info["ptA"] if end_node == info["A"] else info["ptB"]
                d_end = info["dA"] if end_node == info["A"] else info["dB"]
                if _intersection_on_line(
                    fillet_ls.intersection(other_ls), pt_end, d_end, tol=line_tol
                ):
                    continue
            if not curves_strictly_cross(
                info["ls"], other_ls, endpoint_tol=endpoint_tol
            ) and curves_strictly_cross(
                fillet_ls, other_ls, endpoint_tol=endpoint_tol
            ):
                return False
    return True


def resolve_branch_crossings(graph, junc_curves, seg_geoms, config: LayoutConfig):
    """Adjust colliding sibling branch junctions so same-route branches diverge smoothly."""
    slot_width = config.standard_slot
    endpoint_tol = max(JUNCTION_ENDPOINT_TOL_MIN_M, JUNCTION_ENDPOINT_TOL_SLOTS * slot_width)
    min_chord = JUNCTION_MIN_CHORD_SLOTS * slot_width
    by_node_route, by_node, by_junc = index_junction_curves(junc_curves)

    filleted = set()
    fillet_hosts = set()
    for (shared_node, _), inc in by_node_route.items():
        if len(inc) < 2:
            continue
        for (k1, _, _), (k2, _, _) in combinations(inc, 2):
            if not curves_strictly_cross(
                junc_curves[k1]["ls"], junc_curves[k2]["ls"], endpoint_tol=endpoint_tol
            ):
                continue
            for k_adj, k_other_pair in ((k1, k2), (k2, k1)):
                info = junc_curves[k_adj]
                info_sib = junc_curves[k_other_pair]
                if info["used_fallback"] or not info_sib["used_fallback"]:
                    continue
                target_r = _target_fillet_radius(graph, by_junc, junc_curves, k_adj, config)
                str_pts = (
                    info_sib["pts"]
                    if shared_node == info_sib["A"]
                    else list(reversed(info_sib["pts"]))
                )
                if shared_node == info["A"]:
                    fillet_res = _fit_fillet_with_radius(
                        str_pts, info["ptB"], info["dB"], target_r, slot_width=slot_width
                    )
                elif shared_node == info["B"]:
                    fillet_res = _fit_fillet_with_radius(
                        str_pts, info["ptA"], info["dA"], target_r, slot_width=slot_width
                    )
                    if fillet_res is not None:
                        rev_pts = list(reversed(fillet_res[0]))
                        fillet_res = (rev_pts, LineString(rev_pts), fillet_res[2])
                else:
                    fillet_res = None
                if fillet_res is None:
                    continue
                own_obstacles = []
                for end_node, end_route in (
                    (info["A"], info["routeA"]),
                    (info["B"], info["routeB"]),
                ):
                    own_seg = (fullEdge(end_node), end_route)
                    if own_seg in seg_geoms:
                        own_obstacles.append(seg_geoms[own_seg])
                if any(
                    curves_strictly_cross(fillet_res[1], obs, endpoint_tol=endpoint_tol)
                    for obs in own_obstacles
                ):
                    continue
                if _fillet_preserves_bundle(
                    graph, junc_curves, by_junc, by_node,
                    k_adj, k_other_pair, shared_node, fillet_res, target_r, config,
                ):
                    info["pts"], info["ls"] = fillet_res[0], fillet_res[1]
                    info["used_fallback"] = False
                    filleted.add(k_adj)
                    fillet_hosts.add(k_other_pair)
                    break

    for (_, _), inc in by_node_route.items():
        if len(inc) < 2:
            continue
        for (k1, _, _), (k2, _, _) in combinations(inc, 2):
            if k1 in filleted or k2 in filleted:
                continue
            if not curves_strictly_cross(
                junc_curves[k1]["ls"], junc_curves[k2]["ls"], endpoint_tol=endpoint_tol
            ):
                continue
            order = sorted(
                (k1, k2),
                key=lambda k: (
                    junc_curves[k]["n_routes"],
                    0 if junc_curves[k]["used_fallback"] else 1,
                ),
            )
            for k_adj in order:
                info = junc_curves[k_adj]
                edge_adj = k_adj[0]
                obstacles = []
                for end_node, end_route in (
                    (info["A"], info["routeA"]),
                    (info["B"], info["routeB"]),
                ):
                    own_seg = (fullEdge(end_node), end_route)
                    if own_seg in seg_geoms:
                        obstacles.append(seg_geoms[own_seg])
                    for k_sib, o_sib, ro_sib in by_node_route.get((end_node, end_route), ()):
                        if k_sib != k_adj:
                            obstacles.append(junc_curves[k_sib]["ls"])
                        sib_seg = (fullEdge(o_sib), ro_sib)
                        if sib_seg in seg_geoms:
                            obstacles.append(seg_geoms[sib_seg])
                for k_other in by_junc.get(edge_adj, ()):
                    if k_other != k_adj and not curves_topologically_cross(
                        info, junc_curves[k_other]
                    ):
                        obstacles.append(junc_curves[k_other]["ls"])
                fitted = _fit_non_crossing_bezier(
                    info["ptA"], info["dA"], info["ptB"], info["dB"], obstacles,
                    slot_width=slot_width,
                )
                if fitted is not None:
                    info["pts"], info["ls"] = fitted
                    info["used_fallback"] = True
                    break

    same_junc_guards = {}
    for edge_adj, ks in by_junc.items():
        for k_adj in ks:
            info = junc_curves[k_adj]
            guards = []
            for k_other in ks:
                if k_other == k_adj:
                    continue
                other_info = junc_curves[k_other]
                if curves_strictly_cross(info["ls"], other_info["ls"], endpoint_tol=endpoint_tol):
                    continue
                req = _pair_target_spacing(graph, info, other_info, config)
                init_dist = info["ls"].distance(other_info["ls"])
                min_keep = min(init_dist, req) * 0.75 if req > 1e-6 else init_dist * 0.75
                if min_keep > 1e-6:
                    guards.append((k_other, min_keep))
            if guards:
                same_junc_guards[k_adj] = guards

    for _ in range(3):
        moved = False
        for k_adj, info in junc_curves.items():
            if (
                not info["used_fallback"]
                or k_adj in fillet_hosts
                or info.get("n_routes", 1) > 1
            ):
                continue
            refs = []
            seen_refs = set()
            has_branch_ref = False
            for end_node, end_route, opp_node in (
                (info["A"], info["routeA"], info["B"]),
                (info["B"], info["routeB"], info["A"]),
            ):
                seq = graph.edges[fullEdge(end_node)]["sequence"]
                if end_route not in seq:
                    continue
                idx = seq.index(end_route)
                for k_other, r_other, o_other, _ in by_node.get(end_node, ()):
                    if k_other == k_adj or r_other == end_route or k_other in seen_refs:
                        continue
                    if r_other not in seq or abs(seq.index(r_other) - idx) != 1:
                        continue
                    if o_other == opp_node:
                        if curves_topologically_cross(info, junc_curves[k_other]):
                            continue
                    elif not are_non_crossing_at_node(
                        graph, end_node, end_route, opp_node, r_other, o_other
                    ):
                        continue
                    else:
                        has_branch_ref = True
                    seen_refs.add(k_other)
                    refs.append(
                        (
                            junc_curves[k_other]["ls"],
                            target_curve_spacing(graph, end_node, end_route, r_other, config),
                        )
                    )
            if not refs or not has_branch_ref:
                continue
            cur_min_ratio = min(
                info["ls"].distance(ref_ls) / sep for ref_ls, sep in refs if sep > 1e-6
            )
            if cur_min_ratio >= 0.92:
                continue
            sibling_obs = [
                junc_curves[k_sib]["ls"]
                for end_node, end_route in (
                    (info["A"], info["routeA"]),
                    (info["B"], info["routeB"]),
                )
                for k_sib, _, _ in by_node_route.get((end_node, end_route), ())
                if k_sib != k_adj
            ]
            guards = [
                (junc_curves[k_other]["ls"], min_keep)
                for k_other, min_keep in same_junc_guards.get(k_adj, ())
                if k_other not in seen_refs
            ]
            ptA, dA, ptB, dB = info["ptA"], info["dA"], info["ptB"], info["dB"]
            chord_len = float(np.linalg.norm(ptB - ptA))
            if chord_len < min_chord:
                continue
            tA, tB = -dA, dB
            cur_min_dot = _min_polyline_dot(info["pts"])
            cur_min_r = _min_polyline_radius(info["pts"])
            min_allowed_dot = max(0.2, cur_min_dot - 0.015)
            min_allowed_r = min(cur_min_r * 0.70, config.min_radius * 0.70)
            is_s_bend = float(np.dot(tA, tB)) > 0.7
            best = None
            if is_s_bend:
                handles = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
            else:
                handles = (
                    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                    0.55, 0.65, 0.75, 0.85,
                )
            for f0 in handles:
                p1 = ptA + (f0 * chord_len) * tA
                for f1 in handles:
                    if is_s_bend and max(f0, f1) > 2.2 * min(f0, f1):
                        continue
                    p2 = ptB - (f1 * chord_len) * tB
                    pts = cubic_bezier_points(ptA, p1, p2, ptB, steps=14)
                    ls = LineString(pts)
                    if not ls.is_simple or ls.length / chord_len > 1.35:
                        continue
                    if _min_polyline_dot(pts) < min_allowed_dot or not _endpoints_forward(pts, tA, tB):
                        continue
                    if _min_polyline_radius(pts) < min_allowed_r:
                        continue
                    if any(
                        curves_strictly_cross(ls, obs, endpoint_tol=endpoint_tol)
                        or ls.crosses(obs)
                        for obs in sibling_obs
                    ):
                        continue
                    if any(
                        curves_strictly_cross(ls, g_ls, endpoint_tol=endpoint_tol)
                        or ls.distance(g_ls) < min_keep
                        for g_ls, min_keep in guards
                    ):
                        continue
                    min_ratio = min(
                        ls.distance(ref_ls) / sep for ref_ls, sep in refs if sep > 1e-6
                    )
                    if min_ratio <= cur_min_ratio + 0.03:
                        continue
                    deficit = max(0.0, 1.0 - min_ratio)
                    score = deficit * 100.0 + (f0 - 0.35) ** 2 + (f1 - 0.35) ** 2
                    if best is None or score < best[0]:
                        best = (score, pts, ls)
            if best is not None:
                info["pts"], info["ls"] = best[1], best[2]
                moved = True
        if not moved:
            break
