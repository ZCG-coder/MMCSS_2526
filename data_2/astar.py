import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rasterio
from rasterio.transform import rowcol, xy
from skimage.graph import MCP_Geometric

try:
    from scipy.ndimage import label as cc_label
except Exception:
    cc_label = None

# ============================================================
# Inputs
# ============================================================
OBSTACLE_TIF = "data_2/derived/final_obstacle_with_rfz_wall_res30m.tif"  # A: terrain (MSL) + RFZ walls
TARGETS_TIF = "data_2/derived/targets_valid_mask.tif"  # target mask

# ============================================================
# Outputs
# ============================================================
OUT_DIR = "data_2/export"
OUT_GEXF = os.path.join(
    OUT_DIR, "scan_missions_within15km_under2967s_v4_fov145_ov40_cl40.gexf"
)
OUT_PNG = os.path.join(OUT_DIR, "scan_missions_within15km_under2967s_v4_TRUE_PATHS.png")

# ============================================================
# Constraints
# ============================================================
RFZ_WALL_M = 1e6
MAX_RADIUS_M = 15_000.0
MAX_MISSION_TIME_S = 2933.0

# Clearance (AGL min) in meters
CLEARANCE_M = 40.0

# ============================================================
# Sensor model
# ============================================================
FOV_DEG = 145.0
OVERLAP = 0.40  # ~40% overlap
SCAN_AXIS = "row"  # "row" or "col"
MIN_LINE_PIXELS = 3

# ============================================================
# Speeds / yaw (time model)
# ============================================================
V_MAX = 23.0
V_SCAN = 23.0
YAW_RATE_DEG_S = 50.0
OMEGA_MAX = math.radians(YAW_RATE_DEG_S)

# For simplicity/consistency with "constant MSL cruise", we do NOT add vertical time.
INCLUDE_TRAVEL_YAW = True
INCLUDE_SCAN_YAW = False  # optional; scan time dominated by distance

# ============================================================
# Endpoint selection
# ============================================================
SNAP_RADIUS = 30
MAX_ENDPOINTS_PER_COMP = 60  # bounds runtime

# ============================================================
# Origins (lon, lat) EPSG:4326
# ============================================================
ORIGINS = [
    ("333 Java Road, North Point", 114.208345, 22.292170),
    ("130 Hennessy Road, Wan Chai", 114.172800, 22.277140),
    ("11 Hoi Ting Road, Yau Ma Tei", 114.1611528, 22.3133717),
    ("38 Pier Road, Central", 114.155024, 22.286587),
    ("3 Pik Fung Road, Fanling", 114.138276, 22.494580),
    ("1 Sheung Wo Che Road, Sha Tin", 114.1868988, 22.3855247),
    ("34 Chan Man Street, Sai Kung", 114.2721408, 22.3822716),
    ("1 Ting Kok Road, Tai Po, New Territories", 114.1643734, 22.4508456),
    ("174-208 Castle Peak Road, Tsuen Wan", 114.1187603, 22.3725982),
    ("38 Sai Lau Kok Road, Tsuen Wan", 114.1153388, 22.3744696),
    ("1 Tuen Hi Road, Tuen Mun", 113.9756601, 22.3903651),
    ("2 Kiu Lok Square, Yuen Long, New Territories", 114.0266686, 22.4456058),
    ("2 Yuen Ching Road, Yuen Long", 114.0376516, 22.4431843),
]


# ============================================================
# Helpers
# ============================================================
def wrap_angle_rad(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def step_heading_rad(dr: int, dc: int) -> float:
    return math.atan2(-dr, dc)


def step_length_m(dr: int, dc: int, cellsize_m: float) -> float:
    return cellsize_m * (math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)


def build_blocked_rfz(A: np.ndarray) -> np.ndarray:
    return (~np.isfinite(A)) | (A >= RFZ_WALL_M)


def snap_to_nearest_free(
    blocked: np.ndarray, r0: int, c0: int, max_radius: int = 200
) -> Optional[Tuple[int, int]]:
    H, W = blocked.shape
    if 0 <= r0 < H and 0 <= c0 < W and (not blocked[r0, c0]):
        return (r0, c0)
    for rad in range(1, max_radius + 1):
        rmin = max(0, r0 - rad)
        rmax = min(H - 1, r0 + rad)
        cmin = max(0, c0 - rad)
        cmax = min(W - 1, c0 + rad)
        for c in range(cmin, cmax + 1):
            for r in (rmin, rmax):
                if not blocked[r, c]:
                    return (r, c)
        for r in range(rmin, rmax + 1):
            for c in (cmin, cmax):
                if not blocked[r, c]:
                    return (r, c)
    return None


def within_radius_all_points(
    transform,
    origin_rc: Tuple[int, int],
    path_rc: List[Tuple[int, int]],
    radius_m: float,
) -> bool:
    orr, occ = origin_rc
    ox, oy = xy(transform, orr, occ, offset="center")
    r2 = radius_m * radius_m
    for r, c in path_rc:
        x, y = xy(transform, r, c, offset="center")
        dx = x - ox
        dy = y - oy
        if dx * dx + dy * dy > r2:
            return False
    return True


def travel_time_constant_msl(
    path_rc: List[Tuple[int, int]], cellsize_m: float
) -> float:
    """
    Constant MSL cruise -> no vertical time.
    Includes horizontal time and optional yaw time.
    """
    if len(path_rc) < 2:
        return 0.0
    dist = 0.0
    yaw_time = 0.0
    prev_heading = None
    for (r1, c1), (r2, c2) in zip(path_rc[:-1], path_rc[1:]):
        dr = r2 - r1
        dc = c2 - c1
        dist += step_length_m(dr, dc, cellsize_m)

        if INCLUDE_TRAVEL_YAW:
            h = step_heading_rad(dr, dc)
            if prev_heading is not None:
                yaw_time += abs(wrap_angle_rad(h - prev_heading)) / OMEGA_MAX
            prev_heading = h

    return float(dist / V_MAX + yaw_time)


def extract_components(mask: np.ndarray) -> List[Tuple[int, List[Tuple[int, int]]]]:
    if cc_label is None:
        rr, cc = np.where(mask > 0)
        return [
            (i, [(int(r), int(c))])
            for i, (r, c) in enumerate(zip(rr.tolist(), cc.tolist()))
        ]
    structure = np.ones((3, 3), dtype=np.uint8)
    labeled, n = cc_label(mask > 0, structure=structure)
    comps = []
    for k in range(1, n + 1):
        rr, cc = np.where(labeled == k)
        pixels = list(zip(rr.tolist(), cc.tolist()))
        if pixels:
            comps.append((k, [(int(r), int(c)) for (r, c) in pixels]))
    return comps


def scan_lines_for_component(
    pixels_rc: List[Tuple[int, int]], axis: str
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    groups: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for r, c in pixels_rc:
        key = r if axis == "row" else c
        groups[key].append((r, c))

    lines = []
    for key, pts in groups.items():
        if len(pts) < MIN_LINE_PIXELS:
            continue
        if axis == "row":
            r = key
            cs = [c for _, c in pts]
            lines.append(((int(r), int(min(cs))), (int(r), int(max(cs)))))
        else:
            c = key
            rs = [r for r, _ in pts]
            lines.append(((int(min(rs)), int(c)), (int(max(rs)), int(c))))

    lines.sort(key=lambda seg: seg[0][0] if axis == "row" else seg[0][1])
    return lines


def odd_even_order(n: int) -> List[int]:
    idx_odd = [i for i in range(n) if ((i + 1) % 2 == 1)]
    idx_even = [i for i in range(n) if ((i + 1) % 2 == 0)]
    return idx_odd + idx_even


def scan_row_step_from_fov_overlap(cellsize_m: float) -> int:
    """
    Conservative spacing guarantee with constant MSL set to max(target)+CLEARANCE.
    Minimum AGL in target region = CLEARANCE_M.
    Swath width W = 2*CLEARANCE*tan(FOV/2)
    Line spacing Δ = (1-OVERLAP)*W
    Step in pixels = ceil(Δ / cellsize)
    """
    half = math.radians(FOV_DEG / 2.0)
    swath_m = 2.0 * CLEARANCE_M * math.tan(half)
    spacing_m = (1.0 - OVERLAP) * swath_m
    return max(1, int(math.ceil(spacing_m / cellsize_m)))


def subsample_lines(
    lines: List[Tuple[Tuple[int, int], Tuple[int, int]]], axis: str, step: int
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    if step <= 1 or not lines:
        return lines
    # lines are sorted by row/col index. Keep every "step"-th distinct index.
    keep = []
    last_kept_key = None
    for seg in lines:
        key = seg[0][0] if axis == "row" else seg[0][1]
        if last_kept_key is None:
            keep.append(seg)
            last_kept_key = key
        else:
            if (key - last_kept_key) >= step:
                keep.append(seg)
                last_kept_key = key
    return keep


def build_connected_scan_keypoints(
    ordered_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> List[Tuple[int, int]]:
    """
    Connected snake traversal over lines:
      line0 A->B, line1 B->A, line2 A->B, ...
    Plus connector segments between consecutive lines.
    Output is just the polyline keypoints (rc).
    """
    if not ordered_lines:
        return []
    kps: List[Tuple[int, int]] = []
    prev_end = None
    for k, (a_rc, b_rc) in enumerate(ordered_lines):
        start_rc, end_rc = (a_rc, b_rc) if (k % 2 == 0) else (b_rc, a_rc)
        if prev_end is not None:
            kps.append(prev_end)
            kps.append(start_rc)
        kps.append(start_rc)
        kps.append(end_rc)
        prev_end = end_rc
    return kps


def scan_time_from_keypoints(
    scan_kps: List[Tuple[int, int]], cellsize_m: float
) -> float:
    if len(scan_kps) < 2:
        return 0.0
    dist = 0.0
    yaw_time = 0.0
    prev_heading = None
    for (r1, c1), (r2, c2) in zip(scan_kps[:-1], scan_kps[1:]):
        dr = r2 - r1
        dc = c2 - c1
        dist += math.hypot(dr * cellsize_m, dc * cellsize_m)

        if INCLUDE_SCAN_YAW and (dr != 0 or dc != 0):
            h = step_heading_rad(dr, dc)
            if prev_heading is not None:
                yaw_time += abs(wrap_angle_rad(h - prev_heading)) / OMEGA_MAX
            prev_heading = h

    return float(dist / V_SCAN + yaw_time)


def component_endpoints(
    blocked: np.ndarray, ordered_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> List[Tuple[int, int]]:
    pts = []
    for a_rc, b_rc in ordered_lines:
        a = snap_to_nearest_free(blocked, a_rc[0], a_rc[1], max_radius=SNAP_RADIUS)
        b = snap_to_nearest_free(blocked, b_rc[0], b_rc[1], max_radius=SNAP_RADIUS)
        if a is not None:
            pts.append(a)
        if b is not None:
            pts.append(b)

    seen = set()
    uniq = []
    for p in pts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    if len(uniq) > MAX_ENDPOINTS_PER_COMP:
        step = max(1, len(uniq) // MAX_ENDPOINTS_PER_COMP)
        uniq = uniq[::step][:MAX_ENDPOINTS_PER_COMP]
    return uniq


def rc_path_to_xy(
    transform, path_rc: List[Tuple[int, int]]
) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.empty(len(path_rc), dtype=np.float64)
    ys = np.empty(len(path_rc), dtype=np.float64)
    for i, (r, c) in enumerate(path_rc):
        x, y = xy(transform, r, c, offset="center")
        xs[i] = x
        ys[i] = y
    return xs, ys


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with rasterio.open(OBSTACLE_TIF) as src:
        A = src.read(1).astype("float32")  # terrain MSL plus RFZ walls
        transform = src.transform
        crs = src.crs
        cellsize_m = float(abs(transform.a))
        extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)

    if crs is not None and crs.is_geographic:
        raise ValueError(
            f"Raster CRS is geographic ({crs}); radius constraint in meters is invalid."
        )

    blocked_rfz = build_blocked_rfz(A)

    with rasterio.open(TARGETS_TIF) as tsrc:
        target_mask = tsrc.read(1)
        if (
            tsrc.transform != transform
            or tsrc.crs != crs
            or target_mask.shape != A.shape
        ):
            raise ValueError("Targets GeoTIFF not aligned with obstacle GeoTIFF.")

    # Convert origins from EPSG:4326 to raster CRS and snap to free (RFZ only)
    from pyproj import Transformer

    tfm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    origins: List[Tuple[str, int, int]] = []
    for name, lon, lat in ORIGINS:
        x, y = tfm.transform(lon, lat)
        r0, c0 = rowcol(transform, x, y)
        sn = snap_to_nearest_free(blocked_rfz, int(r0), int(c0), max_radius=200)
        if sn is None:
            print("Origin cannot snap (skip):", name)
            continue
        origins.append((name, sn[0], sn[1]))

    # FOV/overlap -> scan line step (pixels)
    scan_step = scan_row_step_from_fov_overlap(cellsize_m)
    print(
        f"Scan step from FOV={FOV_DEG}deg overlap={OVERLAP:.2f} clearance={CLEARANCE_M}m: {scan_step} px (~{scan_step*cellsize_m:.1f} m)"
    )

    # Components: build per-component scan model + mission-specific cruise altitude
    comps = extract_components(target_mask)
    comp_data: Dict[int, Dict] = {}

    for comp_id, pixels in comps:
        # Compute cruise altitude for this component
        heights = [float(A[r, c]) for (r, c) in pixels if np.isfinite(A[r, c])]
        if not heights:
            continue
        h_max = max(heights)
        cruise_msl = float(h_max + CLEARANCE_M)

        # Build scan lines from pixels, subsample using scan_step, order odd-even
        lines = scan_lines_for_component(pixels, axis=SCAN_AXIS)
        if not lines:
            continue

        lines_sub = subsample_lines(lines, axis=SCAN_AXIS, step=scan_step)
        if not lines_sub:
            continue

        order = odd_even_order(len(lines_sub))
        ordered = [lines_sub[i] for i in order]

        scan_kps = build_connected_scan_keypoints(ordered)
        scan_time_s = scan_time_from_keypoints(scan_kps, cellsize_m)

        # Mission-specific blocked: RFZ + terrain ceiling (must keep altitude above ground by CLEARANCE)
        # With cruise_msl = max(target)+CLEARANCE, this reduces to: allow cells with A <= max(target)
        terrain_ceiling = cruise_msl - CLEARANCE_M
        blocked_k = blocked_rfz | (~np.isfinite(A)) | (A > terrain_ceiling)

        # endpoints for entry/exit selection
        endpoints = component_endpoints(blocked_k, ordered)
        if not endpoints:
            continue

        comp_data[int(comp_id)] = {
            "pixels": pixels,
            "cruise_msl": cruise_msl,
            "terrain_ceiling": float(terrain_ceiling),
            "lines_ordered": ordered,
            "scan_kps": scan_kps,
            "scan_time_s": float(scan_time_s),
            "endpoints": endpoints,
            "blocked_k": blocked_k,  # note: large; memory heavy but simplest
        }

    print("Components prepared:", len(comp_data))

    # Build network + plot
    MG = nx.DiGraph()

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    finite = A[~blocked_rfz]
    vmin = float(np.percentile(finite, 1)) if finite.size else None
    vmax = float(np.percentile(finite, 99)) if finite.size else None
    ax.imshow(
        A, extent=extent, origin="upper", cmap="terrain", vmin=vmin, vmax=vmax, zorder=0
    )
    ax.imshow(
        blocked_rfz.astype("uint8"),
        extent=extent,
        origin="upper",
        cmap="gray_r",
        alpha=0.85,
        zorder=1,
    )

    # Add nodes: targets (centroid-ish) + origins
    for comp_id, d in comp_data.items():
        pixels = d["pixels"]
        rr = [r for r, _ in pixels]
        cc = [c for _, c in pixels]
        r0 = int(round(sum(rr) / len(rr)))
        c0 = int(round(sum(cc) / len(cc)))
        x0, y0 = xy(transform, r0, c0, offset="center")
        MG.add_node(
            f"T:{comp_id}",
            kind="target",
            label=f"T{comp_id}",
            x=float(x0),
            y=float(y0),
            cruise_msl=float(d["cruise_msl"]),
            scan_time_s=float(d["scan_time_s"]),
            n_lines=int(len(d["lines_ordered"])),
            scan_step_px=int(scan_step),
        )
        ax.scatter(
            [x0], [y0], s=18, c="tab:green", edgecolors="k", linewidths=0.3, zorder=4
        )

    for name, orr, occ in origins:
        ox, oy = xy(transform, orr, occ, offset="center")
        MG.add_node(
            f"O:{name}",
            kind="origin",
            label=name,
            x=float(ox),
            y=float(oy),
            r=int(orr),
            c=int(occ),
        )
        ax.scatter([ox], [oy], s=45, c="cyan", edgecolors="k", linewidths=0.5, zorder=5)
        ax.add_patch(
            plt.Circle(
                (ox, oy),
                MAX_RADIUS_M,
                fill=False,
                color="white",
                linewidth=1.0,
                alpha=0.45,
                zorder=2,
            )
        )

    # For each origin, evaluate all targets
    for oi, (oname, orr, occ) in enumerate(origins):
        o_node = f"O:{oname}"
        col = plt.cm.tab20(oi % 20)
        stats = {"unreach_or_radius": 0, "time": 0, "kept": 0}

        for comp_id, d in comp_data.items():
            blocked_k = d["blocked_k"]
            endpoints = d["endpoints"]
            scan_time_s = float(d["scan_time_s"])

            # MCP per (origin, component) because blocked changes with component
            cost = np.ones_like(A, dtype=np.float32)
            cost_ma = np.ma.array(cost, mask=blocked_k)
            mcp = MCP_Geometric(cost_ma, fully_connected=False)
            costs, _ = mcp.find_costs([(orr, occ)])

            reachable_pts: List[
                Tuple[Tuple[int, int], List[Tuple[int, int]], float]
            ] = []
            for r, c in endpoints:
                if np.ma.is_masked(costs[r, c]):
                    continue
                p = mcp.traceback((r, c))
                if not p or any(blocked_k[rr, cc] for rr, cc in p):
                    continue
                if not within_radius_all_points(transform, (orr, occ), p, MAX_RADIUS_M):
                    continue
                t = travel_time_constant_msl(p, cellsize_m)
                reachable_pts.append(((r, c), p, float(t)))

            if not reachable_pts:
                stats["unreach_or_radius"] += 1
                continue

            best = None  # (mission_time, entry_rc, path_out, exit_rc, path_back, t_out, t_back)
            for entry_rc, path_out, t_out in reachable_pts:
                for exit_rc, path_origin_to_exit, t_exit in reachable_pts:
                    path_back = list(reversed(path_origin_to_exit))
                    # radius for origin->exit already checked; reverse has same points
                    mission_time = float(t_out + scan_time_s + t_exit)
                    if mission_time < MAX_MISSION_TIME_S:
                        if (best is None) or (mission_time < best[0]):
                            best = (
                                mission_time,
                                entry_rc,
                                path_out,
                                exit_rc,
                                path_back,
                                t_out,
                                t_exit,
                            )

            if best is None:
                stats["time"] += 1
                continue

            mission_time, entry_rc, path_out, exit_rc, path_back, t_out, t_back = best
            stats["kept"] += 1

            MG.add_edge(
                o_node,
                f"T:{comp_id}",
                kind="scan_mission",
                entry_r=int(entry_rc[0]),
                entry_c=int(entry_rc[1]),
                exit_r=int(exit_rc[0]),
                exit_c=int(exit_rc[1]),
                time_out_s=float(t_out),
                time_scan_s=float(scan_time_s),
                time_back_s=float(t_back),
                time_total_s=float(mission_time),
                cruise_msl=float(d["cruise_msl"]),
                scan_step_px=int(scan_step),
            )

            # Plot true routed legs + scan polyline
            xs, ys = rc_path_to_xy(transform, path_out)
            ax.plot(xs, ys, color=col, linewidth=1.2, alpha=0.70, zorder=3)

            xs2, ys2 = rc_path_to_xy(transform, path_back)
            ax.plot(
                xs2, ys2, color=col, linewidth=1.2, alpha=0.55, linestyle="--", zorder=3
            )

            scan_kps = d["scan_kps"]
            if scan_kps:
                sx, sy = rc_path_to_xy(transform, scan_kps)
                ax.plot(sx, sy, color="yellow", linewidth=0.9, alpha=0.85, zorder=4)

        print(f"Origin: {oname} stats: {stats}")

    nx.write_gexf(MG, OUT_GEXF)
    print("\nSaved:", OUT_GEXF)
    print("Nodes:", MG.number_of_nodes(), "Edges:", MG.number_of_edges())

    ax.set_title("Scan missions flight routes")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"X ({crs.to_string()})")
    ax.set_ylabel(f"Y ({crs.to_string()})")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print("Saved:", OUT_PNG)
    plt.show()


if __name__ == "__main__":
    main()
