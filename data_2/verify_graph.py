import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from skimage.graph import MCP_Geometric

try:
    from scipy.ndimage import label as cc_label
except Exception:
    cc_label = None

# -----------------------
# Inputs
# -----------------------
OBSTACLE_TIF = "data_2/derived/final_obstacle_with_rfz_wall_res30m.tif"
TARGETS_TIF = "data_2/derived/targets_valid_mask.tif"

GEXF_PATH = "data_2/export/scan_missions_within15km_under2967s_v4_fov145_ov40_cl40.gexf"

# Excel UUIDs with global coordinates
EXCEL_PATH = "data_2/derived/targets_valid.xlsx"
EXCEL_SHEET = 0
UUID_COL = "uuid"
X_COL = "x"
Y_COL = "y"
MAX_MATCH_DIST_M = 50.0  # for mapping uuid dots -> nearest target centroid

# -----------------------
# Outputs
# -----------------------
OUT_PNG = "data_2/export/plot_network_real_routes_scan_paths_uuid_dots.png"

# -----------------------
# Constraints / model (must match generator)
# -----------------------
RFZ_WALL_M = 1e6
CLEARANCE_M = 40.0

SCAN_AXIS = "row"
MIN_LINE_PIXELS = 3

FOV_DEG = 145.0
OVERLAP = 0.40

# time model params (for reconstructing real routes only)
V_MAX = 23.0  # unused for plotting but kept for parity

# plotting
EDGE_ALPHA = 0.70
EDGE_WIDTH = 1.2
SCAN_ALPHA = 0.90
SCAN_WIDTH = 1.0
TARGET_ALPHA = 0.18
LABEL_FONTSIZE = 7


def build_blocked_rfz(A: np.ndarray) -> np.ndarray:
    return (~np.isfinite(A)) | (A >= RFZ_WALL_M)


def extract_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    if cc_label is None:
        raise RuntimeError("scipy not available; install scipy to label components.")
    structure = np.ones((3, 3), dtype=np.uint8)
    labeled, n = cc_label(mask > 0, structure=structure)
    return labeled, int(n)


def scan_step_from_fov_overlap(cellsize_m: float) -> int:
    half = np.deg2rad(FOV_DEG / 2.0)
    swath_m = 2.0 * CLEARANCE_M * float(np.tan(half))
    spacing_m = (1.0 - OVERLAP) * swath_m
    return max(1, int(np.ceil(spacing_m / cellsize_m)))


def scan_lines_for_component_pixels(
    pixels_rc: List[Tuple[int, int]], axis: str, min_line_pixels: int
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    from collections import defaultdict

    groups = defaultdict(list)
    for r, c in pixels_rc:
        key = r if axis == "row" else c
        groups[key].append((r, c))

    lines = []
    for key, pts in groups.items():
        if len(pts) < min_line_pixels:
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


def subsample_lines(
    lines: List[Tuple[Tuple[int, int], Tuple[int, int]]], axis: str, step: int
):
    if step <= 1 or not lines:
        return lines
    keep = []
    last_key = None
    for seg in lines:
        key = seg[0][0] if axis == "row" else seg[0][1]
        if last_key is None or (key - last_key) >= step:
            keep.append(seg)
            last_key = key
    return keep


def odd_even_order(n: int) -> List[int]:
    idx_odd = [i for i in range(n) if ((i + 1) % 2 == 1)]
    idx_even = [i for i in range(n) if ((i + 1) % 2 == 0)]
    return idx_odd + idx_even


def build_connected_scan_keypoints(
    ordered_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> List[Tuple[int, int]]:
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


def rc_to_xy(transform, rc: Tuple[int, int]) -> Tuple[float, float]:
    x, y = xy(transform, rc[0], rc[1], offset="center")
    return float(x), float(y)


def rcs_to_xy(transform, rcs: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.empty(len(rcs), dtype=np.float64)
    ys = np.empty(len(rcs), dtype=np.float64)
    for i, (r, c) in enumerate(rcs):
        x, y = xy(transform, r, c, offset="center")
        xs[i] = x
        ys[i] = y
    return xs, ys


def load_uuid_points() -> pd.DataFrame:
    df = pd.read_excel(EXCEL_PATH, sheet_name=EXCEL_SHEET)
    for col in (UUID_COL, X_COL, Y_COL):
        if col not in df.columns:
            raise ValueError(f"Excel missing column '{col}'. Found: {list(df.columns)}")
    df = df[[UUID_COL, X_COL, Y_COL]].dropna()
    df[UUID_COL] = df[UUID_COL].astype(str)
    df[X_COL] = df[X_COL].astype(float)
    df[Y_COL] = df[Y_COL].astype(float)
    return df


def nearest_uuid_for_targets(
    target_xy: Dict[int, Tuple[float, float]], uuid_df: pd.DataFrame
) -> Dict[int, str]:
    uu = uuid_df[UUID_COL].to_numpy()
    ux = uuid_df[X_COL].to_numpy(dtype=float)
    uy = uuid_df[Y_COL].to_numpy(dtype=float)

    mapping: Dict[int, str] = {}
    for tid, (tx, ty) in target_xy.items():
        d = np.hypot(ux - tx, uy - ty)
        j = int(np.argmin(d))
        if float(d[j]) <= MAX_MATCH_DIST_M:
            mapping[tid] = str(uu[j])
    return mapping


def compute_component_max_height(
    A: np.ndarray, pixels_rc: List[Tuple[int, int]]
) -> float:
    vals = [float(A[r, c]) for r, c in pixels_rc if np.isfinite(A[r, c])]
    if not vals:
        return float("nan")
    return float(max(vals))


def mcp_path(
    blocked: np.ndarray, start_rc: Tuple[int, int], goal_rc: Tuple[int, int]
) -> Optional[List[Tuple[int, int]]]:
    cost = np.ones(blocked.shape, dtype=np.float32)
    cost_ma = np.ma.array(cost, mask=blocked)
    mcp = MCP_Geometric(cost_ma, fully_connected=False)
    costs, _ = mcp.find_costs([start_rc])
    if np.ma.is_masked(costs[goal_rc[0], goal_rc[1]]):
        return None
    p = mcp.traceback(goal_rc)
    if not p:
        return None
    return [(int(r), int(c)) for (r, c) in p]


def main():
    for p in (OBSTACLE_TIF, TARGETS_TIF, GEXF_PATH, EXCEL_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    # Load rasters
    with rasterio.open(OBSTACLE_TIF) as osrc:
        A = osrc.read(1).astype("float32")
        transform = osrc.transform
        crs = osrc.crs
        extent = (
            osrc.bounds.left,
            osrc.bounds.right,
            osrc.bounds.bottom,
            osrc.bounds.top,
        )
        cellsize_m = float(abs(transform.a))

    with rasterio.open(TARGETS_TIF) as tsrc:
        mask = tsrc.read(1)
        if tsrc.transform != transform or tsrc.shape != A.shape:
            raise ValueError("TARGETS_TIF not aligned with OBSTACLE_TIF.")

    blocked_rfz = build_blocked_rfz(A)
    labeled, ncomp = extract_components(mask)

    # Load graph
    G = nx.read_gexf(GEXF_PATH)

    # Target centroids (for uuid matching + labels)
    target_xy: Dict[int, Tuple[float, float]] = {}
    for n, d in G.nodes(data=True):
        if isinstance(n, str) and n.startswith("T:") and "x" in d and "y" in d:
            tid = int(n.split("T:")[1])
            target_xy[tid] = (float(d["x"]), float(d["y"]))

    # Load UUID points and build mapping tid -> uuid (nearest)
    uuid_df = load_uuid_points()
    tid_to_uuid = nearest_uuid_for_targets(target_xy, uuid_df)

    # Plot base
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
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
        alpha=0.55,
        zorder=1,
    )

    # Plot target shapes as mask overlay
    shape_img = np.where(mask > 0, labeled, 0).astype(np.int32)
    ax.imshow(
        shape_img,
        extent=extent,
        origin="upper",
        cmap="spring",
        alpha=TARGET_ALPHA,
        zorder=2,
    )

    # Plot UUID dots (from Excel)
    ax.scatter(
        uuid_df[X_COL],
        uuid_df[Y_COL],
        s=14,
        c="magenta",
        alpha=0.85,
        edgecolors="k",
        linewidths=0.25,
        zorder=6,
        label="UUID points (Excel)",
    )

    # Plot target ID / UUID labels
    for tid, (tx, ty) in target_xy.items():
        label = f"{tid}"
        if tid in tid_to_uuid:
            label = f"{tid}\n{tid_to_uuid[tid]}"
        ax.text(
            tx,
            ty,
            label,
            fontsize=LABEL_FONTSIZE,
            ha="center",
            va="center",
            zorder=7,
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="white",
                alpha=0.65,
                edgecolor="none",
            ),
        )

    # Plot origins
    for n, d in G.nodes(data=True):
        if d.get("kind") == "origin" and "x" in d and "y" in d:
            ax.scatter(
                [float(d["x"])],
                [float(d["y"])],
                s=70,
                c="cyan",
                edgecolors="k",
                linewidths=0.7,
                zorder=8,
            )

    # Precompute scan step
    scan_step = scan_step_from_fov_overlap(cellsize_m)

    # Plot REAL flight paths + scan paths for each scan_mission edge
    # Real flight paths require re-running routing (since GEXF stores only entry/exit, not the path).
    for u, v, ed in G.edges(data=True):
        if ed.get("kind") != "scan_mission":
            continue
        if not (isinstance(u, str) and u.startswith("O:")):
            continue
        if not (isinstance(v, str) and v.startswith("T:")):
            continue

        # origin rc from node attrs
        od = G.nodes[u]
        if "r" not in od or "c" not in od:
            continue
        orc = (int(od["r"]), int(od["c"]))

        # target id
        tid = int(v.split("T:")[1])
        if not (1 <= tid <= ncomp):
            continue

        # entry/exit rc from edge attrs
        entry_rc = (int(ed["entry_r"]), int(ed["entry_c"]))
        exit_rc = (int(ed["exit_r"]), int(ed["exit_c"]))

        # component pixels for tid
        rr, cc = np.where(labeled == tid)
        pixels = list(zip(rr.tolist(), cc.tolist()))
        if not pixels:
            continue

        # per-target blocked (constant MSL = max(target)+CLEARANCE => allow A <= max(target))
        hmax = compute_component_max_height(A, pixels)
        if not np.isfinite(hmax):
            continue
        blocked_k = blocked_rfz | (~np.isfinite(A)) | (A > hmax)

        # route origin->entry and origin->exit (then reverse for return)
        path_out = mcp_path(blocked_k, orc, entry_rc)
        path_to_exit = mcp_path(blocked_k, orc, exit_rc)
        if path_out is None or path_to_exit is None:
            continue
        path_back = list(reversed(path_to_exit))

        # plot routed legs
        xs, ys = rcs_to_xy(transform, path_out)
        ax.plot(xs, ys, color="lime", linewidth=EDGE_WIDTH, alpha=EDGE_ALPHA, zorder=3)

        xs2, ys2 = rcs_to_xy(transform, path_back)
        ax.plot(
            xs2,
            ys2,
            color="lime",
            linewidth=EDGE_WIDTH,
            alpha=EDGE_ALPHA * 0.8,
            linestyle="--",
            zorder=3,
        )

        # scan path reconstruction from mask
        lines = scan_lines_for_component_pixels(
            pixels, axis=SCAN_AXIS, min_line_pixels=MIN_LINE_PIXELS
        )
        lines = subsample_lines(lines, axis=SCAN_AXIS, step=scan_step)
        order = odd_even_order(len(lines))
        ordered_lines = [lines[i] for i in order]
        scan_kps = build_connected_scan_keypoints(ordered_lines)
        if scan_kps:
            sx, sy = rcs_to_xy(transform, scan_kps)
            ax.plot(
                sx, sy, color="yellow", linewidth=SCAN_WIDTH, alpha=SCAN_ALPHA, zorder=5
            )

        # mark entry/exit
        ex, ey = rc_to_xy(transform, entry_rc)
        xx, xy_ = rc_to_xy(transform, exit_rc)
        ax.scatter(
            [ex], [ey], s=18, c="orange", edgecolors="k", linewidths=0.35, zorder=9
        )
        ax.scatter(
            [xx], [xy_], s=18, c="red", edgecolors="k", linewidths=0.35, zorder=9
        )

    ax.set_title(
        "Network (loaded): REAL routed flight paths + scan paths + target shapes + IDs/UUID dots"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower left")
    fig.tight_layout()

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    print("Saved:", OUT_PNG)
    plt.show()


if __name__ == "__main__":
    main()
