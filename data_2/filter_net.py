import os
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import rasterio
from skimage.graph import MCP_Geometric

# -----------------------
# Inputs
# -----------------------
OBSTACLE_TIF = "data_2/derived/final_obstacle_with_rfz_wall_res30m.tif"
IN_GEXF = "data_2/export/origin_target_network_CONSTRAINED.gexf"

# -----------------------
# Outputs
# -----------------------
OUT_DIR = "data_2/export"
OUT_GEXF = os.path.join(
    OUT_DIR, "origin_target_network_with_yaw_elev_RFZ_FILTERED.gexf"
)
OUT_CSV = os.path.join(OUT_DIR, "rfz_filtered_edges.csv")

RFZ_WALL_M = 1e6

# Verification routing settings
FULLY_CONNECTED = True  # match your original routing assumptions (8-connected)
CHECK_SEGMENTS = True  # also check step segments for "corner-cut" crossings
SEGMENT_OVERSAMPLE = 6  # higher = stricter segment test


def main():
    if not os.path.exists(IN_GEXF):
        raise FileNotFoundError(IN_GEXF)
    if not os.path.exists(OBSTACLE_TIF):
        raise FileNotFoundError(OBSTACLE_TIF)

    G = nx.read_gexf(IN_GEXF)

    with rasterio.open(OBSTACLE_TIF) as src:
        A = src.read(1).astype("float32")

    # RFZ mask from raster (your stats show this is correct)
    rfz = np.isfinite(A) & (A >= RFZ_WALL_M)

    # Costs for MCP: free cells = 1, RFZ cells = masked out
    # NOTE: Use masked array (not inf) so MCP cannot legally step into RFZ.
    cost = np.ones_like(A, dtype=np.float32)
    cost_ma = np.ma.array(cost, mask=rfz)

    # Map nodes -> (r,c)
    node_rc: Dict[str, Tuple[int, int]] = {}
    missing = []
    for n, d in G.nodes(data=True):
        if "r" in d and "c" in d:
            node_rc[n] = (int(float(d["r"])), int(float(d["c"])))
        else:
            missing.append(n)
    if missing:
        raise ValueError(
            f"{len(missing)} nodes missing r/c attributes; first 10: {missing[:10]}"
        )

    origin_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "origin"]
    target_nodes = {n for n, d in G.nodes(data=True) if d.get("kind") == "target"}

    def segment_hits_rfz(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        # Sample along the segment in (row,col) space; conservative for diagonal steps.
        r1, c1 = a
        r2, c2 = b
        steps = max(abs(r2 - r1), abs(c2 - c1)) * SEGMENT_OVERSAMPLE + 1
        for i in range(steps + 1):
            t = i / steps
            rr = int(round(r1 + (r2 - r1) * t))
            cc = int(round(c1 + (c2 - c1) * t))
            if rfz[rr, cc]:
                return True
        return False

    # Filter graph
    G_f = G.copy()
    removed_rows = []
    removed_count = 0
    checked_count = 0

    for o in origin_nodes:
        if o not in node_rc:
            continue
        orc = node_rc[o]
        if rfz[orc[0], orc[1]]:
            # origin inside RFZ: remove all outgoing edges to targets
            for _, t in list(G_f.out_edges(o)):
                if t in target_nodes:
                    G_f.remove_edge(o, t)
                    removed_rows.append(
                        {"origin": o, "target": t, "reason": "origin_in_rfz"}
                    )
                    removed_count += 1
            continue

        # Run MCP once for this origin, then trace each edge's target
        mcp = MCP_Geometric(cost_ma, fully_connected=FULLY_CONNECTED)
        costs, _ = mcp.find_costs([orc])

        for _, t in list(G_f.out_edges(o)):
            if t not in target_nodes:
                continue

            checked_count += 1

            trc = node_rc[t]
            if rfz[trc[0], trc[1]]:
                G_f.remove_edge(o, t)
                removed_rows.append(
                    {"origin": o, "target": t, "reason": "target_in_rfz"}
                )
                removed_count += 1
                continue

            # If MCP can't reach it (masked or inf), treat as invalid edge for RFZ-safe network
            if np.ma.is_masked(costs[trc[0], trc[1]]) or (
                not np.isfinite(float(costs[trc[0], trc[1]]))
            ):
                G_f.remove_edge(o, t)
                removed_rows.append(
                    {"origin": o, "target": t, "reason": "unreachable_under_rfz_mask"}
                )
                removed_count += 1
                continue

            path_rc = mcp.traceback(trc)
            if not path_rc:
                G_f.remove_edge(o, t)
                removed_rows.append(
                    {"origin": o, "target": t, "reason": "no_traceback"}
                )
                removed_count += 1
                continue

            # 1) cell-based check
            if any(rfz[r, c] for (r, c) in path_rc):
                G_f.remove_edge(o, t)
                removed_rows.append(
                    {"origin": o, "target": t, "reason": "path_visits_rfz_cell"}
                )
                removed_count += 1
                continue

            # 2) segment-based check (catches diagonal "corner-cut" crossings)
            if CHECK_SEGMENTS:
                bad_seg = False
                for a, b in zip(path_rc[:-1], path_rc[1:]):
                    if segment_hits_rfz(a, b):
                        bad_seg = True
                        break
                if bad_seg:
                    G_f.remove_edge(o, t)
                    removed_rows.append(
                        {"origin": o, "target": t, "reason": "path_segment_crosses_rfz"}
                    )
                    removed_count += 1
                    continue

        print(f"Processed origin {o}: checked={checked_count}, removed={removed_count}")

    os.makedirs(OUT_DIR, exist_ok=True)
    nx.write_gexf(G_f, OUT_GEXF)
    print("Saved filtered network:", OUT_GEXF)
    print("Edges before:", G.number_of_edges(), "Edges after:", G_f.number_of_edges())
    print("Checked edges:", checked_count, "Removed:", removed_count)

    # Save audit CSV
    if removed_rows:
        try:
            import pandas as pd

            pd.DataFrame(removed_rows).to_csv(OUT_CSV, index=False)
            print("Saved removal log:", OUT_CSV)
        except Exception as e:
            print("Could not write CSV log (pandas missing?):", e)
    else:
        print(
            "WARNING: removed_rows is empty. If you still see RFZ violations, your verifier likely uses a different definition of RFZ or different routing assumptions."
        )
        print("Try setting FULLY_CONNECTED=False or increasing SEGMENT_OVERSAMPLE.")


if __name__ == "__main__":
    main()
