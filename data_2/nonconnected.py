import os
from typing import List, Tuple

import networkx as nx

# -----------------------
# Input
# -----------------------
GEXF_PATH = "data_2/export/origin_target_network_CONSTRAINED.gexf"

# If True: only targets with NO incoming edges from ANY origin.
# If False: targets missing at least one origin connection (usually huge list; not recommended).
ONLY_INDEGREE_ZERO = True


def main():
    if not os.path.exists(GEXF_PATH):
        raise FileNotFoundError(GEXF_PATH)

    G = nx.read_gexf(GEXF_PATH)

    origins = [n for n, d in G.nodes(data=True) if d.get("kind") == "origin"]
    targets = [n for n, d in G.nodes(data=True) if d.get("kind") == "target"]

    # Targets that have no incoming edges (from any node, but in our graph edges are origin->target)
    disconnected: List[str] = []
    for t in targets:
        if ONLY_INDEGREE_ZERO:
            if G.in_degree(t) == 0:
                disconnected.append(t)
        else:
            # "Not connected to all origins": if missing any origin->t edge
            missing = 0
            for o in origins:
                if not G.has_edge(o, t):
                    missing += 1
            if missing > 0:
                disconnected.append(t)

    print("Graph:", GEXF_PATH)
    print("Origins:", len(origins))
    print("Targets:", len(targets))
    print("Disconnected targets:", len(disconnected))

    # Print details: id + coordinates if present
    for t in disconnected:
        d = G.nodes[t]
        x = d.get("x", None)
        y = d.get("y", None)
        r = d.get("r", None)
        c = d.get("c", None)
        print(f"{t}  x={x} y={y}  r={r} c={c}")


if __name__ == "__main__":
    main()
