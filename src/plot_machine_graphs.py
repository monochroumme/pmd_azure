import math
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas.errors import EmptyDataError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS_DIR = PROJECT_ROOT / "results" / "method_runs"
OUT_DIR = PROJECT_ROOT / "results" / "plots" / "machine_graphs"
ONLY_TELEMETRY = True
DROP_SELF_EDGES = True
METHODS = ["pcmci", "granger", "dynotears", "varlingam"]
TELEMETRY_ORDER = ["volt", "rotate", "pressure", "vibration"]
MIN_METHODS_FOR_CONSENSUS = 2

def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()

def edge_rows_to_agg(df):
    if df.empty or "src" not in df.columns or "dst" not in df.columns:
        return []

    df = df.copy()
    df["lag"] = pd.to_numeric(df["lag"], errors="coerce").fillna(0).astype(int)

    # scoring: prefer abs(weight) if present, else -log10(p)
    if "weight" in df.columns:
        df["score"] = pd.to_numeric(df["weight"], errors="coerce").abs().fillna(0.0)
    elif "p_value" in df.columns:
        p = pd.to_numeric(df["p_value"], errors="coerce").fillna(1.0).clip(lower=1e-12)
        df["score"] = -np.log10(p)
    else:
        df["score"] = 1.0

    if ONLY_TELEMETRY:
        df = df[df["src"].isin(TELEMETRY_ORDER) & df["dst"].isin(TELEMETRY_ORDER)]

    if DROP_SELF_EDGES:
        df = df[df["src"] != df["dst"]]

    if df.empty:
        return []

    # aggregate multiple lags per (src,dst)
    out = []
    g = df.groupby(["src", "dst"], as_index=False)
    for (src, dst), sub in g:
        lags = sorted(set(sub["lag"].tolist()))
        score = float(sub["score"].max())
        label = ",".join(map(str, lags))
        out.append({"src": src, "dst": dst, "lags": lags, "score": score, "label": label})
    return out

def node_positions(nodes):
    n = len(nodes)
    pos = {}
    for i, name in enumerate(nodes):
        ang = 2 * math.pi * i / max(n, 1)
        pos[name] = (math.cos(ang), math.sin(ang))
    return pos

def draw_graph(ax, nodes, edges, title):
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")

    pos = node_positions(nodes)

    # nodes
    for n in nodes:
        x, y = pos[n]
        ax.scatter([x], [y], s=900)
        ax.text(x, y, n, ha="center", va="center", fontsize=11, fontweight="bold")

    if not edges:
        ax.text(0, 0, "no edges", ha="center", va="center", fontsize=10, alpha=0.8)
        return

    scores = [e["score"] for e in edges]
    smin, smax = float(min(scores)), float(max(scores))
    if smax == smin:
        smax = smin + 1e-9

    # edges
    for e in edges:
        src, dst = e["src"], e["dst"]
        x1, y1 = pos[src]
        x2, y2 = pos[dst]

        # linewidth by normalized score
        w = 1.0 + 3.0 * ((e["score"] - smin) / (smax - smin))

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=w, alpha=0.85),
        )

        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my, f"lag {e['label']}", fontsize=9, ha="center", va="center")

def make_consensus(per_method_edges):
    votes = defaultdict(set) # (src,dst,lag) -> set(methods)

    for method, edges in per_method_edges.items():
        for e in edges:
            for lag in e["lags"]:
                votes[(e["src"], e["dst"], int(lag))].add(method)

    # group back to (src,dst) with lags
    grouped = defaultdict(list) # (src,dst) -> [(lag, n_methods, methods_str)]
    for (src, dst, lag), ms in votes.items():
        if len(ms) >= MIN_METHODS_FOR_CONSENSUS:
            grouped[(src, dst)].append((lag, len(ms), ", ".join(sorted(ms))))

    out = []
    for (src, dst), items in grouped.items():
        lags = sorted([lag for lag, _, _ in items])
        score = float(max(nm for _, nm, _ in items))
        label = ",".join(map(str, lags))
        out.append({"src": src, "dst": dst, "lags": lags, "score": score, "label": label})
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    machine_dirs = sorted([p for p in METHODS_DIR.glob("machine_*") if p.is_dir()])
    if not machine_dirs:
        raise FileNotFoundError(f"No machine_* folders found in {METHODS_DIR}, run run_causal_methods.py first")

    nodes = TELEMETRY_ORDER[:] if ONLY_TELEMETRY else None

    for mdir in machine_dirs:
        machine_id = mdir.name

        per_method_edges = {}
        for method in METHODS:
            csv_path = mdir / f"{method}.csv"
            df = safe_read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
            edges = edge_rows_to_agg(df)
            per_method_edges[method] = edges

        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        axes = axes.ravel()

        for i, method in enumerate(METHODS):
            ns = nodes if nodes is not None else sorted(
                set([e["src"] for e in per_method_edges[method]] + [e["dst"] for e in per_method_edges[method]])
            )
            draw_graph(axes[i], ns, per_method_edges[method], f"{machine_id} — {method}")

        plt.tight_layout()
        plt.savefig(OUT_DIR / f"{machine_id}_methods.png", dpi=200)
        plt.close(fig)

        # consensus plot
        consensus_edges = make_consensus(per_method_edges)
        ns = nodes if nodes is not None else sorted(
            set([e["src"] for e in consensus_edges] + [e["dst"] for e in consensus_edges])
        )

        plt.figure(figsize=(6, 6))
        ax = plt.gca()
        draw_graph(ax, ns, consensus_edges, f"{machine_id} - consensus (≥{MIN_METHODS_FOR_CONSENSUS} methods)")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"{machine_id}_consensus.png", dpi=200)
        plt.close()

    print("Machine graphs done", OUT_DIR)

if __name__ == "__main__":
    main()
