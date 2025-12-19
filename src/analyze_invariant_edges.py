from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
OUT_DIR = PLOTS_DIR / "edge_plots"
TOP_K = 15
SCORE_COL = "freq_min"
MIN_SCORE = 0.0
TELEMETRY_ORDER = ["volt", "rotate", "pressure", "vibration"]

def find_invariant_csv():
    file_path = PLOTS_DIR / "invariant_edges.csv"
    if file_path.exists():
        return file_path
    raise FileNotFoundError(f"No invariant edges csv found in {file_path}")

def main():
    path = find_invariant_csv()
    df = pd.read_csv(path)

    df = df.copy()
    df["lag"] = pd.to_numeric(df["lag"], errors="coerce").fillna(0).astype(int)
    df[SCORE_COL] = pd.to_numeric(df[SCORE_COL], errors="coerce")

    df = df.dropna(subset=[SCORE_COL])
    df = df[df[SCORE_COL] >= MIN_SCORE]

    if df.empty:
        print("No edges after filtering. Lower MIN_SCORE.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Top-K invariant edges
    df["edge_label"] = df.apply(lambda r: f'{r["src"]} → {r["dst"]} (lag {int(r["lag"])})', axis=1)
    top = df.sort_values(SCORE_COL, ascending=False).head(TOP_K).iloc[::-1]

    plt.figure()
    plt.barh(top["edge_label"], top[SCORE_COL])
    plt.xlabel(SCORE_COL)
    plt.title(f"Top {len(top)} invariant edges")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top_invariant_edges.png", dpi=200)
    plt.close()

    # Count of invariant edges by lag
    lag_counts = df.groupby("lag").size().sort_index()

    plt.figure()
    plt.bar(lag_counts.index.astype(str), lag_counts.values)
    plt.xlabel("lag")
    plt.ylabel("# invariant edges")
    plt.title("Invariant edges per lag")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "invariant_edges_by_lag.png", dpi=200)
    plt.close()

    # Adjacency heatmap per lag
    all_vars = sorted(set(df["src"]).union(set(df["dst"])))
    order = [v for v in TELEMETRY_ORDER if v in all_vars] + [v for v in all_vars if v not in TELEMETRY_ORDER]

    for lag in sorted(df["lag"].unique()):
        sub = df[df["lag"] == lag]
        if sub.empty:
            continue

        mat = (
            sub.groupby(["src", "dst"])[SCORE_COL]
            .max()
            .unstack(fill_value=0)
            .reindex(index=order, columns=order, fill_value=0)
        )

        plt.figure()
        plt.imshow(mat.values, aspect="auto")
        plt.xticks(range(len(order)), order, rotation=30, ha="right")
        plt.yticks(range(len(order)), order)
        plt.colorbar(label=SCORE_COL)
        plt.title(f"Invariant edges adjacency (lag {lag})")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"invariant_adj_lag{lag}.png", dpi=200)
        plt.close()

    print("Invariant plots done", OUT_DIR)

if __name__ == "__main__":
    main()
