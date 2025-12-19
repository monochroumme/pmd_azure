# Causal Graph Discovery in Predictive Maintenance Data: A Multi-Method Agreement and Stability Study

Scripts under `src` prepare a predictive maintenance dataset, run several causal discovery methods, and summarize edges and visuals.

## Setup
Use Python 3.10 and run:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline
Run from the project directory.

1) **Preprocess data**  
`python src/preprocess.py`  
Builds hourly per-machine tables (telemetry + event flags), computes gap statistics, event rates, and autocorrelation decay, then writes `preprocessed/machines/machine_{id}.csv` plus metadata in `preprocessed/metadata/` (including `recommended_params.json`).

2) **Run causal methods**  
`python src/run_causal_methods.py`  
Z-scores numeric columns (telemetry-only by default), drops rare/constant columns, and runs four methods with `tau_max=7`/`alpha=0.05`: PCMCI (ParCorr), VARLiNGAM, Dynotears, and Granger. Saves edges and per-run JSONs under `results/method_runs/machine_{id}/`.

3) **Analyze the results of the methods**  
`python src/analyze_methods.py`  
Normalizes variable names, filters to telemetry, computes edge frequencies per method, Jaccard overlaps between methods, and saves summary CSVs + plots (edge counts, runtimes, Jaccard heatmap) to `results/plots/`.

4) **Find invariant edges**  
`python src/find_invariant_edges.py`  
Consumes `edge_frequency_by_method.csv` and selects edges agreed upon by at least `MIN_METHODS` and `MIN_FREQ`, writing `results/plots/invariant_edges.csv`.

5) **Visualize invariant edges**  
`python src/analyze_invariant_edges.py`  
Builds bar charts for top invariant edges, counts by lag, and per-lag adjacency heatmaps in `results/plots/edge_plots/`.

6) **Per-machine graphs**  
`python src/plot_machine_graphs.py`  
Draws circular layouts for each machine showing edges per method and a consensus graph (edges present in ≥ `MIN_METHODS_FOR_CONSENSUS` methods). Outputs to `results/plots/machine_graphs/`.

## Docker
Build and run everything with Docker (from this directory):

Manual commands:
```bash
# Build image
docker build -t pdm-causal -f docker/Dockerfile .

# Create host output dirs
mkdir -p preprocessed results

# Step 1: preprocess
docker run --rm -v "$(pwd)/preprocessed:/app/preprocessed" -v "$(pwd)/results:/app/results" pdm-causal python src/preprocess.py
# Step 2: causal methods
docker run --rm -v "$(pwd)/preprocessed:/app/preprocessed" -v "$(pwd)/results:/app/results" pdm-causal python src/run_causal_methods.py
# Steps 3-6: analyses and plots
docker run --rm -v "$(pwd)/preprocessed:/app/preprocessed" -v "$(pwd)/results:/app/results" pdm-causal bash -c "python src/analyze_methods.py && python src/find_invariant_edges.py && python src/analyze_invariant_edges.py && python src/plot_machine_graphs.py"
```

Makefile shortcuts (also from this directory):
```bash
# Build image
make build
# Run preprocess → methods → analyses in sequence
make pipeline
# Or run individual stages
make preprocess
make methods
make analyze
```
