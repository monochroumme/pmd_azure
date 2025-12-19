IMAGE ?= pdm-causal
PWD := $(shell pwd)

.PHONY: build preprocess methods analyze pipeline

build:
	docker build -t $(IMAGE) -f docker/Dockerfile .

preprocess: build
	mkdir -p preprocessed results
	docker run --rm -v "$(PWD)/preprocessed:/app/preprocessed" -v "$(PWD)/results:/app/results" $(IMAGE) python src/preprocess.py

methods: build
	mkdir -p preprocessed results
	docker run --rm -v "$(PWD)/preprocessed:/app/preprocessed" -v "$(PWD)/results:/app/results" $(IMAGE) python src/run_causal_methods.py

analyze: build
	mkdir -p preprocessed results
	docker run --rm -v "$(PWD)/preprocessed:/app/preprocessed" -v "$(PWD)/results:/app/results" $(IMAGE) bash -c "python src/analyze_methods.py && python src/find_invariant_edges.py && python src/analyze_invariant_edges.py && python src/plot_machine_graphs.py"

pipeline: preprocess methods analyze
