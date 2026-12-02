# CMP189

## 1. Compilation

### System Prerequisites (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake python3-dev libflann-dev liblz4-dev libcairo2-dev pkg-config
```

### Python Dependencies
```bash
pip install -r requirements.txt
# Optional: compile nmslib with native CPU SIMD instructions (SSE/AVX2)
pip install --force-reinstall --no-binary :all: nmslib
```

### Build C++ Extension & Tests
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```
Building automatically copies the compiled `_vortex` Python extension into `python/vortex/`.

---

## 2. Obtaining the Datasets

All datasets are stored under `data/` (ignored by git).

### Synthetic Datasets (for the ANN Experiment)
`experiments/ann_experiment.py` automatically generates and caches the synthetic datasets on first run, or you can pre-generate them explicitly:
```bash
python3 experiments/generate_datasets.py
```

### SIFT1M & GIST1M Datasets (for the Seed Selection Experiment)
Download and verify the INRIA TexMex SIFT1M and GIST1M archives (`ftp://ftp.irisa.fr/local/texmex/corpus/`):
```bash
python3 experiments/download_datasets.py --datasets sift gist
```

---

## 3. Running the Experiments

### ANN Experiment
```bash
python3 experiments/ann_experiment.py
```
To re-render the PDF figures from saved JSON results without re-running the benchmark:
```bash
python3 experiments/ann_experiment.py --replot
```

### Seed Selection Experiment
Run on both SIFT1M and GIST1M (or pass `--datasets sift` / `--datasets gist` individually):
```bash
python3 experiments/seed_selection_experiment.py --datasets sift gist
```
To re-render the PDF figures from saved JSON results:
```bash
python3 experiments/seed_selection_experiment.py --replot
```
