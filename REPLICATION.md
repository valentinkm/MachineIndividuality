# Replication

## Prerequisites

```bash
# Exact environment (linux-64): installs the package builds listed in the lock file, no solving
micromamba create -n mi_replication --file conda-linux-64.lock
micromamba activate mi_replication

# Other platforms: solve from the specification (package builds will differ)
micromamba create -f environment.yml
```

`conda-linux-64.lock` pins every package to an exact conda-forge build (R 4.4.2, lme4 1.1-38, Matrix 1.7-4). The `Dockerfile` installs from the same lock file:

```bash
docker build --platform linux/amd64 -t machine-individuality .
```

The image contains the code and the environment but no data. The pipeline reads the cleaned ratings from `outputs/raw_behavior/model_norms_clean/{stochastic,deterministic}/*.csv` (uncompressed; checksums in `resources/data_manifest/`) and writes everything below `outputs/` and `publication_plots/`, so mount both.

The cleaned ratings are available on OSF (<https://doi.org/10.17605/OSF.IO/T9S3M>) as 20 gzip-compressed files. Decompress them into `outputs/raw_behavior/model_norms_clean/{stochastic,deterministic}/` and verify them with `resources/data_manifest/model_norms_clean.csv.sha256`:

```bash
# In the repository root; /path/to/model_norms_clean is the folder downloaded from OSF.
for d in stochastic deterministic; do
    mkdir -p outputs/raw_behavior/model_norms_clean/$d
    for f in /path/to/model_norms_clean/$d/*.csv.gz; do
        gunzip -c "$f" > outputs/raw_behavior/model_norms_clean/$d/"$(basename "$f" .gz)"
    done
done
manifest="$PWD/resources/data_manifest/model_norms_clean.csv.sha256"
(cd outputs/raw_behavior/model_norms_clean && sha256sum -c "$manifest")
```

Step 5 (human alignment) additionally reads the human norms from `data/psychNorms.csv`, which is in neither the repository nor the image. The file is part of the psychNorms metabase (Hussain et al., 2024, [arXiv:2412.04936](https://arxiv.org/abs/2412.04936)), which the authors make available at <https://github.com/Zak-Hussain/psychNorms>: unpack `psychNorms.zip` from there (`psychNorms.csv`, sha256 `466e737e6b05b71e5be7cb98bde147f15e08d908d131b08a4914a9d517597f6b`), put the file in a local `data/` folder, and mount that folder at `/work/data` as a third volume:

```bash
docker run --rm --platform linux/amd64 \
    -v /path/to/outputs:/work/outputs \
    -v /path/to/publication_plots:/work/publication_plots \
    -v /path/to/data:/work/data \
    machine-individuality \
    bash src/analysis/run_pipeline_server.sh --start 1
```

Worker counts default to a 128-thread server and can be lowered with environment variables (`-e LMM_WORKERS=4 -e SIM_WORKERS=4 ...`; see `bash src/analysis/run_pipeline_server.sh --help`). One LMM fit needs about 4.5 GB of memory. Steps 1, 5 and 6 read all ratings into memory, in test mode too: in the image, step 1 used about 21 GB, and step 5 exceeded 32 GB (step 6 loads the same data). With less memory, run steps 1 to 4 only (`--stop 4`). All processes run with one BLAS/OpenMP thread.

## Step 1: Data Generation

> **Note:** This step requires a CUDA-capable GPU with vLLM installed. The commands below run the offline route. Part of the published ratings was collected through OpenAI-compatible vLLM endpoints (query functions in `src/psychnorms/adapter.py`); the script that drove the endpoints is not included. The `backend` column of the ratings files marks the route of each rating. The raw behavioral data of all models is available on OSF: [10.17605/OSF.IO/T9S3M](https://doi.org/10.17605/OSF.IO/T9S3M).

```bash
# Deterministic (T=0, 1 rep per cue×norm)
PYTHONPATH=src python -m psychnorms.generate --model qwen32b --temperature 0.0

# Stochastic (T=1.0, 5 reps per cue×norm)
PYTHONPATH=src python -m psychnorms.generate --model qwen32b --temperature 1.0 --repetitions 5

# Or submit all models via SLURM
./src/slurm/submit_all_models.sh
```

## Step 2: Analysis Pipeline

The full analysis pipeline is orchestrated by `src/analysis/run_pipeline_server.sh`:

```bash
# Full pipeline (Steps 0–8)
bash src/analysis/run_pipeline_server.sh

# Quick test (2 norms, 1000 words — verifies full pipeline in minutes)
bash src/analysis/run_pipeline_server.sh --test

# Resume from a specific step (e.g., skip postprocessing)
bash src/analysis/run_pipeline_server.sh --start 1

# Run only LMM core (skip extension/specificity/figure)
bash src/analysis/run_pipeline_server.sh --skip-ext
```

**Pipeline steps:**

| Step | Script | Description |
|------|--------|-------------|
| 0 | `postprocess_pipeline.py` | Clean raw CSVs → stochastic/deterministic splits |
| 1 | `LMM/01_prepare_arrow_shards.py` | Shard clean CSVs → per-norm Parquet files |
| 2 | `LMM/02_lmm_per_norm_full_server.R` (+ `LMM/lmm_fit.R`) | Fit crossed random-effects model per norm, with convergence check |
| 3 | `LMM/03_plot_variance_partitioning.R` + `04_extract_random_effects.R` | Merge per-norm results, extract BLUPs |
| 4 | `LMM/05_test_bias_consistency.R` | Test bias consistency across norms |
| 5 | `EXTENSION/01_human_alignment.py` | Human correlation + mode analysis |
| 6 | `SPECIFICITY/01_inter_norm_predictability.py` | Ridge regression specificity ratios |
| 7 | `LMM/06_combined_figure_publication.R` | Generate Figure 1 (Panel A + B) + summary tables |
| 8 | `SIMULATION/` | Parametric null simulation (N=100 bootstrap) |

**Convergence of the LMM fits.** With ~5.3M ratings per norm, the REML criterion is about a million times flatter along the model variance (10 models) than along the other parameters. Started from lme4's default values, BOBYQA can stop far from the optimum in that direction while reporting successful convergence. `LMM/lmm_fit.R` therefore starts the optimizer at ANOVA moment estimates and then refines and verifies the solution by parabolic interpolation along each parameter (details in the file header). Model, REML criterion and optimizer are unchanged. Step 2 writes the diagnostics of every fit to `lmm_fit_checks.csv`; a fit that fails the check stops the pipeline. `LMM/07_verify_lmm_fits.R` runs slower, independent checks on a finished fit (criterion at other solutions, restart, other optimizers).

**Numerical reproducibility.** In the locked environment, repeated runs on the same machine give byte-identical result tables for the LMM fits. The specificity tables agree to 1e-15 with a run-dependent row order. PDFs differ in their timestamps; `figure1_combined.pdf` also differs in the horizontal jitter of points in panel B, which follows the row order of the specificity tables. The image run under CPU emulation (linux/amd64 on Apple silicon) differs from the x86-64 server in the last digits: variance shares agree to better than 0.001 percentage points. A native x86-64 Docker host has not been tested. In the image, steps 1 to 4 were run (steps 1 to 3 at full size for two norms); steps 5 to 8 were run in the locked environment on the server only. The null simulation (step 8) assigns its random draws by row, with one recorded seed per iteration; its input files are written in sorted file order, so the simulated data do not depend on the directory order of the ratings files (they did before, which is why the published simulation used different null data sets than a rerun on another machine with the same seeds).

## Step 3: Publication Figure

After the pipeline completes, the publication figure is at `publication_plots/figure1_combined.pdf`. The layout used in the paper is written to `figure1_combined_short.pdf` by `Rscript src/analysis/LMM/06_combined_figure_publication.R --short`.
