# MachineIndividuality

**Replication code for:**  
Kriegmair, V. & Wulff, D. U. (2026). *Machine individuality: Separating genuine idiosyncrasy from response bias in large language models.*

## Overview

This repository generates psycholinguistic word ratings from 10 open-weight LLMs across 14 norms and analyzes them using crossed random-effects variance decomposition to separate shared consensus (Trait), systematic directional model bias (Bias), and stimulus-specific model individuality (Idiosyncrasy) from stochastic noise (Residual).

**Key result:** Model-specific idiosyncrasy accounts for 20.0% of variance on average (range: 11.0–35.2% across norms), robustly exceeding parametric null expectations. Cross-norm prediction analyses reveal these idiosyncrasies as coherent, model-specific semantic fingerprints (specificity ratios: 1.82–3.57).

## Repository Structure

| Directory | Description |
|-----------|-------------|
| `src/psychnorms/` | Data generation: vLLM inference, prompt templates, model adapters |
| `src/analysis/` | Full analysis pipeline (LMM variance partitioning, simulation, extension, specificity) orchestrated by `run_pipeline_server.sh` |
| `src/slurm/` | SLURM job scripts for HPC submission |
| `data/` | Human norms (`psychNorms.csv`); not in the repository, see [REPLICATION.md](REPLICATION.md) |
| `resources/` | Vocabulary list (107,083 cue words) and norm scale definitions |
| `supplementary/` | Supporting Information (Quarto source + rendered PDF) |
| `publication_plots/` | Final figures and tables (PDF), written by the pipeline (gitignored) |
| `outputs/` | Generated data and analysis results (gitignored) |

## Models

| Model | Parameters | Organization |
|-------|-----------|-------------|
| Qwen3-32B | 32B | Alibaba |
| Qwen3-235B-A22B | 235B (22B active) | Alibaba |
| Mistral-Small-24B | 24B | Mistral AI |
| gemma-3-27b-it | 27B | Google |
| gpt-oss-20b | 21B (3.6B active) | OpenAI |
| gpt-oss-120b | 117B (5.1B active) | OpenAI |
| OLMo-3.1-32B | 32B | Allen AI |
| Falcon-H1-34B | 34B | TII |
| granite-4.0-h-small | 32B (9B active) | IBM |
| phi-4 | 14B | Microsoft |

## Norms (14)

All norms are drawn from the [psychNorms](https://arxiv.org/abs/2412.04936) metabase (Hussain et al., 2024).

| Norm | Source |
|------|--------|
| Arousal | Warriner, Kuperman & Brysbaert (2013). *Behavior Research Methods*, 45(4), 1191–1207. |
| Concreteness | Brysbaert, Warriner & Kuperman (2014). *Behavior Research Methods*, 46(3), 904–911. |
| Valence | Mohammad (2018). *Proc. ACL*, 174–184. |
| Visual | Lynott, Connell, Brysbaert, Brand & Carney (2020). *Behavior Research Methods*, 52(3), 1271–1291. |
| Auditory | Lynott et al. (2020). *Behavior Research Methods*, 52(3), 1271–1291. |
| Gustatory | Lynott et al. (2020). *Behavior Research Methods*, 52(3), 1271–1291. |
| Olfactory | Lynott et al. (2020). *Behavior Research Methods*, 52(3), 1271–1291. |
| Haptic | Lynott et al. (2020). *Behavior Research Methods*, 52(3), 1271–1291. |
| AoA (Kuperman) | Kuperman, Stadthagen-Gonzalez & Brysbaert (2012). *Behavior Research Methods*, 44(4), 978–990. |
| AoA (Brysbaert) | Brysbaert & Biemiller (2017). *Behavior Research Methods*, 49(4), 1520–1523. |
| Morality | Troché, Crutch & Reilly (2017). *Frontiers in Psychology*, 8, 1787. |
| Gender Association | Scott, Keitel, Becirspahic, Yao & Sereno (2019). *Behavior Research Methods*, 51(3), 1258–1270. |
| Humor | Engelthaler & Hills (2018). *Behavior Research Methods*, 50(3), 1116–1124. |
| Socialness | Diveica, Pexman & Binney (2023). *Behavior Research Methods*, 55(2), 461–473. |

## Replication

Instructions for reproducing the results are in [REPLICATION.md](REPLICATION.md). It covers the software environment and Docker image, the data the pipeline needs, the pipeline steps including the null simulation, and how closely repeated runs agree.

## Citation

```bibtex
@article{kriegmair2026machine,
  title={Machine individuality: Separating genuine idiosyncrasy from response bias in large language models},
  author={Kriegmair, Valentin and Wulff, Dirk U.},
  year={2026}
}
```

## License

This work is licensed under a [Creative Commons Attribution 4.0 International License (CC BY 4.0)](http://creativecommons.org/licenses/by/4.0/).

[![CC BY 4.0](https://licensebuttons.net/l/by/4.0/88x31.png)](http://creativecommons.org/licenses/by/4.0/)
