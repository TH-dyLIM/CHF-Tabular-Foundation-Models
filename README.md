# General-purpose tabular foundation models for critical heat flux

Code, predictions and corrected database rows for the manuscript

**General-purpose tabular foundation models outperform a domain-specific foundation model for critical heat flux prediction across fluids and geometries**
Doyeong Lim, Department of Nuclear Engineering, Chosun University, Republic of Korea

Nine general-purpose tabular foundation models are used with frozen weights, and the critical heat flux (CHF) data are supplied only as context. They are compared with CHF-PT, a foundation model trained on CHF data, and with 14 tuned conventional and deep-learning models on the database and partitions of CHF-PT (32,271 points, seven fluids, 15 geometries).

![Predicted and measured CHF](figures/main_parity.png)

| Test set, 3,219 points (MAPE, %) | All points | Mean of 19 fluid-geometry domains |
|---|---|---|
| Nori 1.5 (selected on validation data) | 4.0 | 9.0 |
| Gaussian process (best tuned model) | 5.6 | 10.4 |
| CHF-PT | 7.5 | 19.6 |

No model was reliable for an unseen geometry without any point from it. The manuscript describes the other limits.

## Contents

```text
src/       benchmark runs (run_*), analysis (analyze_*, loso_boot), tables and figures (make_*, ate_*)
results/   stored predictions of all models (row_id or idx, predicted CHF), so the tables can be rebuilt without a GPU
data/      list of the corrected database rows, source names of the water-tube database
figures/   figures of the main benchmark; the other result figures are written here
ate/       LaTeX tables are written here
```

In `results/`, `row_id` is the identifier of the CHF-PT database. `idx` is the row number of `data/chf_tube_nrc.csv`, which `src/build_dataset.py` writes.

## Database errors

`data/database_corrections.csv` lists 358 corrected rows of the released CHF-PT database (v1.1), one line for each changed value:

- 282 rows from the NRC table, whose columns were displaced, so that the CHF column holds the inlet subcooling. They were checked against the NRC table (ML22264A009).
- 76 rows of fusion tubes, whose diameter differs from the original report (JAERI-Data/Code 97-033).

The main comparison uses the database as released. `src/build_corrected.py` builds the corrected one.

## Data and weights to download

They are not redistributed here.

| Put it in | Source |
|---|---|
| `external/CHF-PT/` | the repository https://github.com/zhouzhouwen/CHF-PT |
| `data/raw_zhou/chf_public.csv` | public NRC/NEA water-tube data in https://github.com/zhouzhouwen/cutting-edge-artificial-intelligence-methods-for-prediction-of-critical-heat-flux |
| `data/raw_lut/2006LUTdata.txt` | 2006 look-up table (504 rows, 23 columns, kW/m2) |
| `data/raw_nrc/ML22264A009.txt` | text of the NRC attachment ML22264A009 (`pdftotext -layout`) |
| `models_fm/<owner>__<name>/` | model weights from Hugging Face, table below |

| Model | Hugging Face repository | Revision | Package |
|---|---|---|---|
| Nori 1.5 | Synthefy/Nori-1-5 | 91af734 | synthefy-nori 0.27.0 |
| Kumo Tabular, large | nvidia/Kumo-Tabular | 42d43f7 | structured-data-models 0.4.0 |
| EXAONE Tabular 1.0 | LG-AI-Research/EXAONE-Tabular | cc9242c | exaonetabular 1.0.0 |
| TabPFN-3 | Prior-Labs/tabpfn_3 | 24a16a8 | tabpfn 10.5.0 |
| TabFM 1.1 | google/tabfm-1.1.0-pytorch | d7cfd3b | tabfm 1.0.1 |
| TabICLv2 | downloaded by the package | 4dcd344 | tabicl 2.2.1 |
| Mitra-2 | autogluon/mitra-regressor-2 | 246c7d3 | autogluon.tabular 1.6.4 |
| TabDPT 1.3 | Layer6/TabDPT | a5ca6e0 | tabdpt 1.3.2 |
| TabPFN v2 | Prior-Labs/TabPFN-v2-reg | 02a4470 | tabpfn 10.5.0 |

## Rebuild the tables and figures from the stored predictions

Python 3.12. Run from the repository folder. No GPU is needed.

```bash
pip install -r requirements.txt
export PYTHONPATH=src                     # PowerShell: $env:PYTHONPATH = "src"
python src/build_dataset.py               # water-tube table
python src/trend_queries.py               # query rows of the trend tests
python src/build_corrected.py             # corrected database
python src/make_main_table.py             # all models, with bootstrap intervals over publications
python src/make_main_figs.py parity ranking heat transfer
python src/analyze_corrected.py           # database errors, input ablation, sensitivities
python src/loso_boot.py                   # unseen data sets
python src/make_ate_bench.py              # published water-tube configurations
python src/make_ate_tables.py             # database and source tables
python src/make_ate_figs2.py fewshot hot curve
python src/ate_uq_trend.py                # prediction intervals and trends
python src/analyze_phase3.py              # new source with few points, fine-tuning
python src/analyze_p4_val.py              # tuned baselines, independent tubes
```

## Repeat the model runs

These need a GPU. An RTX 3090 with 24 GB was used. Nori and Mitra-2 need environments of their own, because their packages pin different versions of PyTorch and pandas. Finished files are skipped, so delete a result to repeat it.

| Benchmark | Scripts |
|---|---|
| Full database, foundation models | `run_bench_fm.py <model>`, `run_bench_v2.py` (TabPFN v2) |
| Full database, tuned models | `run_bench_all.py`, `run_bench_hpo.py`, `run_bench_svr.py`, `run_bench_svr_final.py` |
| CHF-PT, released weights and retraining | `run_chfpt_heldout.py`, `run_p4_chfpt.py` |
| Unseen data set and unseen geometry | `run_p4_energy.py`, `run_bench_transfer.py` |
| Published water-tube configurations | `run_lit_protocols.py`, `run_lit_fm.py`, `run_lit_curve.py` |
| New source with few points | `run_tune.py`, `run_p4_tune.py`, `run_p4_tune2.py`, `run_validate.py`, `run_p4_val.py`, `run_p4_val2.py`, `run_finetune.py` |
| Two-phase inlet | `run_unseen_xin.py`, `run_p4_aug.py` |
| Intervals, trends, removed inputs, corrected data | `run_ate_extra.py <job>` |

The head of each script gives its arguments.

## License

The code is under the MIT License (`LICENSE`). The license does not cover the database, the look-up table or the model weights, which remain under the terms of their owners. The stored predictions of TabPFN-3, TabFM and EXAONE Tabular were generated under non-commercial or research licenses and may be used only for non-commercial purposes.

## Contact

Doyeong Lim, dylim26@chosun.ac.kr
