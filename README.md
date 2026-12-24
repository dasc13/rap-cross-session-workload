# Retrieval-augmented personalisation for cross-session EEG workload detection

Code, split schedules and per-participant results for

> C. Das, J. K.-W. Wong and S. H. Ling, "Session Identity Dominates Retrieval Neighbourhoods in Retrieval-Augmented Personalisation for Cross-Session EEG Workload Detection" (submitted to *IEEE Transactions on Cognitive and Developmental Systems*).

The study asks whether a frozen workload classifier can be personalised across recording sessions by retrieving a user's own past EEG epochs, and why it largely cannot. Retrieval neighbourhoods in frozen foundation-model embeddings (LaBraM, REVE) and in log band power are dominated by recording session rather than workload level.

## Registered analyses

The primary cross-session test was registered on OSF before its test data were opened:

- C1 (version-1 data, uninformative because of duplicated recordings): https://osf.io/2ravh
- C1b (Amendment 1, seven unseen version-4 recordings): https://osf.io/t8xnf

The registered plan is `doc/Paper1_Locked_Analysis_Plan.md` (PDFs of v1.3 and v1.4 are in `doc/OSF/`). `src/run_c1.py` hashes this file at that path, so do not move it. All other analyses are exploratory, as stated in the paper (Supplementary Table S15).

## Data (not included)

| Dataset | Source | Place in |
|---|---|---|
| STEW (Lim et al., 2018) | IEEE DataPort, "STEW: Simultaneous Task EEG Workload Data Set" | `data/STEW Dataset/` |
| COG-BCI **version 4** (Hinss et al., 2023) | https://doi.org/10.5281/zenodo.7413650 | `data/COG-BCI/` (`sub-XX/ses-SY/eeg/*.set`) |

Use COG-BCI **version 4**. Version 1 contains duplicated recordings (IDs 17-24 and 27 share all 36 files, 25 and 28 share a session). The analyses use the 27 unique recordings (IDs 1-26 and 29). See `doc/COGBCI_v1_duplicate_report.csv` and `doc/cogbci_v4_manifest.csv`. `src/verify_cogbci_v4.py` and `src/check_cogbci_duplicates_full.py` reproduce the check.

## Model weights (not included)

- **LaBraM-base**: clone https://github.com/935963004/LaBraM into `external/LaBraM` and place `labram-base.pth` in `checkpoints/` (see `src/load_encoder.py`).
- **REVE-base**: `pip install "braindecode[hug]>=1.3"` and accept the model terms at https://huggingface.co/brain-bzh/reve-base (see `src/encoders_extra.py`).

## Environment

```
conda env create -f environment.yml
conda activate eeg
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-pip.txt
```

## Reproducing the results

All scripts are in `src/` and are run from that folder. The `.bat` files list the exact commands. On Linux or macOS, run the same lines in a shell.

| Step | Script | Produces |
|---|---|---|
| STEW embeddings and within-session analyses | `run_a1_diagnostics.py`, `stew_store_labels.py`, `head_strength.py` (commands in `run_canonical_20seeds.bat`) | Main Table III, Supplementary Tables S1, S2, S8, S10 |
| COG-BCI embeddings (development and unseen sets) | `prep_cogbci.py`, then `make_v4all_cache.py` | `results/cogbci_<representation>_v4all/embeddings.npz` |
| Registered confirmatory test C1b | `run_c1.py`, `c1_stats.py` | `results/c1b_v4_unseen/` |
| Full-sample cross-session analyses | `run_v4all.bat` (`run_cross_session.py`, `run_decay.py`, `run_review_arms.py`, `f1_stats.py`, `subject_level_stats.py`) | Main Tables IV and V, Supplementary Tables S3-S7, S11-S14 |
| Cross-fitted thresholds for self-labelled stores | `run_xfit.bat` | `*_xfit*` result folders |
| Alignment baselines (CORAL, Euclidean alignment, Riemannian re-centring) | `run_alignment_baselines.bat` (`prep_alignment_caches.py`, `run_review_arms.py`) | Alignment comparison |
| Margin sensitivity (post hoc: two, three and seven points beside the registered five) | `margin_sensitivity.py` | `results/margin_sensitivity/`, Supplementary Table S18 |
| Neighbours in the seven unseen participants (post hoc) | `neighbours_unseen.py` | `results/neighbours_unseen/`, Supplementary Section S-IV |
| Session dominance or missing workload information (post hoc) | `explanations.py` | `results/explanations/`, Supplementary Table S19 |
| Figures | `make_fig_gains.py`, `make_fig_effects.py` (values), then `make_figs_v14.py` (final figures). `make_fig_similarity.py` is an earlier figure | Main Figs. 1 to 3 |
| Every number in the paper | `v010_numbers.py` | one JSON file of all reported values |

Splits use the balanced schedule in `src/splits.py`: three folds of nine participants, repeated with seven permutations (21 splits), so every participant is tested seven times. Each result folder contains its `split_schedule.csv`.

## Included results

`results/` holds the per-participant CSVs, summaries and run manifests (with input and output SHA-256 hashes) behind every table, so the statistics can be checked without rerunning the pipeline. Embedding caches are not included because they are derived from the datasets.

Some scripts in `src/` record earlier stages of the analysis (for example the version-1 and deduplication runs). They are kept for transparency, and the paper's Supplementary Table S15 records when each analysis was specified.

## Licence

Code: MIT (see `LICENSE`). Results and documentation in `results/` and `doc/`: CC BY 4.0.

## Citation

Please cite the paper above. A Zenodo DOI for this repository will be added on acceptance.
