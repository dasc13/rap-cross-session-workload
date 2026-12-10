# Locked analysis plan for the COG-BCI completion runs (Paper 1 and the follow-up projection study)

*Chandan Das · drafted 23 November 2026, revised 24 and 26 November and 1 December 2026 · version 1.4 (amendment 1; v1.3 registered at https://osf.io/2ravh on 26 November 2026) · C1 and §5 belong to Paper 1 (v0.9 onward); C2 and §6 belong to the follow-up study (Paper 2), since the projection was removed from Paper 1 in v0.9*

**Status.** This plan is fixed before COG-BCI subjects 21–29 are extracted, embedded or inspected in any form. It is committed to the repository and posted to OSF before extraction, and the commit hash and OSF timestamp are recorded in the decision log (D29). Any later change is a dated deviation, logged under §10 and reported in the paper.

**What has already been seen.** Every result in Paper 1 up to v0.7 comes from COG-BCI subjects 1–20 and STEW subjects 1–48. Those analyses were developed after seeing their data, so they are exploratory, and that includes the +0.05 threshold. Only subjects 21–29 are unseen. The nine-subject test in §4 is therefore the only confirmatory analysis this dataset can support.

---

## Amendment 1 (version 1.4, 1 December 2026): dataset version 4 and a replacement confirmatory test C1b

**Why.** C1 was run once on 27 November 2026, exactly as registered. Its output then revealed that the release used (COG-BCI version 1, Zenodo 10.5281/zenodo.6874129) contains duplicated recordings. A hash of all 36 EEG data files per participant (three sessions × 12 blocks) shows:
- **in version 1:** IDs 17, 18, 19, 20, 21, 22, 23, 24 and 27 hold one recording (17 with different channel labels), and IDs 25 and 28 share one session (12 of 36 files);
- **in version 4** (Zenodo 10.5281/zenodo.7413650): IDs 18–24 are distinct, but 17 = 27 (36 of 36 files) and 25 and 28 still share the same session.

As a result, five of C1's nine test IDs carry a recording that was also in its training set, and only two test recordings are fully independent. C1 is therefore uninformative. It is reported as registered, with this explanation (§10).

**Justification for replacing C1 with C1b.** The registry does not review submissions, so the reasons are stated here in full, as part of the registered record.

1. **C1 cannot answer its question.** This is a matter of logic, not preference.
   - Five of C1's nine test IDs (21–24, 27) carry the recording that also appears four times in its training set (IDs 17–20). For them, C1 evaluated the head on its own training data, not out of sample.
   - The sign-flip test treated those five IDs as five independent participants, although they are one recording giving five identical differences. Its p-values therefore overstate the evidence.
   - With the duplicates removed, at most four independent test recordings remain: 26 and 29, plus 25 and 28, which share a session. With three independent recordings the exact test has 2³ = 8 sign patterns, so the smallest attainable p is 0.125; no correction of C1 can reach α = 0.05. C1 is therefore **uninformative**: neither confirmation nor disconfirmation.
2. **The replacement is not outcome-driven.**
   - It was triggered by a data-integrity check (identical results for different IDs), not by the direction of C1's result.
   - **C1's result supported the hypothesis** (it rejected a five-point benefit for every representation). Setting it aside goes against the authors' interest.
   - C1b is fully specified, and this amendment registered, **before any version-4 data are extracted**.
   - C1 remains reported, as run, in every write-up.
3. **C1b is the same test on clean data.** The estimand, hypotheses, +0.05 threshold, representations, head, seeds, exact sign-flip test, Holm correction and decision rule are unchanged. Only the data change, chosen by a rule fixed before any version-4 data were opened: unique recordings only, and where IDs share files, keep the lower ID. The test recordings (version-4 IDs 18–24) are verified by hashing to share no EEG data file with version 1 or with any other participant.
4. **The cost is stated in advance.** With seven recordings the exact test has 2⁷ = 128 sign patterns; the smallest attainable p is 0.0078, and Holm needs the smallest of the three p-values to be ≤ 0.0167. The estimated power is given below. An inconclusive C1b is reported as inconclusive and not reinterpreted.

**Anticipated objections.**
- *"C1's results were seen before C1b was designed."* C1b contains no choice that knowledge of C1 could have tuned: everything except the data is identical to C1, and the data follow the rule in point 3.
- *"Why not drop the duplicates from C1?"* Fewer than four independent recordings would remain, and the test could not reach significance by construction (point 1).
- *"The development set also changes."* The development recordings move to version 4 because version 1 is known to be faulty; they remain the recordings used for development. The interim deduplicated version-1 rerun (deviation 4) is used only to estimate C1b's power, before registration.

**What changes.** Everything in v1.3 not changed below stays as registered.

| Item | v1.3 (registered) | v1.4 (this amendment) |
|---|---|---|
| Dataset | COG-BCI version 1 | **COG-BCI version 4** for every analysis from this amendment on. Download verified: all 34 files match the Zenodo MD5s; the manifest with SHA-256 is `cogbci_v4_manifest.csv`, and per-file hashes are in `cogbci_block_hashes.csv`. |
| Unique-recording rule | — | Where IDs share any EEG data file, **keep the lower ID**: keep 17 and drop 27; keep 25 and drop 28. Fixed before any version-4 data were extracted. Result: **27 unique recordings, IDs 1–26 and 29.** |
| Development set | sub-01 to sub-20 (version 1) | **IDs 1–17, 25, 26, 29** (version 4): 20 recordings. All were seen in version 1 (17 as the duplicated recording, and 25, 26 and 29 through C1). |
| Unseen set | sub-21 to sub-29 | **Version-4 IDs 18–24**: 7 recordings. None of their 252 data files occurs anywhere in version 1, and they match no other version-4 ID. They have not been extracted, embedded or inspected. |
| Channel set | 61 channels of the Paper 1 cache | Unchanged: the same 61 channels, applied to version 4. |
| Confirmatory test | C1 on sub-21–29 | **C1b** (below) on version-4 IDs 18–24. C1 stays reported as run. |
| C2 (Paper 2) | trained on 1–20, tested on 21–29 | Trained on the version-4 development set and tested on version-4 IDs 18–24, otherwise unchanged. |
| Full-sample analyses (§5) | 29 subjects, 3-fold × 7 | **27 unique version-4 recordings**, 3-fold (9/9/9) × 7 repeats (seeds 0–6). Run only after C1b and C2. |

**C1b (primary confirmatory test, replacing C1).** The estimand, hypotheses, test and decision rule are identical to C1 (§4):
- **Estimand:** Δ_r = mean over test recordings of [accuracy(cross-session oracle, store = sessions 1+2, true labels) − accuracy(population head)].
- **Data:** N-back, session-3 queries. The head is trained on the 20 development recordings (all sessions), with 20 seeds, exactly as in `run_c1.py`.
- **Test:** H0 Δ_r ≥ +0.05 against H1 Δ_r < +0.05; exact one-sided sign-flip test on dᵢ − 0.05 with **2⁷ = 128 sign patterns**; Holm over LaBraM, REVE and band power at family-wise α = 0.05; one-sided 95 % bootstrap upper bound (10,000 resamples, seed 0).
- **Feasibility, stated in advance.** The smallest attainable p is 1/128 = 0.0078. Holm requires the smallest of the three p-values to be ≤ 0.0167, so each representation can reject only if nearly all seven recordings fall below +0.05.
- **Power** (estimated before registration, 1 December 2026). The per-recording differences dᵢ from the interim deduplicated run (17 unique version-1 recordings, D33) have means +0.003 (LaBraM), +0.004 (REVE) and +0.002 (band power), with SDs 0.031, 0.018 and 0.069. They were centred on zero (true effect 0); 7 recordings were then drawn jointly for the three representations, with replacement, 4,000 times (seed 0), and the exact test and Holm correction applied. **Power to reject a five-point benefit: 0.97 for LaBraM, > 0.99 for REVE and 0.56 for band power; 0.55 for all three together.** (Without replacement: 1.00, 1.00, 0.53; 0.53 jointly.) The band-power test is underpowered, as C1's was, and this is stated in advance.
- **Decision rule:** if H0 is rejected, "in recordings not used for any development, the data are incompatible with a five-point benefit". If not, the result is reported as inconclusive at this sample size, with its interval, and is not reinterpreted.

**Order of operations (replaces §8 from step 2).**
1. Register this amendment on OSF before any version-4 data are extracted.
2. Extract and embed version-4 IDs 1–17, 25, 26 and 29 only (`prep_cogbci.py --tag v4dev`, channels fixed from the version-1 cache). Run the integrity check: version-4 data files of 1–16 match version 1.
3. Rerun the Paper 1 development analyses on the 20 version-4 development recordings.
4. Verify the archive hashes of IDs 18–24 against `cogbci_v4_manifest.csv`, then extract and embed them (`--tag v4unseen`).
5. Run C1b once (and C2 for Paper 2). Record the output SHA-256 hashes in the decision log before anything else is run on IDs 18–24.
6. Run the full-sample analyses (§5) on the 27 unique recordings.

---

## 1. Data

| Item | Fixed value |
|---|---|
| Dataset | COG-BCI (Hinss et al., 2023), three sessions about one week apart |
| Seen subjects | sub-01 to sub-20, used for model development and as the training pool in §4 |
| Unseen subjects | sub-21 to sub-29. The IDs are confirmed against the extraction manifest **before** any data are loaded; the manifest records file names, sizes and SHA-256 hashes. |
| Archive manifest | `doc/C1_unseen_zip_manifest.csv`: the nine archives as downloaded on 28 October 2026, never extracted, with byte sizes and SHA-256 hashes computed on 26 November 2026, before this plan was deposited. Extraction proceeds only if all nine hashes match. |
| Tasks | N-back 0/1/2 (primary); MATB easy/medium/difficult (secondary) |
| Preprocessing | As in D15 and Paper 1 §3.3, unchanged: 0.5–45 Hz band-pass, 50 Hz notch, 200 Hz resampling, 15 s trims, 4 s epochs, µV/100, the 61 channels common to all files (Cz and CP5 dropped for everyone, ECG removed) |
| Channel set | Fixed to the 61 channels stored in the Paper 1 caches (`results/cogbci_<encoder>/embeddings.npz`). It is **not** recomputed as the intersection over files when sub-21..29 are added, so adding subjects cannot change the representation of the seen subjects. A block lacking any of these channels counts as unreadable; it is not interpolated. |
| Exclusions | None a priori. A session is excluded only if its file cannot be read, a block of the task is unreadable or missing (so that one of the three levels is absent), or it has fewer than 30 epochs for a task, and any exclusion is logged with the reason. Interrupted sessions are included; excluding the subjects who have one is a stated sensitivity analysis. |
| STEW | Subjects 1–48, unchanged, re-run under the balanced split schedule of §3 |

## 2. Representations (frozen; no change after locking)

| Name | Definition |
|---|---|
| LaBraM, std. | LaBraM-base CLS (200-d), checkpoint as in D7/D13, standardised on training-subject statistics |
| REVE, std. | REVE-base, mean over final-layer tokens (512-d), per-channel z-score and ±15 SD clip, standardised on training-subject statistics |
| Band power | log Welch power in 5 bands × 61 channels, standardised on training-subject statistics |

The head is the multinomial logistic head trained with Adam (`train_head_k`), with temperature fitted on a 15 % held-out part of the training epochs. Retrieval uses cosine top-k with k = 5, an unweighted Laplace-smoothed count prior, and P_final ∝ P_head · P_prior / P_pop. None of these settings change.

## 3. Split schedules (replacing random 70/30 splits)

- **COG-BCI, full 29 (§5).** A three-fold partition of subjects (10 / 10 / 9), repeated 7 times with permutation seeds 0–6, giving 21 splits. Every subject is a test subject exactly 7 times.
- **STEW, 48 (§5).** A four-fold partition (12 test / 36 train), repeated 5 times with permutation seeds 0–4, giving 20 splits. Every subject is a test subject exactly 5 times. (This replaces 34/14 random splits, in which one subject was never drawn.)
- **COG-BCI, unseen-subject test (§4).** One fixed partition: train on sub-01 to sub-20 and test on sub-21 to sub-29. Twenty seeds vary only head initialisation, the temperature hold-out and the store/query half splits, so every unseen subject is tested in all 20.
- Within every split, the participant is the unit of inference: accuracy is averaged over the splits or seeds in which the subject was tested, then compared as a paired difference over unique subjects.

## 4. Confirmatory analyses — unseen subjects sub-21 to sub-29 only

**C1 (primary).** For each representation r ∈ {LaBraM, REVE, band power}, on N-back, session-3 queries:
- Estimand: Δ_r = mean over subjects of [accuracy(cross-session oracle, store = sessions 1+2 with true labels) − accuracy(population head)].
- Test: H0 Δ_r ≥ +0.05 against H1 Δ_r < +0.05, using an exact one-sided sign-flip test on dᵢ − 0.05 (2⁹ = 512 sign patterns). The three tests are Holm-corrected at family-wise α = 0.05. A one-sided 95 % bootstrap upper bound is also reported (10,000 resamples, seed 0).
- Decision rule: if H0 is rejected, the paper reports that "in subjects not used for any development, the data are incompatible with a five-point benefit". If it is not rejected, the result is reported as inconclusive at this sample size, with the interval, and is not reinterpreted.
- Power. This was estimated before locking by resampling 9 of the 20 seen subjects' differences, centred on zero, 4,000 times. Holm-corrected power is 0.74 for LaBraM, 0.99 for REVE and 0.57 for band power; the chance of rejecting all three is 0.48. The band-power test is underpowered, and this is stated in advance.
- The +0.05 threshold was set after the 20-subject results were seen. It is kept as the practical threshold for comparability and is not tuned further.

**C2 (projection replication, confirmatory for the follow-up study, Paper 2).** The projection configuration of §6 is trained on sub-01 to sub-20, with epoch selection on validation subjects drawn from those 20, and evaluated on sub-21 to sub-29.
- Estimand: Δ = cross-session oracle in the projected space minus the population head (the head is unprojected and trained on the centred features), on N-back, for LaBraM and REVE.
- Test: H0 Δ ≤ 0 against H1 Δ > 0, one-sided exact sign-flip test, Holm over the two encoders at α = 0.05.
- Reported alongside, not tested: the population store in the projected space, and the self-labelled store in the projected space (§6).
- Decision rule: the projection is called "replicated in unseen subjects" only if C2 rejects for an encoder. Otherwise the paper calls it exploratory, whatever the 29-subject estimates show.

## 5. Full-sample analyses (29 COG-BCI, 48 STEW; balanced splits)

These are reported as **estimates with 95 % bootstrap CIs and unadjusted permutation p-values**. They are labelled *partly confirmatory* for C1-type comparisons, because 20 of the 29 subjects were seen during development, and *exploratory* for everything else. No result in this section is described as significant in the abstract or conclusion.

- **F1.** The C1 comparison on all 29 subjects, with the same test and Holm correction, labelled partly confirmatory.
- **F2.** Every arm in Paper 1 Table 5, for N-back and MATB.
- **F3.** Decay (Table 4), using `run_decay.py` unchanged.
- **F4.** Neighbour composition (Table 6): the same-session share of a mixed store against the store share, the cross-session same-label rate for top-5 and top-1, and the class-matched null.
- **F5.** Self-labelled stores: nested τ* as the reported estimand, and fixed τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9} as a sensitivity curve. Where nested and fixed results disagree, both are reported in the same sentence.
- **F6.** Alignment: per-session centring (transductive, labelled an upper bound); rest-centring; and the causal running mean with a 60-epoch warm-up, **scored against the unaligned head on exactly the same post-warm-up epochs** (`baseline@none_postwarm_w60`). The running-mean result enters the text only through this matched Δ.
- **F7.** The sequential write-back loop, with 3 block orders per subject and τ ∈ {0.5, 0.8}, plus the true-label loop.
- **F8.** Retrieval-rule ablations: k ∈ {1, 3, 5, 10, 20, 50}, cosine weighting, no smoothing, no class-prior correction, and fusion against the prior alone, both within and across sessions.
- **F9.** Sensitivity analysis: the C1 and F1 comparisons excluding subjects with an interrupted session.

Secondary estimates use Hodges–Lehmann with Wilcoxon tests and are reported in the supplement. Disagreements with the permutation results are listed, not resolved by choosing one.

## 6. Projection — locked configuration and arms

| Setting | Value |
|---|---|
| Input | per-session centred, standardised features (`--input session_centre --standardise`) |
| Architecture | one-hidden-layer MLP (`--arch mlp`), output 64-d |
| Loss | supervised contrastive. Positives: same subject, same label, different session. Negatives: same subject, different label. Same-label same-session pairs are masked. No cross-subject positives. |
| Optimisation | temperature 0.1, 40 epochs, 12 epochs per (session, label) cell per batch, Adam with lr 1e-3 and weight decay 1e-4 |
| Epoch selection | on validation subjects (20 % of training subjects), using the score = cross-session same-label rate − same-session share; never on test subjects |
| Head | unprojected, trained on training subjects excluding the validation subjects |
| Arms | cross-session oracle, population store, within-session oracle and retrieval-only, all in the projected space; **new: the self-labelled cross-session store in the projected space** (store labels = head predictions gated at τ*, nested, and at fixed τ = 0.5) |
| Cells | N-back: LaBraM, REVE, band power. MATB: REVE (and the others for completeness) |
| Run tag | `--tag locked_v1` |

**Configurations already tried on sub-01 to sub-20 (all reported in the paper's configuration table).**
- linear map without alignment;
- MLP without alignment;
- linear map with centring;
- MLP with centring, default settings (this locked configuration; its first run's folder was overwritten);
- MLP with centring at 128-d, T = 0.05, 60 epochs (chosen after seeing test results; exploratory);
- MLP with centring plus cross-subject positives.

No further configuration search is run on any test subject. Any further tuning uses inner validation subjects only and is reported as a deviation.

## 7. Multiplicity and language

- Hypothesis tests that carry confirmatory language: C1 (Holm over 3, Paper 1) and C2 (Holm over 2, Paper 2) only.
- Everything else is an effect estimate with a 95 % CI. "Significant" is not used for these in the abstract, discussion or conclusion; the text says "an exploratory estimate of +x [lo, hi]".
- The +0.05 threshold is called a practical-significance threshold fixed after the 20-subject results were seen, not "pre-specified", except as applied to C1 and F1, for which it was fixed before subjects 21–29 were extracted.

## 8. Order of operations

1. Commit this plan, post it to OSF, and record the hash and timestamp in D29.
2. Implement the code changes below and test them only on synthetic data and on sub-01 to sub-20 (C1: `src/run_c1.py`, `src/c1_stats.py`, `src/check_cache_match.py`, and `src/prep_cogbci.py --tag --channels_from`; integrity check: re-embedding sub-01 and sub-20 must reproduce the Paper 1 cache):
   - balanced split schedule (`--split_schedule balanced`);
   - unseen-subject mode (`--train_subjects 1-20 --test_subjects 21-29`);
   - the self-labelled arm in the projected space;
   - a run manifest written by every script (git hash, arguments, library versions, checkpoint hashes, subject IDs, seeds, timestamps);
   - checkpoint and validation-curve saving for the projection.
3. Extract and embed sub-21 to sub-29 and write the extraction manifest.
4. Run C1 and C2 first, and record the output files' SHA-256 hashes in the decision log before running anything else.
5. Run §5 and the §6 full-sample arms.
6. Write up. The unseen-subject results are reported as they come out, including if they contradict the 20-subject results.

## 9. Reproducibility package (supplement or repository)

- data version and the extraction and exclusion manifests;
- split schedules, generated deterministically from the seeds above and saved as CSV;
- preprocessing parameters and channel list;
- encoder checkpoint identifiers and hashes;
- all seeds;
- projection configurations, checkpoints, logs and validation curves for every configuration in §6;
- scripts that regenerate every table and figure from `results/`;
- this plan, with its commit hash and OSF timestamp.

## 10. Deviations

Each entry gives the date, what changed, why, and whether it was made before or after any unseen-subject output was seen.

1. **27 Nov 2026: C1 run.** C1 was run once, as registered, from commit 17462cd. It rejected a five-point benefit for all three representations (LaBraM Δ −0.058, REVE −0.054, band power −0.036; Holm p ≤ .008).
2. **30 Nov – 1 Dec 2026: duplication found; C1 uninformative.** This was found *after* C1 output was seen, because five test IDs had identical results. C1 is reported as run and declared uninformative; nothing about C1 is changed or rerun.
3. **1 Dec 2026: Amendment 1.** The dataset moves to version 4; the keep-the-lower-ID rule is adopted; C1b replaces C1 on version-4 IDs 18–24; the C2 and full-sample sets change accordingly. All of this was made after C1 output was seen, but before any version-4 data were extracted or embedded.
4. **1 Dec 2026: interim deduplicated rerun (D33).** The Paper 1 development analyses were rerun on the 17 unique version-1 recordings, as a check only; these numbers are not the paper's results. `run_cross_session.py`, `run_decay.py` and `run_review_arms.py` gained a `--cache_tag` option.
5. **1 Dec 2026: technical fix to `prep_cogbci.py` (after registration of Amendment 1; before any version-4 ID 18–24 was extracted or any C1b output existed).** In version 4, the archives of subjects 3–29 nest the subject folder twice (`sub-03/sub-03/ses-S1/…`), while subjects 1 and 2 do not. The registered code therefore found no sessions for subjects 3 onwards. A helper (`subject_root`) now accepts either layout. Nothing that is computed changes: preprocessing, channels and embeddings are as registered, and the integrity check of IDs 1–16 against version 1 verifies this.
