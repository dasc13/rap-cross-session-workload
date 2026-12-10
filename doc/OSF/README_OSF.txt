Paper 1 - Locked analysis plan for a confirmatory test on unseen COG-BCI subjects
Chandan Das, University of Technology Sydney (with Steve Ling and Johnny Wong)
Registered: see the OSF registration date.

WHAT THIS REGISTRATION FIXES
The confirmatory test C1 of "Session Identity Dominates Retrieval Neighbourhoods: An Empirical
Study of Retrieval-Augmented Personalisation for Cross-Session Workload Detection in Passive EEG
Brain-Computer Interfaces": a cross-session true-labelled retrieval store against a population
head on COG-BCI N-back (Hinss et al., 2023), tested against a five-percentage-point benefit
(exact one-sided sign-flip test, Holm over LaBraM, REVE and band power), on subjects 21-29.

WHAT HAS AND HAS NOT BEEN SEEN
- Seen: COG-BCI subjects 1-20 and STEW. Every analysis in the current draft, including the
  +0.05 threshold, was developed on these and is exploratory.
- Not seen: COG-BCI subjects 21-29. Their archives were downloaded on 28 October 2026 and have
  never been extracted, embedded or analysed. Their SHA-256 hashes are in
  C1_unseen_zip_manifest.csv; extraction proceeds only if all nine match.

FILES
- Paper1_Locked_Analysis_Plan_v1.3.pdf / .md   the plan (C1 in section 4; order of steps in section 8)
- C1_unseen_zip_manifest.csv                    sizes and SHA-256 of sub-21.zip ... sub-29.zip
- run_c1.py, c1_stats.py                        the C1 analysis and its statistics
- prep_cogbci.py, check_cache_match.py          extraction, embedding and the integrity check
- run_manifest.py                               provenance record written by every run

CODE
Repository: https://github.com/dasc13/eeg-thesis-code
Commit at registration: 17462cd781fa5293c259bf95ab8f0da4533dd496 (git tag c1-registered)
C1 imports its head, temperature scaling, retrieval and fusion unchanged from
src/run_cross_session.py and src/run_a1_diagnostics.py at that commit.

ORDER OF OPERATIONS AFTER REGISTRATION
1. Re-embed subjects 1 and 20 and confirm they reproduce the existing cache.
2. Verify the nine archive hashes, then extract and embed subjects 21-29 only.
3. Run C1 once; record the SHA-256 of its outputs before running anything else.
4. Run the full-sample analyses (exploratory / partly confirmatory).
Any change to the plan or code after registration is logged, with its date and whether it was
made before or after any output from subjects 21-29 was seen, in section 10 of the plan.

No EEG data are included; COG-BCI is available from its authors (Hinss et al., 2023).
