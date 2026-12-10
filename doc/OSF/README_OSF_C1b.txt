Paper 1 - Amendment 1: replacement confirmatory test C1b on unseen COG-BCI version-4 recordings
Chandan Das, University of Technology Sydney (with Steve Ling and Johnny Wong)
Registered: see the OSF registration date. Amends the registration https://osf.io/2ravh (26 Nov 2026).

WHY THIS AMENDMENT
The original confirmatory test C1 (https://osf.io/2ravh) was run once on 27 Nov 2026. Its results exposed that
the dataset release used (COG-BCI version 1, Zenodo 10.5281/zenodo.6874129) contains duplicated recordings:
IDs 17-24 and 27 hold one recording in all 36 EEG data files, and IDs 25 and 28 share one session. Five of C1's
nine test IDs therefore carry a recording that was also in its training set, so C1 is uninformative. It is
reported as run. Full justification: plan v1.4, "Amendment 1", including the fact that C1's result had
supported the hypothesis.

WHAT IS REGISTERED
C1b: the same estimand, threshold (+0.05), exact one-sided sign-flip test, Holm correction over LaBraM, REVE and
band power, and decision rule as C1. Only the data change, to COG-BCI version 4 (Zenodo 10.5281/zenodo.7413650):
- unique-recording rule: where IDs share any data file, keep the lower ID (drop 27 and 28);
- development (training) recordings: IDs 1-17, 25, 26, 29;
- test recordings: version-4 IDs 18-24 (7), none of whose 252 data files occurs in version 1 or in any other
  participant; not extracted, embedded or inspected before this registration.
Power, estimated in advance: 0.97 (LaBraM), >0.99 (REVE), 0.56 (band power); 0.55 for all three.

FILES
- Paper1_Locked_Analysis_Plan_v1.4.pdf / .md   the plan with Amendment 1 and the deviations log (section 10)
- cogbci_v4_manifest.csv                        sizes, MD5 and SHA-256 of every version-4 file
- run_c1.py (--mode c1b), c1_stats.py, run_manifest.py, prep_cogbci.py, check_cache_match.py   analysis code

CODE
Repository: https://github.com/dasc13/eeg-thesis-code
Commit at registration: 113c49ec770af35e3273d395a7b06bd2afe8e535 (git tag c1b-registered)
No EEG data are included.
