@echo off
REM Paper 1, D51 (10 Dec 2026): cross-session alignment baselines requested in the TCDS pre-submission review.
REM Exploratory (not in the OSF registrations; to be recorded in Table S15). Same 27 recordings and
REM balanced 21-split schedule as run_v4all.bat. Earlier results are not overwritten.
REM Run from C:\code\eeg_thesis\src:   run_alignment_baselines.bat
setlocal
set PY=C:\condaenvs\eeg\python.exe
set A=--seeds 7 --split_schedule balanced --folds 3 --standardise --cache_tag v4all --no_sequential

REM 1. Raw-signal caches: Euclidean-aligned band power, Riemannian tangent space (unaligned and re-centred)
if not exist ..\results\cogbci_riemannrc_v4all\embeddings.npz (
  %PY% prep_alignment_caches.py || goto :err
)

REM 2. CORAL in embedding space for the three existing representations (output folders end in _coral)
for %%E in (labram reve bandpower) do (
  for %%F in (nback matb) do (
    %PY% run_review_arms.py --encoder %%E --family %%F %A% --modes none,session_centre,session_coral --out_suffix _coral || goto :err
  )
)

REM 3. The new representations through the same arms (baseline, cross-session oracle, controls, diagnostics)
for %%E in (bandpowerea riemannts riemannrc) do (
  for %%F in (nback matb) do (
    %PY% run_review_arms.py --encoder %%E --family %%F %A% --modes none,session_centre || goto :err
  )
)

REM 4. Participant-level statistics for all new folders
%PY% subject_level_stats.py --dirs cogbci_labram_nback_std_review_bal_v4all_coral cogbci_labram_matb_std_review_bal_v4all_coral cogbci_reve_nback_std_review_bal_v4all_coral cogbci_reve_matb_std_review_bal_v4all_coral cogbci_bandpower_nback_std_review_bal_v4all_coral cogbci_bandpower_matb_std_review_bal_v4all_coral cogbci_bandpowerea_nback_std_review_bal_v4all cogbci_bandpowerea_matb_std_review_bal_v4all cogbci_riemannts_nback_std_review_bal_v4all cogbci_riemannts_matb_std_review_bal_v4all cogbci_riemannrc_nback_std_review_bal_v4all cogbci_riemannrc_matb_std_review_bal_v4all || goto :err
echo DONE
goto :eof
:err
echo FAILED -- stopping; send the error above
exit /b 1
