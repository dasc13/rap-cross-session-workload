@echo off
REM Paper 1 on COG-BCI v4 (plan v1.4): every COG-BCI development analysis on the 20 unique v4 recordings (IDs 1-17, 25, 26, 29).
REM Run from the src folder. Reads results\cogbci_<enc>_v4dev; writes *_v4dev result folders. IDs 18-24 are never read.
setlocal
set PY=python
set S=20
for %%E in (labram reve bandpower) do (
  for %%F in (nback matb) do (
    %PY% run_cross_session.py --encoder %%E --family %%F --seeds %S% --standardise --cache_tag v4dev || goto :err
    %PY% run_decay.py         --encoder %%E --family %%F --seeds %S% --standardise --cache_tag v4dev || goto :err
    %PY% run_review_arms.py   --encoder %%E --family %%F --seeds %S% --standardise --cache_tag v4dev || goto :err
  )
)
for %%E in (labram reve bandpower) do (
  %PY% run_cross_session.py --encoder %%E --family nback --seeds %S% --standardise --exclude_interrupted --cache_tag v4dev || goto :err
)
%PY% subject_level_stats.py --dirs cogbci_labram_nback_std_v4dev cogbci_labram_matb_std_v4dev cogbci_reve_nback_std_v4dev cogbci_reve_matb_std_v4dev cogbci_bandpower_nback_std_v4dev cogbci_bandpower_matb_std_v4dev cogbci_decay_labram_nback_std_v4dev cogbci_decay_labram_matb_std_v4dev cogbci_decay_reve_nback_std_v4dev cogbci_decay_reve_matb_std_v4dev cogbci_decay_bandpower_nback_std_v4dev cogbci_decay_bandpower_matb_std_v4dev cogbci_labram_nback_std_review_v4dev cogbci_labram_matb_std_review_v4dev cogbci_reve_nback_std_review_v4dev cogbci_reve_matb_std_review_v4dev cogbci_bandpower_nback_std_review_v4dev cogbci_bandpower_matb_std_review_v4dev cogbci_labram_nback_std_xint_v4dev cogbci_reve_nback_std_xint_v4dev cogbci_bandpower_nback_std_xint_v4dev || goto :err
echo DONE
goto :eof
:err
echo FAILED -- stopping; send the error above
exit /b 1
