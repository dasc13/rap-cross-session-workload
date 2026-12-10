@echo off
REM Paper 1 correction (D33): rerun every COG-BCI analysis on the 17 unique v1 recordings (IDs 1-16, 18).
REM Run from the src folder. Writes *_dedup result folders; the v0.9 folders are not touched.
setlocal
set PY=python
set S=20
%PY% make_dedup_cache.py || goto :err
for %%E in (labram reve bandpower) do (
  for %%F in (nback matb) do (
    %PY% run_cross_session.py --encoder %%E --family %%F --seeds %S% --standardise --cache_tag dedup || goto :err
    %PY% run_decay.py         --encoder %%E --family %%F --seeds %S% --standardise --cache_tag dedup || goto :err
    %PY% run_review_arms.py   --encoder %%E --family %%F --seeds %S% --standardise --cache_tag dedup || goto :err
  )
)
for %%E in (labram reve bandpower) do (
  %PY% run_cross_session.py --encoder %%E --family nback --seeds %S% --standardise --exclude_interrupted --cache_tag dedup || goto :err
)
%PY% subject_level_stats.py --dirs cogbci_labram_nback_std_dedup cogbci_labram_matb_std_dedup cogbci_reve_nback_std_dedup cogbci_reve_matb_std_dedup cogbci_bandpower_nback_std_dedup cogbci_bandpower_matb_std_dedup cogbci_decay_labram_nback_std_dedup cogbci_decay_labram_matb_std_dedup cogbci_decay_reve_nback_std_dedup cogbci_decay_reve_matb_std_dedup cogbci_decay_bandpower_nback_std_dedup cogbci_decay_bandpower_matb_std_dedup cogbci_labram_nback_std_review_dedup cogbci_labram_matb_std_review_dedup cogbci_reve_nback_std_review_dedup cogbci_reve_matb_std_review_dedup cogbci_bandpower_nback_std_review_dedup cogbci_bandpower_matb_std_review_dedup cogbci_labram_nback_std_xint_dedup cogbci_reve_nback_std_xint_dedup cogbci_bandpower_nback_std_xint_dedup || goto :err
echo DONE
goto :eof
:err
echo FAILED -- stopping; send the error above
exit /b 1
