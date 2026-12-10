@echo off
REM v0.10.8 (D41): nested tau by cross-fitting (random halves, both directions) for STEW and COG-BCI,
REM plus fused-posterior correction counts for the STEW self-labelled store. Outputs go to *_xfit folders;
REM the earlier (sorted-halves) results are kept. Run from the src folder.
setlocal
set PY=python
REM ---- STEW (20 random splits, as in the paper)
%PY% run_a1_diagnostics.py analyse --encoder labram --seeds 20 --nested crossfit || goto :err
%PY% run_a1_diagnostics.py analyse --encoder labram --seeds 20 --standardise --nested crossfit || goto :err
%PY% run_a1_diagnostics.py analyse --encoder random --seeds 20 --standardise --nested crossfit || goto :err
%PY% run_a1_diagnostics.py analyse --encoder reve --seeds 20 --standardise --nested crossfit || goto :err
%PY% run_a1_diagnostics.py analyse --encoder bandpower --seeds 20 --nested crossfit || goto :err
%PY% subject_level_stats.py --dirs labram_xfit labram_std_xfit random_std_xfit reve_std_xfit bandpower_xfit || goto :err
REM ---- STEW store-label diagnostics with fused-posterior counts (Table A8)
%PY% stew_store_labels.py --encoder labram || goto :err
%PY% stew_store_labels.py --encoder labram --standardise || goto :err
%PY% stew_store_labels.py --encoder reve --standardise || goto :err
%PY% stew_store_labels.py --encoder bandpower || goto :err
REM ---- COG-BCI (27 recordings, balanced 3 x 7)
for %%E in (labram reve bandpower) do (
  for %%F in (nback matb) do (
    %PY% run_cross_session.py --encoder %%E --family %%F --seeds 7 --split_schedule balanced --folds 3 --standardise --cache_tag v4all --nested crossfit || goto :err
  )
)
%PY% subject_level_stats.py --dirs cogbci_labram_nback_std_bal_xfit_v4all cogbci_labram_matb_std_bal_xfit_v4all cogbci_reve_nback_std_bal_xfit_v4all cogbci_reve_matb_std_bal_xfit_v4all cogbci_bandpower_nback_std_bal_xfit_v4all cogbci_bandpower_matb_std_bal_xfit_v4all || goto :err
echo DONE
goto :eof
:err
echo FAILED -- stopping; send the error above
exit /b 1
