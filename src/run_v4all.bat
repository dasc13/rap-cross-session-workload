@echo off
REM Paper 1 full-sample analyses (plan v1.4 s5): 27 unique COG-BCI v4 recordings (IDs 1-26, 29),
REM balanced schedule = 3 folds (9/9/9) x 7 repeats (permutation seeds 0-6) = 21 splits. Run after C1b (D37).
REM Run from the src folder. Usage: run_v4all.bat <COG-BCI_v4 folder>\notebook.mat
setlocal
set PY=python
set NB=%~1
if "%NB%"=="" set NB=<COG-BCI_v4 folder>\notebook.mat
if not exist "%NB%" ( echo notebook.mat not found: %NB% & exit /b 1 )
set A=--seeds 7 --split_schedule balanced --folds 3 --standardise --cache_tag v4all
%PY% make_v4all_cache.py || goto :err
for %%E in (labram reve bandpower) do (
  for %%F in (nback matb) do (
    %PY% run_cross_session.py --encoder %%E --family %%F %A% || goto :err
    %PY% run_decay.py         --encoder %%E --family %%F %A% || goto :err
    %PY% run_review_arms.py   --encoder %%E --family %%F %A% || goto :err
  )
)
%PY% f1_stats.py --notebook "%NB%" || goto :err
%PY% subject_level_stats.py --dirs cogbci_labram_nback_std_bal_v4all cogbci_labram_matb_std_bal_v4all cogbci_reve_nback_std_bal_v4all cogbci_reve_matb_std_bal_v4all cogbci_bandpower_nback_std_bal_v4all cogbci_bandpower_matb_std_bal_v4all cogbci_decay_labram_nback_std_bal_v4all cogbci_decay_labram_matb_std_bal_v4all cogbci_decay_reve_nback_std_bal_v4all cogbci_decay_reve_matb_std_bal_v4all cogbci_decay_bandpower_nback_std_bal_v4all cogbci_decay_bandpower_matb_std_bal_v4all cogbci_labram_nback_std_review_bal_v4all cogbci_labram_matb_std_review_bal_v4all cogbci_reve_nback_std_review_bal_v4all cogbci_reve_matb_std_review_bal_v4all cogbci_bandpower_nback_std_review_bal_v4all cogbci_bandpower_matb_std_review_bal_v4all || goto :err
echo DONE
goto :eof
:err
echo FAILED -- stopping; send the error above
exit /b 1
