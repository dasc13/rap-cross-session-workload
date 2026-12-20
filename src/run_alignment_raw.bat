@echo off
REM Paper 1, D53 (10 Dec 2026): rerun of the RAW-SIGNAL alignment baselines on COG-BCI VERSION 4.
REM The first run (D51) read version-1 data by mistake (outputs renamed *_INVALID_v1data). The CORAL results are valid
REM and are not rerun. prep_alignment_caches.py now refuses to write unless every block reproduces cogbci_bandpower_v4all.
REM Run from the src folder:   .\run_alignment_raw.bat  [COG-BCI_v4 folder]
setlocal
set PY=C:\condaenvs\eeg\python.exe
set V4=%~1
if "%V4%"=="" set V4=D:\eeg_thesis_data\COG-BCI_v4
if not exist "%V4%" ( echo COG-BCI v4 folder not found: %V4% & exit /b 1 )
set A=--seeds 7 --split_schedule balanced --folds 3 --standardise --cache_tag v4all --no_sequential

%PY% prep_alignment_caches.py --data_dir "%V4%" || goto :err
for %%E in (bandpowerea riemannts riemannrc) do (
  for %%F in (nback matb) do (
    %PY% run_review_arms.py --encoder %%E --family %%F %A% --modes none,session_centre || goto :err
  )
)
%PY% compare_alignment.py || goto :err
echo DONE
goto :eof
:err
echo FAILED -- stopping; send the error above
exit /b 1
