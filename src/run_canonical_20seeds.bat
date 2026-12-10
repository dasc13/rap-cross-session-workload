@echo off
REM Canonical 20-seed run of every cache-level analysis (torch head, conda eeg env).
REM Run from the src folder. Nothing here re-embeds; all steps read results\<enc>\embeddings.npz.
REM Expect ~30-60 min total on CPU. Each step overwrites its results folder.
setlocal
set PY=python
set S=20

echo === STEW diagnostics
%PY% run_a1_diagnostics.py analyse --encoder labram    --seeds %S%
%PY% run_a1_diagnostics.py analyse --encoder labram    --seeds %S% --standardise
%PY% run_a1_diagnostics.py analyse --encoder reve      --seeds %S% --standardise
%PY% run_a1_diagnostics.py analyse --encoder random    --seeds %S%
%PY% run_a1_diagnostics.py analyse --encoder random    --seeds %S% --standardise
%PY% run_a1_diagnostics.py analyse --encoder bandpower --seeds %S%
%PY% head_strength.py --encoders labram bandpower random reve --standardise --seeds %S%

echo === COG-BCI cross-session arms
for %%E in (labram reve bandpower) do (
  for %%F in (nback matb) do (
    %PY% run_cross_session.py --encoder %%E --family %%F --seeds %S% --standardise
    %PY% run_decay.py         --encoder %%E --family %%F --seeds %S% --standardise
    %PY% run_review_arms.py   --encoder %%E --family %%F --seeds %S% --standardise
  )
)

echo === Sensitivity: interrupted sessions excluded (N-back, confirmatory arm only)
for %%E in (labram reve bandpower) do (
  %PY% run_cross_session.py --encoder %%E --family nback --seeds %S% --standardise --exclude_interrupted
)

echo === Participant-level statistics for every folder
%PY% subject_level_stats.py

echo DONE
endlocal
