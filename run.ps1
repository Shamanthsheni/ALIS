# ALIS on Windows. Run from the repo root in PowerShell.
#
#     .\run.ps1 -Install     first time, or after pulling changes:
#                            install dependencies, regenerate models/ for this
#                            machine, run the test suite, then serve
#     .\run.ps1              start the server
#
# PowerShell 5.1 has no '&&', so each step is its own statement.
#
# The suite is deliberately NOT on the plain startup path. It takes about a
# minute, and the demo gets started repeatedly; waiting out 120 tests before
# each run is not verification, it is a tax. Correctness at startup is instead
# enforced where it belongs: alis/artifacts.py checks each artefact's
# scikit-learn stamp at load and calls predict_proba once before use, so a
# stale or unusable model stops the server immediately with the command that
# fixes it, rather than surfacing later as a 500 from /api/analyse/text.
param([switch]$Install)

$ErrorActionPreference = "Stop"

# Native executables do not trip $ErrorActionPreference in PowerShell 5.1,
# so exit codes are checked by hand. Without this a failing install or a
# failing test run would scroll past and the server would start anyway.
function Assert-LastExitOk($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "$what failed (exit $LASTEXITCODE). Not starting the server." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host "Python:" -ForegroundColor Cyan
python --version
Assert-LastExitOk "python --version"

if ($Install) {
    Write-Host ""
    Write-Host "Installing ALIS and its dependencies..." -ForegroundColor Cyan
    python -m pip install -e ".[dev]"
    Assert-LastExitOk "pip install"

    # Pickled scikit-learn estimators are not portable across library
    # versions. The shipped models were fitted under a different version,
    # which once produced a 500 from /api/analyse/text while every test
    # still passed. Regenerating makes the artefacts match this machine.
    Write-Host ""
    Write-Host "Regenerating models for this environment..." -ForegroundColor Cyan
    python scripts\train_models.py
    Assert-LastExitOk "train_models.py"
    python scripts\build_corpus_index.py
    Assert-LastExitOk "build_corpus_index.py"

    Write-Host ""
    Write-Host "Verifying (120 tests)..." -ForegroundColor Cyan
    python -m pytest -q
    Assert-LastExitOk "pytest"

    Write-Host ""
    Write-Host "Optional extras:" -ForegroundColor Yellow
    Write-Host '  OCR for scanned pages:  python -m pip install -e ".[ocr]"'
    Write-Host "                          plus: winget install UB-Mannheim.TesseractOCR"
    Write-Host '  Neural retrieval:       python -m pip install -e ".[encoder]"   (~2 GB)'
}
elseif (-not (Test-Path "models\segmenter.joblib")) {
    # A fresh clone has no artefacts. Say so here rather than letting the
    # import fail, because the fix is a flag on this same command.
    Write-Host ""
    Write-Host "models\ is not built yet. Run:  .\run.ps1 -Install" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Starting ALIS at http://localhost:8000" -ForegroundColor Green
python -m uvicorn api.main:app --port 8000
