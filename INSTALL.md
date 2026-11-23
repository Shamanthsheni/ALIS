# Installing and running ALIS

## Windows (PowerShell)

PowerShell 5.1 does not support `&&`, so run each line separately.

```powershell
cd $HOME\Downloads
Expand-Archive .\ALIS_project_v3.zip -DestinationPath .
cd .\alis_project
.\run.ps1 -Install
```

If PowerShell blocks the script:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Install
```

Or do it by hand:

```powershell
python -m pip install -e ".[dev]"
python -m uvicorn api.main:app --port 8000
```

Then open <http://localhost:8000> and click **Load specimen case**.

## macOS / Linux

```bash
pip install -e ".[dev]"
./run.sh
```

## What works without anything extra

The default install needs no external programs and no large downloads. It
reads born-digital PDFs with `pypdf`, retrieves comparable cases with the
TF-IDF index that ships in `models/`, and derives every argument from the
measured corpus statistics. The specimen case file runs end to end.

## Optional extras

| Extra | Command | What it adds |
|---|---|---|
| `ocr` | `pip install -e ".[ocr]"` | Reads scanned and photographed pages |
| `encoder` | `pip install -e ".[encoder]"` | InLegalBERT retrieval (~2 GB) |
| `train` | `pip install -e ".[train]"` | Rebuilding models and the corpus |

### OCR also needs the Tesseract program

| Platform | Command |
|---|---|
| Windows | `winget install UB-Mannheim.TesseractOCR` |
| macOS | `brew install tesseract` |
| Debian/Ubuntu | `sudo apt install tesseract-ocr` |

Reopen the terminal afterwards so it appears on `PATH`. Without Tesseract,
ALIS still reads born-digital PDFs and reports plainly which pages it could
not read, rather than failing.

### Which retriever, and does it matter

Measured over 120 queries, TF-IDF and InLegalBERT share only **41%** of their
top-40 neighbours, yet reach a base rate within **2.5 points** for half of
queries and within **13.8 points** for nine in ten. For about **one query in
ten they differ by more than 15 points**. The interface states which retriever
produced a result.

TF-IDF is a measured trade-off rather than a fallback of last resort: the two
were compared on the segmentation task and the neural encoder gave no
significant gain (p = 0.54-0.64).

## Rebuilding everything from scratch

```bash
python scripts/train_models.py        # segmenter + recital model
python scripts/build_corpus_index.py  # retrieval indexes from corpus.parquet
python scripts/measure_markers.py     # marker/outcome associations
python scripts/make_specimen_case.py  # demo case file  (needs .[train])
pytest                                # 120 tests
python scripts/evaluate.py            # every reported number
```

Rebuilding the corpus itself from the AWS Open Data bucket additionally needs
the `aws` CLI and `pdftotext`; see `docs/DATASET.md`.

## Troubleshooting

**`&&` errors in PowerShell** — PowerShell 5.1 does not accept it. Run each
command on its own line.

**`python` not found** — install Python 3.10 or later from python.org and tick
"Add Python to PATH".

**Upload returns a 400 or a Form error** — `python-multipart` is missing.
`python -m pip install python-multipart`.

**A scanned PDF yields nothing** — Tesseract is not installed or not on PATH.
The page list will say so.

**Port 8000 already in use** — `python -m uvicorn api.main:app --port 8080`.
