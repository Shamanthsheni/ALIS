"""HTTP interface to the ALIS pipeline.

    uvicorn api.main:app --reload

The web client in web/ is served from the same origin, so the whole system
runs from one process with no external services.
"""
from __future__ import annotations
import pathlib
import shutil
import tempfile
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from alis import Pipeline
from alis.ingest import ingest_case_file
from alis.livecase import LiveCaseAnalyser

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = FastAPI(title="ALIS", version="2.0.0",
              description="Element-level analysis of cheating allegations, "
                          "for decided orders and for a live case file")
pipeline = Pipeline(models_dir=ROOT / "models", corpus_path=ROOT / "data/corpus/cases.json")

#: Guard rails for uploads: a case file is documents, not a data dump.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_FILES = 12
ALLOWED_SUFFIXES = {".pdf", ".txt", ".text", ".md",
                    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


class TextRequest(BaseModel):
    text: str = Field(..., min_length=50, description="Raw order text")
    extract: bool = True
    retrieve: bool = True
    k: int = Field(5, ge=1, le=20)


@app.get("/api/health")
def health():
    return {"status": "ok", "cases_indexed": len(pipeline.index),
            "backend": type(pipeline.extractor.model).__name__,
            "retrieval": "inlegalbert" if pipeline.embedder is not None
                         else ("tfidf" if pipeline.index.has_tfidf else "none")}


@app.get("/api/cases")
def cases(q: str | None = None, limit: int = 200):
    out = [{"id": c["id"], "title": c["title"], "court": c["court"],
            "disposal": c["disposal"], "recital": c["recital"],
            "sentences": len(c["sents"]), "boundary": c["cut"]}
           for c in pipeline.index.cases]
    if q:
        ql = q.lower()
        out = [c for c in out if ql in c["title"].lower() or ql in c["court"].lower()]
    return {"total": len(out), "cases": out[:limit]}


@app.get("/api/cases/{case_id}")
def case_detail(case_id: str):
    try:
        c = pipeline.index.get(case_id)
    except KeyError:
        raise HTTPException(404, f"unknown case {case_id}")
    return c | {"neighbours": [n.__dict__ for n in pipeline.index.similar_to_case(case_id)]}


@app.post("/api/analyse/case/{case_id}")
def analyse_case(case_id: str, extract: bool = True, k: int = 5):
    try:
        return pipeline.analyse_case(case_id, extract=extract, k=k).to_dict()
    except KeyError:
        raise HTTPException(404, f"unknown case {case_id}")


@app.post("/api/analyse/text")
def analyse_text(req: TextRequest):
    return pipeline.analyse_text(req.text, extract=req.extract,
                                 retrieve=req.retrieve, k=req.k).to_dict()


#: Built lazily: loading the encoder costs seconds, and the decided-order
#: endpoints do not need it.
_live: LiveCaseAnalyser | None = None


def live_analyser() -> LiveCaseAnalyser:
    global _live
    if _live is None:
        # TF-IDF index is the torch-free retrieval path; attaching it is
        # cheap and it is only used when no neural encoder is present.
        pipeline.index.attach_tfidf(ROOT / "models" / "tfidf_retrieval.joblib")
        _live = LiveCaseAnalyser(pipeline.index, embedder=pipeline.embedder)
    return _live


@app.post("/api/analyse/casefile")
async def analyse_casefile(files: list[UploadFile] = File(...), k: int = 40):
    """Ingest a lawyer's own documents and analyse the live case.

    Uploads are written to a temporary directory and deleted when the
    request ends; nothing a lawyer sends is retained on disk.
    """
    if not files:
        raise HTTPException(400, "no files were uploaded")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(400, f"at most {MAX_UPLOAD_FILES} files per case file")

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="alis_case_"))
    try:
        paths: list[pathlib.Path] = []
        total = 0
        for f in files:
            name = pathlib.Path(f.filename or "upload").name
            suffix = pathlib.Path(name).suffix.lower()
            if suffix not in ALLOWED_SUFFIXES:
                raise HTTPException(
                    400, f"unsupported file type '{suffix}'. Accepted: "
                         + ", ".join(sorted(ALLOWED_SUFFIXES)))
            dest = tmp / name
            with dest.open("wb") as out:
                while chunk := await f.read(1 << 20):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            413, f"case file exceeds "
                                 f"{MAX_UPLOAD_BYTES // (1024*1024)} MB")
                    out.write(chunk)
            paths.append(dest)

        case = ingest_case_file(paths)
        if not case.sentences:
            return {"error": "No readable text could be extracted from these "
                             "files.", "file": case.to_dict(),
                    "notes": case.warnings()}
        model = pipeline.extractor.model
        # EchoBackend abstains by design; treat it as no model so the
        # deterministic, corpus-derived path is used and declared.
        if type(model).__name__ == "EchoBackend":
            model = None
        return live_analyser().analyse(case, k=k, model=model).to_dict()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/api/specimen")
def specimen():
    """The specimen case file shipped for demonstration, if it was built."""
    fix = ROOT / "tests" / "fixtures"
    names = ["specimen_fir.pdf", "specimen_chargesheet.pdf",
             "specimen_complaint.txt", "specimen_fir_scanned.pdf"]
    return {"available": [n for n in names if (fix / n).exists()],
            "note": "Fictional documents, for demonstration only."}


@app.post("/api/analyse/specimen")
def analyse_specimen(k: int = 40, scanned: bool = False):
    """Analyse the shipped specimen case file -- the offline demo path."""
    fix = ROOT / "tests" / "fixtures"
    first = "specimen_fir_scanned.pdf" if scanned else "specimen_fir.pdf"
    paths = [fix / first, fix / "specimen_chargesheet.pdf"]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise HTTPException(
            404, f"specimen not built ({', '.join(missing)}); run "
                 f"scripts/make_specimen_case.py")
    case = ingest_case_file(paths)
    model = pipeline.extractor.model
    if type(model).__name__ == "EchoBackend":
        model = None
    return live_analyser().analyse(case, k=k, model=model).to_dict()


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
