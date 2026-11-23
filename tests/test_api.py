"""HTTP surface: the decided-order endpoints and the live case file."""
import io
import pathlib

import pytest
from fastapi.testclient import TestClient

from api.main import app

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health_reports_the_indexed_corpus(client):
    d = client.get("/api/health").json()
    assert d["status"] == "ok"
    assert d["cases_indexed"] > 1000


def test_cases_endpoint_paginates(client):
    d = client.get("/api/cases?limit=5").json()
    assert d["total"] > 1000
    assert len(d["cases"]) == 5


def test_unknown_case_is_404(client):
    assert client.get("/api/cases/NOPE").status_code == 404


def test_web_client_and_its_scripts_are_served(client):
    assert client.get("/").status_code == 200
    for asset in ("/static/app.js", "/static/live.js"):
        assert client.get(asset).status_code == 200, asset


# --------------------------------------------------------------- live case

@pytest.mark.skipif(not (FIX / "specimen_fir.pdf").exists(),
                    reason="run scripts/make_specimen_case.py first")
class TestLiveCase:
    def test_specimen_listing(self, client):
        d = client.get("/api/specimen").json()
        assert "specimen_fir.pdf" in d["available"]

    def test_specimen_analysis_is_complete(self, client):
        d = client.post("/api/analyse/specimen?k=40").json()
        assert d["stratum"] in ("merits", "settlement")
        assert d["markers"]
        assert d["defence_arguments"] and d["prosecution_arguments"]
        assert d["base_rate"]["n_retrieved"] > 0

    def test_every_returned_argument_has_a_citation(self, client):
        d = client.post("/api/analyse/specimen?k=40").json()
        for side in ("defence_arguments", "prosecution_arguments"):
            for a in d[side]:
                assert a["citation"], a

    def test_at_most_five_arguments_per_side(self, client):
        d = client.post("/api/analyse/specimen?k=40").json()
        assert len(d["defence_arguments"]) <= 5
        assert len(d["prosecution_arguments"]) <= 5

    def test_upload_round_trip(self, client):
        files = [
            ("files", ("specimen_fir.pdf",
                       (FIX / "specimen_fir.pdf").read_bytes(), "application/pdf")),
            ("files", ("specimen_chargesheet.pdf",
                       (FIX / "specimen_chargesheet.pdf").read_bytes(),
                       "application/pdf")),
        ]
        d = client.post("/api/analyse/casefile?k=40", files=files).json()
        assert len(d["file"]["documents"]) == 2
        assert {x["kind"] for x in d["file"]["documents"]} == {"fir", "chargesheet"}

    def test_scanned_upload_is_flagged_as_ocr(self, client):
        files = [("files", ("scan.pdf",
                            (FIX / "specimen_fir_scanned.pdf").read_bytes(),
                            "application/pdf"))]
        d = client.post("/api/analyse/casefile?k=20", files=files).json()
        assert d["file"]["ocr_used"] is True
        assert any("OCR" in n for n in d["notes"])

    def test_unsupported_file_type_is_rejected(self, client):
        files = [("files", ("payload.exe", b"MZ\x00", "application/octet-stream"))]
        r = client.post("/api/analyse/casefile", files=files)
        assert r.status_code == 400
        assert "unsupported file type" in r.json()["detail"]

    def test_too_many_files_is_rejected(self, client):
        files = [("files", (f"f{i}.txt", b"text of a document " * 20, "text/plain"))
                 for i in range(13)]
        r = client.post("/api/analyse/casefile", files=files)
        assert r.status_code == 400
        assert "at most" in r.json()["detail"]

    def test_unreadable_upload_returns_an_explanation_not_a_crash(self, client):
        files = [("files", ("empty.txt", b"  ", "text/plain"))]
        d = client.post("/api/analyse/casefile", files=files).json()
        assert "error" in d

    def test_uploads_are_not_retained_on_disk(self, client, tmp_path):
        """The temporary directory must be gone once the request ends."""
        import tempfile
        before = set(pathlib.Path(tempfile.gettempdir()).glob("alis_case_*"))
        files = [("files", ("specimen_complaint.txt",
                            (FIX / "specimen_complaint.txt").read_bytes(),
                            "text/plain"))]
        client.post("/api/analyse/casefile?k=5", files=files)
        after = set(pathlib.Path(tempfile.gettempdir()).glob("alis_case_*"))
        assert after <= before, f"upload directory left behind: {after - before}"
