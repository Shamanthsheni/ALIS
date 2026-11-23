"""Generate specimen case-file documents for tests and demonstration.

These are FICTIONAL. Every name, number, date and address is invented, and
each page is stamped SPECIMEN. They exist so that ingestion, anchoring and
OCR can be tested, and so a demonstration has something to load without
using a real person's record.

Produces, in tests/fixtures/:
  specimen_fir.pdf           born-digital, 2 pages  -> text path
  specimen_chargesheet.pdf   born-digital, 3 pages  -> text path
  specimen_fir_scanned.pdf   image-only, 2 pages    -> OCR path
  specimen_complaint.txt     plain text
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"

FIR = [
    ("FIRST INFORMATION REPORT", "h"),
    ("(Under Section 173 of the Bharatiya Nagarik Suraksha Sanhita, 2023)", "i"),
    ("Police Station: Vidyanagar  |  District: North Bengaluru  |  "
     "FIR No. 0417/2024  |  Date: 11.04.2024", "i"),
    ("Sections: 318(4) and 316(2) of the Bharatiya Nyaya Sanhita, 2023", "i"),
    ("1. Name of the informant: Smt. Lalitha Raghavan, aged 54 years, residing at "
     "No. 42, Second Cross, Vidyanagar, Bengaluru 560099.", "p"),
    ("2. The informant states that in or about the month of June 2023 she was "
     "introduced to the accused, Sri Mahesh Kumar Iyer, through a common "
     "acquaintance at a function held in Bengaluru.", "p"),
    ("3. The accused represented to the informant that he was the authorised "
     "developer of a residential project known as Brindavan Residency situated at "
     "Survey No. 118/2, Vidyanagar village, and that he held a valid development "
     "agreement from the landowners in respect of the said land.", "p"),
    ("4. On the basis of the said representation the informant agreed to purchase "
     "Flat No. B-304 in the said project for a total consideration of "
     "Rs. 62,00,000 (Rupees Sixty Two Lakhs only).", "p"),
    ("5. The informant states that she paid a sum of Rs. 18,50,000 to the accused "
     "by cheque bearing No. 884712 drawn on the Vidyanagar branch of a nationalised "
     "bank on 14.07.2023, and a further sum of Rs. 9,00,000 in cash on 02.09.2023, "
     "for which the accused issued a handwritten receipt.", "p"),
    ("6. The accused executed an agreement to sell dated 14.07.2023 in favour of the "
     "informant and assured her that the sale deed would be registered within eight "
     "months and that possession would be delivered by March 2024.", "p"),
    ("7. The informant further states that on making enquiries in the office of the "
     "Sub-Registrar in February 2024 she learnt that no development agreement had at "
     "any time been executed in favour of the accused in respect of the said land, "
     "and that the land in question stands in the name of third parties who have no "
     "dealings with the accused.", "p"),
    ("8. The informant states that she has since learnt that the accused had, prior "
     "to approaching her, collected similar amounts from four other persons in "
     "respect of flats in the same non-existent project.", "p"),
    ("9. When the informant demanded the return of her money the accused avoided "
     "her, and on 28.03.2024 informed her on the telephone that the money had been "
     "utilised and that she should wait indefinitely.", "p"),
    ("10. The informant states that the accused never had any intention of "
     "delivering the said flat, that the representation as to his authority was "
     "false to his knowledge when it was made, and that she was induced to part with "
     "a total sum of Rs. 27,50,000 by reason of the said false representation.", "p"),
    ("11. The informant therefore prays that action be taken against the accused "
     "according to law.", "p"),
    ("Recorded by: Sri B. Nagaraj, Police Sub-Inspector, Vidyanagar Police Station. "
     "The contents have been read over to the informant in Kannada and admitted by "
     "her to be correct.", "p"),
]

CHARGESHEET = [
    ("FINAL REPORT UNDER SECTION 193 OF THE BHARATIYA NAGARIK SURAKSHA SANHITA, 2023", "h"),
    ("In the Court of the Learned XIV Additional Chief Metropolitan Magistrate, "
     "Bengaluru  |  C.C. No. 2211/2024", "i"),
    ("Arising out of Crime No. 0417/2024 of Vidyanagar Police Station", "i"),
    ("1. Accused: Sri Mahesh Kumar Iyer, aged 41 years, residing at No. 7, "
     "Lakeview Layout, Bengaluru 560076. Released on bail.", "p"),
    ("2. Offences: Sections 318(4) and 316(2) of the Bharatiya Nyaya Sanhita, 2023.", "p"),
    ("3. On receipt of the complaint of Smt. Lalitha Raghavan a case was registered "
     "and taken up for investigation.", "p"),
    ("4. During investigation the Investigating Officer seized the agreement to sell "
     "dated 14.07.2023 bearing the signature of the accused, marked as material "
     "object MO-1, and the handwritten receipt dated 02.09.2023, marked MO-2.", "p"),
    ("5. The bank statement of the informant for the period July 2023 to October 2023 "
     "was obtained and establishes the debit of Rs. 18,50,000 on 16.07.2023 in favour "
     "of an account held by the accused.", "p"),
    ("6. A certificate was obtained from the Office of the Sub-Registrar, Vidyanagar, "
     "to the effect that no development agreement in respect of Survey No. 118/2 has "
     "been registered in favour of the accused at any time.", "p"),
    ("7. The statements of the landowners, recorded under Section 180 of the "
     "Bharatiya Nagarik Suraksha Sanhita, establish that they have never entered into "
     "any agreement with the accused and have never authorised him to deal with the "
     "said land.", "p"),
    ("8. The statements of four further purchasers were recorded. Each of them "
     "deposes to having paid advance amounts to the accused in respect of flats in "
     "the said project between August 2022 and January 2024.", "p"),
    ("9. The call detail records of the accused for the period March 2024 were "
     "obtained and corroborate the telephonic conversation of 28.03.2024 referred to "
     "by the informant.", "p"),
    ("10. The accused in his statement denied the allegations and contended that the "
     "transaction was a civil dispute arising out of a failed business venture, and "
     "that the delay in the project was on account of the refusal of the landowners "
     "to honour an oral understanding.", "p"),
    ("11. The investigation discloses that the accused represented himself as the "
     "authorised developer when he held no such authority, that the said "
     "representation was false to his knowledge at the time it was made, and that the "
     "informant parted with Rs. 27,50,000 in consequence of it.", "p"),
    ("12. The material collected during investigation is sufficient to proceed "
     "against the accused. The accused is therefore charge-sheeted for the offences "
     "noted above and the Honourable Court is prayed to take cognizance.", "p"),
    ("List of witnesses: CW-1 Smt. Lalitha Raghavan (informant); CW-2 to CW-5 "
     "purchasers; CW-6 and CW-7 landowners; CW-8 Sub-Registrar; CW-9 bank officer; "
     "CW-10 Investigating Officer.", "p"),
    ("List of documents: agreement to sell dated 14.07.2023; receipt dated "
     "02.09.2023; bank statement; certificate of the Sub-Registrar; call detail "
     "records.", "p"),
]

COMPLAINT = """PRIVATE COMPLAINT UNDER SECTION 223 OF THE BHARATIYA NAGARIK SURAKSHA SANHITA, 2023

SPECIMEN DOCUMENT - FICTIONAL. Not a record of any real person or proceeding.

In the Court of the Learned XIV Additional Chief Metropolitan Magistrate, Bengaluru

Smt. Lalitha Raghavan, aged 54 years, residing at No. 42, Second Cross,
Vidyanagar, Bengaluru 560099                                      ... Complainant

Versus

Sri Mahesh Kumar Iyer, aged 41 years, residing at No. 7, Lakeview Layout,
Bengaluru 560076                                                     ... Accused

1. The complainant is a retired school teacher residing at the address shown
above. The accused is the person who represented himself to be the developer of
the project described below.

2. In June 2023 the accused represented to the complainant that he was the
authorised developer of a residential project known as Brindavan Residency and
that he was competent to sell flats in the said project.

3. Induced by the said representation the complainant paid Rs. 18,50,000 by
cheque on 14.07.2023 and Rs. 9,00,000 in cash on 02.09.2023, aggregating
Rs. 27,50,000.

4. The complainant has since ascertained from the Office of the Sub-Registrar
that the accused held no development agreement in respect of the said land at
any time, and that the representation made to her was false.

5. The complainant submits that the accused had no intention of performing the
agreement at the time it was entered into, and that the amounts were obtained
from her by deception.

6. The complainant therefore prays that the accused be summoned and tried
according to law.

Bengaluru
Dated: 06.05.2024                                       Complainant
"""


def build(blocks: list[tuple[str, str]], path: pathlib.Path,
          page_breaks_after: set[int]) -> None:
    ss = getSampleStyleSheet()
    styles = {
        "h": ParagraphStyle("h", parent=ss["Title"], fontSize=13, leading=16),
        "i": ParagraphStyle("i", parent=ss["Normal"], fontSize=9, leading=12,
                            textColor="#333333"),
        "p": ParagraphStyle("p", parent=ss["Normal"], fontSize=10.5, leading=15,
                            spaceAfter=7),
    }
    stamp = ParagraphStyle("s", parent=ss["Normal"], fontSize=7.5,
                           textColor="#888888")
    flow = [Paragraph("SPECIMEN - FICTIONAL DOCUMENT - NOT A REAL RECORD", stamp),
            Spacer(1, 5 * mm)]
    for i, (txt, kind) in enumerate(blocks):
        flow.append(Paragraph(txt, styles[kind]))
        if i in page_breaks_after:
            flow.append(PageBreak())
            flow.append(Paragraph("SPECIMEN - FICTIONAL DOCUMENT", stamp))
            flow.append(Spacer(1, 4 * mm))
    SimpleDocTemplate(str(path), pagesize=A4,
                      topMargin=18 * mm, bottomMargin=18 * mm,
                      leftMargin=20 * mm, rightMargin=20 * mm).build(flow)


def scan(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Rasterise to an image-only PDF, so only OCR can read it."""
    with tempfile.TemporaryDirectory() as td:
        stem = pathlib.Path(td) / "pg"
        subprocess.run(["pdftoppm", "-r", "200", "-gray", "-png",
                        str(src), str(stem)], check=True, capture_output=True)
        imgs = sorted(pathlib.Path(td).glob("pg*.png"))
        from PIL import Image
        first, *rest = [Image.open(p).convert("L") for p in imgs]
        first.save(dst, save_all=True, append_images=rest)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # break mid-list so a sentence straddles the page boundary
    build(FIR, OUT / "specimen_fir.pdf", page_breaks_after={7})
    build(CHARGESHEET, OUT / "specimen_chargesheet.pdf", page_breaks_after={6, 12})
    (OUT / "specimen_complaint.txt").write_text(COMPLAINT, encoding="utf-8")
    scan(OUT / "specimen_fir.pdf", OUT / "specimen_fir_scanned.pdf")
    for p in sorted(OUT.glob("specimen_*")):
        print(f"  {p.name:32s} {p.stat().st_size/1024:7.1f} KB")


if __name__ == "__main__":
    sys.exit(main())
