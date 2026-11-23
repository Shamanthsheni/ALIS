"""Interpretable case markers: surface features of a cheating prosecution.

These are the features a lawyer would actually look for when sizing up a
quashing petition -- is there documentary evidence, is a specific act
attributed to this accused, has the matter been settled, is it really a
contractual dispute. Each one is a regex, deliberately: a lawyer can read
the pattern and judge whether it means what it claims, which is not true of
a learned feature.

Their association with outcome is measured over the corpus by
scripts/measure_markers.py, and the measured numbers live in
data/corpus/marker_stats.json. Nothing here asserts an association; the
statistics do.

``circular`` marks a marker whose correlation with the outcome is partly an
artefact of how judgments are written rather than evidence about the case.
A judgment that quashes proceedings because the parties settled will
naturally recite the settlement, so "settlement" predicts quashing without
telling a lawyer anything they did not already know. Such markers are
measured and reported, but excluded from any score offered as predictive.

``side`` records who the marker helps if it is present: ACCUSED (supports
quashing) or PROSECUTION (supports the case continuing). It is a prior
drawn from doctrine, stated so that the measured direction can contradict
it visibly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Side(str, Enum):
    ACCUSED = "accused"
    PROSECUTION = "prosecution"


#: Words that, appearing just before a marker phrase, reverse its meaning.
#: Indian judgments routinely state the absence of a feature in the same
#: words used to state its presence: "the petitioner has no criminal
#: antecedents" was being counted as antecedents being present, which
#: inverted the measured association (89 of 117 mentions were negated).
NEGATION = re.compile(
    r"\b(?:no|not|never|without|nor|neither|absence\s+of|devoid\s+of|"
    r"nothing\s+to\s+show|fails?\s+to\s+show|does\s+not\s+have|do\s+not\s+have|"
    r"has\s+not|have\s+not|is\s+not|are\s+not|any)\b[^.;:]{0,45}$", re.I)

#: How far back to look for a negation before a marker hit.
NEGATION_WINDOW = 70


@dataclass(frozen=True)
class Marker:
    label: str
    pattern: str
    side: Side
    circular: bool = False
    #: What a lawyer should do about it, shown alongside the measured rate.
    note: str = ""
    #: Skip negation handling where the phrase is already a negative claim
    #: ("no dishonest intention", "no specific role"), since the pattern
    #: itself encodes the absence.
    negative_phrase: bool = False

    def hits(self, text: str) -> list[tuple[int, str]]:
        """Non-negated matches, as (offset, matched text)."""
        out: list[tuple[int, str]] = []
        for m in re.finditer(self.pattern, text, re.I):
            if not self.negative_phrase:
                before = text[max(0, m.start() - NEGATION_WINDOW):m.start()]
                if NEGATION.search(before):
                    continue
            out.append((m.start(), m.group(0)))
        return out

    def present(self, text: str) -> bool:
        return bool(self.hits(text))


MARKERS: dict[str, Marker] = {
    # ---------------------------------------------------- disposal artefacts
    "settlement": Marker(
        "Parties have settled or compromised",
        r"\bsettle|compromis|amicabl|mediat|lok\s*adalat|mutual\w*\s+(?:agree|resolv)",
        Side.ACCUSED, circular=True,
        note="Where the dispute is money and the complainant is willing, a "
             "settlement is the shortest route to quashing."),
    "amount_repaid": Marker(
        "Amount repaid to the complainant",
        r"repaid|paid\s+(?:the\s+)?(?:entire|whole|full)|returned\s+the\s+(?:amount|money)"
        r"|received\s+(?:the\s+)?entire\s+(?:amount|sum)",
        Side.ACCUSED, circular=True,
        note="Repayment removes the complainant's grievance and usually the "
             "prosecution with it."),
    "no_objection": Marker(
        "Complainant has no objection to quashing",
        r"no\s+objection|does\s+not\s+oppose|affidavit\s+(?:of|filed\s+by)\s+"
        r"(?:the\s+)?(?:de\s*facto\s+)?complainant|not\s+press",
        Side.ACCUSED, circular=True),

    # ------------------------------------------------- substance of the case
    "civil_dispute": Marker(
        "Characterised as a civil or contractual dispute",
        r"civil\s+(?:dispute|nature|suit|remed|liabilit)|purely\s+civil"
        r"|breach\s+of\s+contract|contractual\s+(?:dispute|obligation)"
        r"|recovery\s+of\s+(?:money|the\s+amount)",
        Side.ACCUSED,
        note="The central defence argument in commercial cheating cases: a "
             "failure to perform is not deception at inception."),
    "no_inception_intent": Marker(
        "Dishonest intention at inception not made out",
        r"intention\s+at\s+the\s+(?:very\s+)?inception|from\s+the\s+inception"
        r"|at\s+the\s+time\s+of\s+(?:making|entering|the\s+agreement)"
        r"|no\s+dishonest\s+intention|subsequent\s+(?:breach|conduct|failure)",
        Side.ACCUSED,
        negative_phrase=True,
        note="The doctrinal core of s.318: intention must exist when the "
             "transaction began, not merely when it failed."),
    "omnibus_allegation": Marker(
        "Omnibus allegations, no specific role attributed",
        r"omnibus|vague\s+and\s+general|no\s+specific\s+(?:role|allegation|averment)"
        r"|general\s+(?:and\s+)?(?:sweeping|vague)\s+allegation"
        r"|all\s+the\s+accused\s+(?:together|jointly)",
        Side.ACCUSED,
        negative_phrase=True,
        note="Where no act is attributed to this accused personally, the "
             "proceedings against them are vulnerable."),
    "abuse_of_process": Marker(
        "Alleged abuse of the process of court",
        r"abuse\s+of\s+(?:the\s+)?process|mala\s*fide|ulterior\s+motive"
        r"|counter[\s-]?blast|arm[\s-]?twist|pressuri[sz]e",
        Side.ACCUSED),
    "delay": Marker(
        "Unexplained delay in lodging the complaint",
        r"(?:inordinate|unexplained|belated|long)\s+delay|delay\s+in\s+(?:lodging|filing"
        r"|registration|setting)|after\s+a\s+lapse\s+of\s+(?:\w+\s+)?years?",
        Side.ACCUSED),

    # ------------------------------------------------ prosecution's strength
    "documentary_evidence": Marker(
        "Documentary evidence on record",
        r"agreement\s+to\s+sell|sale\s+deed|promissory\s+note|cheque\s+(?:bearing|no)"
        r"|bank\s+statement|receipt\s+(?:dated|issued)|material\s+object|seized"
        r"|memorandum\s+of\s+understanding",
        Side.PROSECUTION,
        note="Documents fix the representation and the payment, which is what "
             "turns an oral grievance into a chargeable allegation."),
    "chargesheet_filed": Marker(
        "Investigation complete, chargesheet filed",
        r"charge[\s-]?sheet|final\s+report|\b173\s*(?:\(2\))?\s*Cr\.?P\.?C|\b193\s*BNSS"
        r"|cognizance\s+(?:has\s+been\s+)?taken",
        Side.PROSECUTION,
        note="Courts are slower to quash once investigation is complete and "
             "cognizance has been taken."),
    "multiple_victims": Marker(
        "Multiple complainants or a pattern of conduct",
        r"(?:several|number\s+of|many|other)\s+(?:persons|purchasers|investors|victims"
        r"|complainants)|similar\s+(?:complaints|cases|FIRs)|modus\s+operandi"
        r"|habitual|repeatedly\s+(?:collected|induced)",
        Side.PROSECUTION,
        note="A pattern across victims undercuts the civil-dispute "
             "characterisation and resists quashing."),
    "antecedents": Marker(
        "Criminal antecedents of the accused",
        r"criminal\s+antecedent|previous\s+(?:conviction|case)s?\s+(?:against|registered)"
        r"|history\s+of\s+(?:similar\s+)?offences|other\s+(?:FIRs?|cases)\s+(?:are\s+)?"
        r"(?:pending|registered)",
        Side.PROSECUTION),
    "forgery_alleged": Marker(
        "Forgery or fabrication alleged alongside cheating",
        r"forger|fabricat|\b467\b|\b468\b|\b471\b|\b336\b|\b338\b|\b340\b"
        r"|false\s+document|forged\s+(?:signature|document)",
        Side.PROSECUTION,
        note="Forgery is harder to recast as a civil dispute than a simple "
             "failure to repay."),
    "public_money": Marker(
        "Public money, large sums, or many investors",
        r"public\s+(?:money|interest|funds)|crores?|chit\s+fund|deposit\w*\s+scheme"
        r"|ponzi|collective\s+investment",
        Side.PROSECUTION,
        note="Courts treat public-money cases as beyond the parties' power to "
             "compromise."),
    "disputed_questions": Marker(
        "Disputed questions of fact requiring trial",
        r"disputed\s+question|question\s+of\s+fact|matter\s+of\s+(?:evidence|trial)"
        r"|to\s+be\s+(?:decided|established)\s+at\s+(?:the\s+)?trial"
        r"|cannot\s+be\s+(?:decided|gone\s+into)\s+(?:in|at)\s+this\s+stage",
        Side.PROSECUTION, circular=True,
        note="A court refusing to quash commonly says the dispute needs "
             "evidence, so this tracks the refusal itself."),
}

ACCUSED_MARKERS = [k for k, m in MARKERS.items() if m.side is Side.ACCUSED]
PROSECUTION_MARKERS = [k for k, m in MARKERS.items() if m.side is Side.PROSECUTION]
NON_CIRCULAR = [k for k, m in MARKERS.items() if not m.circular]

__all__ = ["ACCUSED_MARKERS", "MARKERS", "NON_CIRCULAR", "PROSECUTION_MARKERS",
           "Marker", "Side"]
