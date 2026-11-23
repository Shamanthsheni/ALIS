"""Statutory-ingredient extraction.

The five ingredients follow the structure of BNS 318 / IPC 420 as applied
in quashing jurisprudence: cheating requires deception, dishonest intention
*at the inception* of the transaction, and either delivery of property or
valuable security (first limb) or an induced act or omission causing harm
(second limb). A later breach of contract, without intention at inception,
is a civil matter.

The schema was drafted from the doctrine and revised on review: the
civil/criminal characterisation was removed from the ingredient list
because it states the conclusion a court reaches rather than an element;
delivery was split into its two statutory limbs; and dishonest intention
carries a four-way scale rather than present/absent, because the threshold
between a bare assertion and pleaded facts is where annotators diverge.

The language model is one component behind a narrow interface. Its output
is never used directly: every finding passes through grounding
verification before it reaches a caller.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol
import json, os, re

from .grounding import GroundingVerifier, GroundingCheck, Verdict


INGREDIENTS: dict[str, dict] = {
    "deception": {
        "label": "Deception or misrepresentation alleged",
        "question": "Is a false representation of fact attributed to the accused?",
        "values": ["present", "absent", "unclear"],
    },
    "intent": {
        "label": "Dishonest intention at inception",
        "question": ("Is dishonest intention AT THE INCEPTION alleged, and with what support? "
                     "'bare' = only the word cheated/dishonest with no facts; "
                     "'supported' = facts pleaded from which the inference is open; "
                     "'against' = facts pleaded that point away from it."),
        "values": ["bare", "supported", "against", "absent", "unclear"],
    },
    "limb1": {
        "label": "First limb — delivery of property or valuable security",
        "question": ("Did the complainant part with property, or make, alter or destroy "
                     "a valuable security?"),
        "values": ["present", "absent", "unclear"],
    },
    "limb2": {
        "label": "Second limb — induced act or omission causing harm",
        "question": ("Was the complainant induced to do or omit something causing harm, "
                     "WITHOUT any delivery of property?"),
        "values": ["present", "absent", "unclear"],
    },
    "role": {
        "label": "Specific role of the accused alleged",
        "question": ("Is a specific act attributed to this accused, as opposed to "
                     "omnibus allegations against all accused together?"),
        "values": ["present", "absent", "unclear"],
    },
}

POSITIVE_VALUES = frozenset({"present", "supported"})


@dataclass
class Finding:
    key: str
    label: str
    value: str
    rationale: str
    grounding: GroundingCheck
    @property
    def is_positive(self) -> bool:
        return self.value in POSITIVE_VALUES
    @property
    def is_usable(self) -> bool:
        """A positive finding counts only if its citation verified."""
        return not self.is_positive or self.grounding.verdict is Verdict.VERIFIED


class LanguageModel(Protocol):
    def complete(self, prompt: str) -> str: ...


class IngredientExtractor:
    def __init__(self, model: LanguageModel, verifier: GroundingVerifier | None = None):
        self.model = model
        self.verifier = verifier or GroundingVerifier()

    def build_prompt(self, facts: list[str]) -> str:
        numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(facts))
        items = "\n".join(
            f'{n}. {k} — {v["question"]} One of: {", ".join(v["values"])}.'
            for n, (k, v) in enumerate(INGREDIENTS.items(), 1))
        schema = ",".join(
            f'"{k}":{{"value":"","sentence":0,"quote":"","why":""}}' for k in INGREDIENTS)
        return f"""Analyse the ALLEGATIONS recited in an Indian High Court quashing petition concerning cheating (BNS 318 / IPC 420).

These are the numbered sentences of the FACTS section only. The court's reasoning has been removed. Judge solely from these sentences.

{numbered}

For each ingredient:

{items}

MANDATORY: for every ingredient give "sentence" = the index of the one sentence supporting your answer, and "quote" = that sentence's wording. If no sentence supports it, set value to "unclear", sentence to null and quote to "". Never cite a sentence that does not say what you claim; a citation that fails verification is discarded and reported as unsupported.

Return ONLY JSON:
{{{schema}}}

"why" is at most 12 words."""

    @staticmethod
    def _parse(raw: str) -> dict:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise ValueError("model returned no JSON object")
        return json.loads(m.group(0))

    def extract(self, facts: list[str]) -> list[Finding]:
        data = self._parse(self.model.complete(self.build_prompt(facts)))
        findings: list[Finding] = []
        for key, spec in INGREDIENTS.items():
            item = data.get(key) or {}
            value = str(item.get("value", "unclear")).strip().lower()
            if value not in spec["values"]:
                value = "unclear"
            idx = item.get("sentence")
            idx = idx if isinstance(idx, int) else None
            check = self.verifier.check(facts, idx, item.get("quote"))
            # an unverifiable positive is demoted, not displayed as found
            if value in POSITIVE_VALUES and check.verdict is not Verdict.VERIFIED:
                value = "unclear"
            findings.append(Finding(key, spec["label"], value,
                                    str(item.get("why", ""))[:120], check))
        return findings
