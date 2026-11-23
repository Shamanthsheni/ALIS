from alis import sentences as s

def test_abbreviations_do_not_split():
    out = s.split(
        "The petitioner filed Crl.P. No.371/2020 before this Court. "
        "The learned Magistrate took cognizance of the offence thereafter.")
    assert len(out) == 2
    assert "Crl.P. No.371/2020" in out[0]

def test_fragments_below_the_floor_reattach():
    """Citation debris such as a bare numeral is merged into the previous
    sentence rather than becoming a sentence of its own."""
    out = s.split("The accused received the money. It was allowed.")
    assert len(out) == 1

def test_cause_title_is_stripped():
    text = "IN THE HIGH COURT ... PETITIONER BY ADV ... ORDER The petitioner is the accused."
    assert s.strip_cause_title(text).strip().startswith("The petitioner")

def test_short_fragments_reattach():
    out = s.split("The accused received the money. 4. He did not repay it.")
    assert all(len(x) >= s.MIN_SENTENCE_CHARS for x in out)

def test_max_sentences_respected():
    assert len(s.split(". ".join(f"Sentence number {i} of the order" for i in range(50)), 10)) == 10
