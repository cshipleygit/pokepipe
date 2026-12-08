"""Corner-text parsing: the shapes OCR really returns, and the misreads it must refuse."""

import pytest

from pokepipe.ocr.parse import CardNumber, clean, parse_lines, parse_text


def n(text: str) -> CardNumber:
    return CardNumber.parse(text)


def test_card_numbers_compare_by_value_and_prefix():
    assert n("001") == n("1") == CardNumber("", 1)
    assert n("TG12") == CardNumber("TG", 12) != n("12")
    assert n("sv001") == CardNumber("SV", 1)
    assert str(n("GG01")) == "GG1" and str(n("007")) == "7"
    assert CardNumber.parse("") is None and CardNumber.parse("abc") is None


def test_a_clean_modern_corner():
    r = parse_text("G MEW EN 001/165")
    assert (r.number, r.printed_total) == (n("1"), n("165"))
    assert (r.set_code, r.language, r.regulation) == ("MEW", "EN", "G")


@pytest.mark.parametrize("text, number, total", [
    ("001,/165", "1", "165"),          # rapidocr adds stray punctuation
    ("001 /165", "1", "165"),          # number and total as two boxes
    ("OO1/165", "1", "165"),           # O read for 0
    ("0I2/I65", "12", "165"),          # I read for 1
    ("0S8/165", "58", "165"),          # S read for 5
    ("1B5/165", "185", "165"),         # B read for 8
    ("0Z5/165", "25", "165"),          # Z read for 2
    ("02g/165", "29", "165"),          # g read for 9
    ("001|165", "1", "165"),           # slash read as a bar
    ("001\\165", "1", "165"),          # ... or a backslash
    ("001l165", "1", "165"),           # ... or an l between real digits
    ("001／165", "1", "165"),          # full-width slash
    ("207/165", "207", "165"),         # a secret rare is numbered past the total
    ("4/102", "4", "102"),             # older, unpadded
    ("TG12/TG30", "TG12", "TG30"),     # Trainer Gallery
    ("GG01/GG70", "GG1", "GG70"),      # Galarian Gallery
    ("SV001/SV122", "SV1", "SV122"),   # Shiny Vault
])
def test_number_shapes(text, number, total):
    r = parse_text(text)
    assert (str(r.number), str(r.printed_total)) == (number, total)


@pytest.mark.parametrize("text", [
    "OO/SS",          # no real digit: noise, not a number
    "HP 120",         # other numbers on the card have no slash
    "Illus. Ken Sugimori",
    "",
    "0011165",        # a slash read as 1 is indistinguishable from a digit: refuse
])
def test_refuses_what_is_not_a_collector_number(text):
    assert parse_text(text).number is None


def test_set_code_needs_a_language_beside_it_unless_expected():
    assert parse_text("MEW 001/165").set_code is None
    assert parse_text("MEW 001/165", known_codes=["MEW"]).set_code == "MEW"
    assert parse_text("MEWEN 001/165").set_code == "MEW"  # the space was lost
    assert parse_text("SSP DE 001/191").language == "DE"


def test_codes_take_letters_for_digits_but_not_words():
    assert parse_text("ME8 EN 001/165").set_code == "MEB"  # 8 read for B, mapped back
    assert parse_text("0BF EN 001/197").set_code == "OBF"
    # the illustrator's name sits just above: mixed case is a word, not a code
    assert parse_text("Illus. Green EN").set_code is None
    assert parse_text("Ken 001/165").set_code is None


def test_promos_without_a_printed_total():
    assert parse_text("SWSH123").number == n("SWSH123")
    assert parse_text("SM210").number == n("SM210")
    r = parse_text("SVP EN 045")
    assert (r.set_code, r.number, r.printed_total) == ("SVP", n("45"), None)
    # bare digits with no code are anything (an attack's damage): refuse
    assert parse_text("045").number is None


def test_parse_lines_takes_the_line_with_the_number_and_the_one_with_the_code():
    r = parse_lines(["Illus. Mitsuhiro Arita", "G MEW EN", "025/165"])
    assert (r.set_code, r.number, r.printed_total) == ("MEW", n("25"), n("165"))
    assert "Mitsuhiro" in r.text


def test_parse_lines_joins_a_number_split_across_lines():
    r = parse_lines(["025/", "165"])
    assert (r.number, r.printed_total) == (n("25"), n("165"))


def test_empty_reads():
    assert parse_lines([]).empty and parse_text("Weakness x2").empty


def test_clean_keeps_only_what_matters():
    assert clean("  G  MEW·EN  001 , / 165 ") == "G MEW EN 001/165"


@pytest.mark.parametrize("text, code, regulation, number", [
    ("GMEWEN025/165", "MEW", "G", "25"),  # what RapidOCR returned for a rendered corner
    ("MEWEN 025/165", "MEW", None, "25"),
    ("H DRIEN112/182", "DRI", "H", "112"),
    ("PAFEN", "PAF", None, None),
])
def test_runs_with_the_spaces_lost(text, code, regulation, number):
    r = parse_text(text)
    assert (r.set_code, r.regulation) == (code, regulation)
    assert (str(r.number) if r.number else None) == number


def test_a_four_letter_expected_code_is_not_split():
    assert parse_text("SWSHEN 001/202", known_codes=["SWSH"]).set_code == "SWSH"
    assert parse_text("GSVPEN 001").set_code == "SVP"


def test_a_stray_letter_snaps_to_an_expected_code():
    # RapidOCR read a rendered "G MEW EN 025/165" as "MEWE EN025/165"
    assert parse_text("MEWE EN025/165", known_codes=["MEW"]).set_code == "MEW"
    assert parse_text("MEWE EN025/165").set_code == "MEWE"  # nothing expected: as read
    # two expected codes that both fit: keep the read rather than pick one
    assert parse_text("MEWE EN", known_codes=["MEW", "EWE"]).set_code == "MEWE"
