"""Turn OCR text from a card's bottom-left corner into structured fields.

A modern card prints, left to right: a regulation mark (one letter in a box), the set
code and language (`MEW EN`), and the collector number over the set's printed total
(`001/165`), then a rarity symbol. Special subsets carry a prefix on both
(`TG12/TG30`, `GG01/GG70`, `SV001/SV122`); promos print a number with no total
(`SWSH123`, or a code + three digits).

OCR of 20-pixel text is noisy, so the parser is deliberately forgiving about *shape*
(letters read as digits inside a number: O→0, I→1, S→5; digits read as letters inside
a set code: 0→O, 1→I; a slash read as `|`, `\\`, `l` or `I`; tokens run together
as `MEWEN`) and strict about *content* (a number needs at least one real digit, a
code needs a language beside it unless the caller says which codes to expect).
A wrong field is worse than a missing one: votes over several frames fill gaps,
but a confident misread can't be outvoted.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

# Languages printed beside the set code on international (non-Asian) prints.
LANGUAGES = frozenset({"EN", "FR", "DE", "IT", "ES", "PT"})
# Collector-number prefixes used by special subsets and promos (pokemontcg.io keeps the
# prefix in `Card.number`: "TG12", "GG01", "SV001", "SWSH001").
PREFIXES = ("SWSH", "TG", "GG", "SV", "RC", "SM", "XY", "BW")
# Promo prefixes distinctive enough to trust without a set code beside them.
PROMO_PREFIXES = ("SWSH", "SM", "XY", "BW")

# Characters OCR confuses with digits (inside a number) and with letters (inside a code).
_DIGITISH = "0-9OoQDIliSsBZzgq"
_TO_DIGIT = str.maketrans("OoQDIliSsBZzgq", "00001115588229")
_TO_LETTER = str.maketrans("0158264", "OISBZGA")

_P = "|".join(PREFIXES)
_NUMBER = re.compile(
    rf"(?P<pfx>{_P})?(?P<num>[{_DIGITISH}]{{1,3}})/(?P<tpfx>{_P})?(?P<tot>[{_DIGITISH}]{{2,3}})"
    r"(?![0-9])"
)
# A slash misread as l or I, only between two runs of real digits ("001l165").
_NUMBER_LOOSE = re.compile(r"(?<![0-9])(?P<num>[0-9]{3})[lI](?P<tot>[0-9]{2,3})(?![0-9])")
_PROMO = re.compile(rf"(?<![A-Za-z0-9])(?P<pfx>{'|'.join(PROMO_PREFIXES)})(?P<num>[0-9]{{2,3}})"
                    r"(?![0-9/])")
_CODE = re.compile(r"[A-Z]{2,4}")


@dataclass(frozen=True, order=True)
class CardNumber:
    """A collector number or printed total, compared by value: "001", "1" and "01" are
    the same card; "TG12" is not "12"."""

    prefix: str
    value: int

    def __str__(self) -> str:
        return f"{self.prefix}{self.value}"

    @classmethod
    def parse(cls, text: str) -> CardNumber | None:
        """From a `Card.number` ("1", "TG12", "SV001") or a stored vote value."""
        m = re.match(r"([A-Za-z]*)(\d+)", text.strip())
        if m is None:
            return None
        return cls(m.group(1).upper(), int(m.group(2)))


@dataclass(frozen=True)
class CornerRead:
    """What one frame's corner text says. Any field may be missing."""

    number: CardNumber | None = None
    printed_total: CardNumber | None = None
    set_code: str | None = None
    language: str | None = None
    regulation: str | None = None
    text: str = ""

    @property
    def empty(self) -> bool:
        return self.number is None and self.set_code is None


def clean(text: str) -> str:
    """Normalise OCR output: fold full-width characters, make every slash look-alike a
    `/`, drop punctuation (OCR adds stray commas and dots) and close up the slash."""
    s = unicodedata.normalize("NFKC", text)
    s = re.sub(r"[|\\⁄∕]", "/", s)
    s = re.sub(r"[^A-Za-z0-9/ ]", " ", s)
    s = re.sub(r"\s*/\s*", "/", s)
    return re.sub(r"\s+", " ", s).strip()


def _digits(raw: str) -> int | None:
    """A run of digit look-alikes as a number, if it holds at least one real digit."""
    if not any(c.isdigit() for c in raw):
        return None
    converted = raw.translate(_TO_DIGIT)
    return int(converted) if converted.isdigit() else None


def _number(s: str) -> tuple[CardNumber, CardNumber] | None:
    for m in _NUMBER.finditer(s):
        num, tot = _digits(m.group("num")), _digits(m.group("tot"))
        if num and tot:
            return (CardNumber(m.group("pfx") or "", num),
                    CardNumber(m.group("tpfx") or "", tot))
    m = _NUMBER_LOOSE.search(s)
    if m and int(m.group("num")):
        return CardNumber("", int(m.group("num"))), CardNumber("", int(m.group("tot")))
    return None


def _as_code(token: str) -> str | None:
    """A set code, if `token` can be one. Codes are printed in capitals, so a token with
    lower-case letters is a word (the illustrator's name sits just above)."""
    if token != token.upper():
        return None
    code = token.translate(_TO_LETTER)
    return code if _CODE.fullmatch(code) else None


# Regulation marks printed on cards so far (Sword & Shield's D onward).
_REGULATION = "DEFGHIJK"
_LANG_ALT = "|".join(sorted(LANGUAGES))
# Capitals run into a language and then digits or the end: "GMEWEN025/165", "MEWEN".
_JOINED = re.compile(rf"(?<![A-Za-z0-9])(?P<run>[A-Z0-9]{{2,5}}?)(?P<lang>{_LANG_ALT})"
                     rf"(?=[{_DIGITISH}/ ]|$)")
_LANG_DIGITS = re.compile(rf"(?<![A-Za-z0-9])({_LANG_ALT})(?=[0-9])")


def _split_joined(s: str, known: frozenset[str]) -> str:
    """Put back the spaces OCR drops between regulation mark, code, language and number
    ("GMEWEN025/165" → "G MEW EN 025/165", "MEW EN025/165" → "MEW EN 025/165").

    Four capitals before the language are read as a regulation mark + a three-letter
    code (most modern codes have three letters) unless the four-letter run is itself an
    expected code."""

    def split(m: re.Match) -> str:
        run, lang = m.group("run"), m.group("lang")
        if (len(run) >= 4 and run not in known and run[0] in _REGULATION) or len(run) == 5:
            run = f"{run[0]} {run[1:]}"
        return f"{run} {lang} "

    s = _JOINED.sub(split, s)
    s = _LANG_DIGITS.sub(r"\1 ", s)  # "EN025/165": the language glued to the number
    return re.sub(r"\s+", " ", s).strip()


def _snap(code: str, known: frozenset[str]) -> str:
    """An expected code inside a read with one stray letter ("MEWE", "GMEW" → "MEW")."""
    if code in known:
        return code
    near = [k for k in known if len(code) - len(k) == 1 and k in code]
    return near[0] if len(near) == 1 else code


def _code(tokens: list[str], known: frozenset[str]) -> tuple[str, str | None, int, int] | None:
    """(set code, language, index of the code's token, index of the token after it)."""
    for i, tok in enumerate(tokens):
        if tok in LANGUAGES and i > 0 and (code := _as_code(tokens[i - 1])):
            return _snap(code, known), tok, i - 1, i + 1
    for i, tok in enumerate(tokens):
        if known and (code := _as_code(tok)) in known:
            return code, None, i, i + 1
    return None


def parse_text(text: str, known_codes: Iterable[str] = ()) -> CornerRead:
    """Parse one line (or a whole crop's text). `known_codes`: set codes worth
    accepting even without a language beside them (the codes of the candidate sets)."""
    known = frozenset(c.upper() for c in known_codes)
    s = _split_joined(clean(text), known)
    tokens = s.split(" ") if s else []
    number = _number(s)
    found = _code(tokens, known)
    code, language, at, after = found if found else (None, None, 0, 0)
    # The regulation mark is the lone capital letter just before the code.
    regulation = tokens[at - 1] if found and at > 0 and re.fullmatch(r"[A-Z]",
                                                                      tokens[at - 1]) else None

    total = None
    if number:
        number, total = number
    elif (m := _PROMO.search(s)) is not None:
        number = CardNumber(m.group("pfx"), int(m.group("num")))
    elif code and after < len(tokens):
        # A promo printed as code + language + digits, no total ("SVP EN 001").
        nxt = tokens[after]
        value = _digits(nxt) if re.fullmatch(rf"[{_DIGITISH}]{{1,3}}", nxt) else None
        if value:
            number = CardNumber("", value)
    return CornerRead(number=number, printed_total=total, set_code=code, language=language,
                      regulation=regulation, text=s)


def parse_lines(lines: Iterable[str], known_codes: Iterable[str] = ()) -> CornerRead:
    """Parse a crop's text lines. Each line is parsed on its own (the corner text is one
    line), then all lines joined as a fallback for a line OCR split in two. The first
    line to give a number provides number and total together."""
    lines = [ln for ln in lines if ln.strip()]
    known = tuple(known_codes)
    reads = [parse_text(ln, known) for ln in lines]
    if len(lines) > 1:
        reads.append(parse_text(" ".join(lines), known))
    with_number = next((r for r in reads if r.number is not None), None)
    with_code = next((r for r in reads if r.set_code is not None), None)
    return CornerRead(
        number=with_number.number if with_number else None,
        printed_total=with_number.printed_total if with_number else None,
        set_code=with_code.set_code if with_code else None,
        language=with_code.language if with_code else None,
        regulation=with_code.regulation if with_code else None,
        text=" | ".join(clean(ln) for ln in lines),
    )
