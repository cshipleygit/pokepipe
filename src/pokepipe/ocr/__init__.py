"""Corner OCR: read the set code and collector number printed on a card.

The bottom-left of a modern card prints a regulation mark, the set code and language
(`MEW EN`) and `number/printed total` (`001/165`). CLIP identifies cards by their art,
so it can't separate printings that share it (split-art twins, a card reprinted in
another set); the printed number can. Measured once as a primary identifier and found
slower and less accurate than CLIP (CLAUDE.md, "Set code + collector number"), so it is
built here as an opt-in *second opinion*: a tie-breaker for auto-review, a tool for the
recovery agent, and a set vote over a video's reads.

Layout, pure logic first:
    parse.py     OCR text → CornerRead (set code, language, number, printed total)
    vote.py      many frames' reads → one CornerVote with support and share
    match.py     a vote → a card in a cached set; a video's votes → likely set(s)
    image.py     where the corner is in a card box, crops, sharpness
    engine.py    OcrEngine protocol + the rapidocr implementation (optional extra)
    reader.py    frames + card box → sharpest crops → OCR → parse → vote
    tiebreak.py  settle a near-tie between printings from a vote (auto-review hook)
    evaluate.py  score corner_reads.json against a finished human review
    video.py     I/O: decode full-resolution frames around a pull
    service.py   read every pull of a video → corner_reads.json
    cli.py       `pokepipe ocr check|read|eval|sets`
"""
