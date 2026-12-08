"""Run files, the audit log, and the rules for a person's decisions.

Like `review/store.py`, every edit rule lives here so the CLI (and any future page)
stays a thin layer: what can be approved, what needs a price typed in, and what is
final once the sheet is written.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from pathlib import Path

from pokepipe.pricefind.models import AuditEvent, PriceRun, Proposal, _now

RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,120}$")
MAX_USD = 5000.0  # same ceiling as the format check


class PriceError(ValueError):
    """A request the rules refuse (shown to the person, nothing changed)."""


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-") or "run"


class PriceStore:
    """`<prices_dir>/runs/<run_id>.json` + `<prices_dir>/audit.jsonl`."""

    def __init__(self, prices_dir: Path) -> None:
        self.prices_dir = prices_dir
        self.runs_dir = prices_dir / "runs"
        self.audit_path = prices_dir / "audit.jsonl"

    # --- files ---------------------------------------------------------------------------

    def new_run_id(self, base: str, now: datetime | None = None) -> str:
        stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
        run_id, n = f"{_slugify(base)}-{stamp}", 2
        while self.path(run_id).exists():
            run_id, n = f"{_slugify(base)}-{stamp}-{n}", n + 1
        return run_id

    def path(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id):
            raise PriceError(f"bad run id {run_id!r}")
        return self.runs_dir / f"{run_id}.json"

    def exists(self, run_id: str) -> bool:
        return self.path(run_id).exists()

    def load(self, run_id: str) -> PriceRun:
        path = self.path(run_id)
        if not path.exists():
            raise PriceError(f"no price run {run_id!r}")
        return PriceRun.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, run: PriceRun) -> None:
        path = self.path(run.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def runs(self) -> list[PriceRun]:
        if not self.runs_dir.exists():
            return []
        out = []
        for p in self.runs_dir.glob("*.json"):
            try:
                out.append(PriceRun.model_validate_json(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):  # one unreadable file mustn't hide the rest
                continue
        return sorted(out, key=lambda r: r.created_at)

    def log(self, *events: AuditEvent) -> None:
        """Append-only: past lines are never rewritten."""
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            for e in events:
                f.write(e.model_dump_json() + "\n")

    def audit(self, run_id: str | None = None) -> list[AuditEvent]:
        if not self.audit_path.exists():
            return []
        lines = self.audit_path.read_text(encoding="utf-8").splitlines()
        events = [AuditEvent.model_validate_json(x) for x in lines if x.strip()]
        return [e for e in events if run_id is None or e.run_id == run_id]

    # --- decisions -----------------------------------------------------------------------

    def _open(self, run_id: str) -> PriceRun:
        run = self.load(run_id)
        if run.stage != "awaiting_approval":
            raise PriceError(f"{run_id} is {run.stage}, not waiting for approval"
                             + (" (the sheet is written; start a new run)"
                                if run.stage == "done" else ""))
        return run

    @staticmethod
    def _pick(run: PriceRun, ids: list[int]) -> list[Proposal]:
        try:
            return [run.proposal(i) for i in ids]
        except KeyError as exc:
            raise PriceError(f"no proposal #{exc.args[0]} in {run.run_id}") from exc

    def approve(self, run_id: str, ids: list[int] | None = None, note: str = "") -> list[Proposal]:
        """Approve the given proposals, or with no ids every pending one, at the price
        the agent proposed. A proposal the checks rejected can't be approved as it
        stands: the person sets the price with `edit` instead."""
        run = self._open(run_id)
        chosen = run.pending if ids is None else self._pick(run, ids)
        for p in chosen:
            if p.decided_by == "checks" or p.failures:
                raise PriceError(f"#{p.id} {p.key} was rejected by the checks ({p.note}); "
                                 "set a price yourself with `edit` if you know it")
        events = []
        for p in chosen:
            if p.status == "approved" and p.final_usd == p.usd:
                continue
            p.status, p.decided_by, p.decided_at = "approved", "person", _now()
            p.final_usd, p.note = p.usd, note
            events.append(AuditEvent(run_id=run_id, event="approved", by="person",
                                     printing=p.key, usd=p.usd, detail=note))
        self.save(run)
        self.log(*events)
        return chosen

    def edit(self, run_id: str, pid: int, usd: float, note: str = "") -> Proposal:
        """A person's own price for a printing: approved at that price. Works on any
        proposal of an open run, including one the checks rejected, because the
        number is now the person's, not the model's."""
        if not (math.isfinite(usd) and 0 < usd <= MAX_USD):
            raise PriceError(f"${usd} is not a price between $0 and ${MAX_USD:,.0f}")
        run = self._open(run_id)
        (p,) = self._pick(run, [pid])
        p.status, p.decided_by, p.decided_at = "approved", "person", _now()
        p.final_usd, p.note = round(usd, 2), note
        self.save(run)
        self.log(AuditEvent(run_id=run_id, event="edited", by="person", printing=p.key,
                            usd=p.final_usd,
                            detail=f"agent proposed ${p.usd:.2f}" + (f"; {note}" if note else "")))
        return p

    def reject(self, run_id: str, ids: list[int], reason: str = "") -> list[Proposal]:
        run = self._open(run_id)
        chosen = self._pick(run, ids)
        events = []
        for p in chosen:
            if p.status == "rejected":
                continue
            p.status, p.decided_by, p.decided_at = "rejected", "person", _now()
            p.final_usd, p.note = None, reason
            events.append(AuditEvent(run_id=run_id, event="rejected", by="person",
                                     printing=p.key, usd=p.usd, detail=reason))
        self.save(run)
        self.log(*events)
        return chosen
