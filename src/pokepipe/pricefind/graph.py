"""The price finder as a checkpointed LangGraph graph that waits for a person.

    propose (agent) → check (code) → approval ⏸ → write (price sheet) → END

Built like the pipeline graph (`graph/pipeline.py`):

- **The model sits in one node.** `propose` runs the tool loop (`agent.py`); every
  other node is code. `check` decides what a person even gets to see.
- **Approval is a real `interrupt()`.** The `approval` node pauses the graph while any
  proposal is pending. Decisions are made in the run file through the CLI
  (`PriceStore.approve / edit / reject`), never in graph state, and `resume` re-enters
  the node, which pauses again if anything is still undecided.
- **Checkpointed.** A SQLite saver (`data/graph/prices.sqlite`, one thread per run id)
  records each finished node. If the model call crashes (network, API), the run is
  marked failed and `resume` retries `propose`; nothing before it re-runs.
- **The sheet is written in one place.** Only `write`, only after the interrupt has
  been passed, and only the approved rows.

Graph state is just the run id: the run file is the state, so it can be read and
edited by hand, and nothing in the checkpoint holds SDK objects.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from pokepipe.pricefind import service
from pokepipe.pricefind.agent import PriceAgentSettings
from pokepipe.pricefind.checks import CheckRules
from pokepipe.pricefind.models import AuditEvent, PriceRun
from pokepipe.pricefind.service import SetContext
from pokepipe.pricefind.sources import PriceSource
from pokepipe.pricefind.store import PriceStore


class PriceGraphState(TypedDict):
    run_id: str


def open_checkpointer(path: Path) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


class PriceFinder:
    """Start, pause and resume price runs. Dependencies are factories so `resume` of
    a run waiting for approval never needs an API key or the network."""

    def __init__(
        self,
        store: PriceStore,
        context: Callable[[str], SetContext],  # set id → cards + current price book
        client: Callable[[], object],  # → anthropic client
        sources: Callable[[str], list[PriceSource]],  # set id → price sources
        checkpointer,
        sheets_dir: Path,
        settings: PriceAgentSettings = PriceAgentSettings(),
        rules: CheckRules = CheckRules(),
        today: Callable[[], date] = date.today,
    ) -> None:
        self.store = store
        self.context = context
        self.client = client
        self.sources = sources
        self.sheets_dir = sheets_dir
        self.settings = settings
        self.rules = rules
        self.today = today
        self.graph = self._build().compile(checkpointer=checkpointer)

    # --- nodes ---------------------------------------------------------------------------

    def _propose(self, state: PriceGraphState) -> dict:
        run = self.store.load(state["run_id"])
        if run.proposed:  # finished before a crash later on
            return {}
        run.stage, run.error = "proposing", None
        self.store.save(run)
        run = service.propose(run, self.context(run.set_id), self.client(),
                              self.sources(run.set_id), self.settings, self.today())
        self.store.save(run)
        self.store.log(*service.proposal_events(run))
        return {}

    def _check(self, state: PriceGraphState) -> dict:
        run = self.store.load(state["run_id"])
        if not run.checked:
            run = service.check(run, self.context(run.set_id), self.today(), self.rules)
            self.store.save(run)
            self.store.log(*service.check_events(run))
        return {}

    def _approval(self, state: PriceGraphState) -> dict:
        # Paused here until no proposal is pending. On resume the node runs again from
        # the top and re-reads the run file, so a decision undone meanwhile pauses again.
        run = self.store.load(state["run_id"])
        while run.pending:
            interrupt({"run_id": run.run_id, "pending": len(run.pending)})
            run = self.store.load(state["run_id"])
        return {}

    def _write(self, state: PriceGraphState) -> dict:
        run = self.store.load(state["run_id"])
        if run.stage != "done":
            run = service.write(run, self.store, self.sheets_dir)
            self.store.save(run)
        return {}

    def _build(self) -> StateGraph:
        g = StateGraph(PriceGraphState)
        g.add_node("propose", self._propose)
        g.add_node("check", self._check)
        g.add_node("approval", self._approval)
        g.add_node("write", self._write)
        g.add_edge(START, "propose")
        g.add_edge("propose", "check")
        g.add_edge("check", "approval")
        g.add_edge("approval", "write")
        g.add_edge("write", END)
        return g

    # --- interface -----------------------------------------------------------------------

    def _config(self, run_id: str) -> dict:
        return {"configurable": {"thread_id": f"prices:{run_id}"}}

    def waiting(self, run_id: str) -> bool:
        """Paused at the approval interrupt."""
        return bool(self.graph.get_state(self._config(run_id)).interrupts)

    def advance(self, run_id: str) -> PriceRun:
        """Take the run as far as it can go: to the approval pause, or to the end.

        First call starts it; later calls resume a crashed step, or pass the approval
        once nothing is pending (else it stays paused and nothing re-runs). A failure
        is written to the run file, not raised.
        """
        cfg = self._config(run_id)
        try:
            snap = self.graph.get_state(cfg)
            if not snap.values:
                self.graph.invoke({"run_id": run_id}, cfg)
            elif snap.interrupts:
                if not self.store.load(run_id).pending:
                    self.graph.invoke(Command(resume=True), cfg)
            elif snap.next:
                self.graph.invoke(None, cfg)
        except Exception as exc:  # noqa: BLE001 — recorded; `resume` retries the step
            run = self.store.load(run_id)
            run.stage, run.error = "failed", f"{type(exc).__name__}: {exc}"
            self.store.save(run)
            self.store.log(AuditEvent(run_id=run_id, event="failed", by="system",
                                      detail=run.error))
        return self.store.load(run_id)
