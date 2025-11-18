from __future__ import annotations

import ast
import contextlib
import io
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from appworld.environment import AppWorld

from API_wrapper import APIsWrapper, Recorder, iter_provenance
from static_analyser import annotate_edges

logger = logging.getLogger(__name__)


@dataclass
class AnnotationStats:
    total_edges: int = 0
    edges_with_snippets: int = 0
    edges_with_bridge_vars: int = 0
    edges_with_invalid_call_id: int = 0
    new_edges: int = 0


@dataclass
class AnnotationEvent:
    cell_index: int
    code: str
    output: str
    syntax_ok: bool
    edge_range: Tuple[int, int]
    stats: AnnotationStats = field(default_factory=AnnotationStats)
    stdout: str = ""
    error: Optional[str] = None


class WorldWrapper(AppWorld):
    """
    Extended AppWorld that automatically wraps AppWorld APIs with provenance tracking
    and triggers AST-based edge annotation after every executed code cell.

    Parameters
    ----------
    task_id:
        AppWorld task identifier.
    annotate_on_execute:
        When True (default), run `static_analyser.annotate_edges` after each execution.
    capture_annotation_stdout:
        Capture annotate_edges' printed diagnostics and store them in `annotation_events`.
    log_annotation_stdout:
        If True, forward captured annotation output to the standard logger.
    reset_recorder_on_reinitialize:
        If True, re-create the Recorder whenever the AppWorld shell is re-initialised.
    """

    def __init__(
        self,
        task_id: str,
        *,
        annotate_on_execute: bool = True,
        capture_annotation_stdout: bool = True,
        log_annotation_stdout: bool = False,
        reset_recorder_on_reinitialize: bool = True,
        auto_wrap_apis: bool = True,
        **kwargs: Any,
    ) -> None:
        self.annotate_on_execute = annotate_on_execute
        self.capture_annotation_stdout = capture_annotation_stdout
        self.log_annotation_stdout = log_annotation_stdout
        self.reset_recorder_on_reinitialize = reset_recorder_on_reinitialize
        self.auto_wrap_apis = auto_wrap_apis

        self.recorder: Recorder = Recorder()
        self._cell_history: List[str] = []
        self._annotation_events: List[AnnotationEvent] = []
        self._last_edge_count: int = 0
        self._real_apis: Any | None = None

        super().__init__(task_id=task_id, **kwargs)

    # --------------------------------------------------------------------- #
    # Properties / helpers
    # --------------------------------------------------------------------- #
    @property
    def cell_history(self) -> List[str]:
        """Return a copy of the executed cell history."""
        return list(self._cell_history)

    @property
    def annotation_events(self) -> List[AnnotationEvent]:
        """Return recorded annotation events."""
        return list(self._annotation_events)

    # --------------------------------------------------------------------- #
    # Core overrides
    # --------------------------------------------------------------------- #
    def _execute_preamble(self) -> None:
        super()._execute_preamble()
        if not self.auto_wrap_apis:
            return

        self._install_api_wrapper(reset=self.reset_recorder_on_reinitialize)

    def execute(self, code: str) -> str:
        if not isinstance(code, str):
            raise TypeError("code must be a string.")

        stripped_code = code.strip("\n")
        syntax_ok = True

        if stripped_code:
            try:
                ast.parse(stripped_code)
            except SyntaxError:
                syntax_ok = False

        # Track new edges produced by this execution.
        prev_edge_count = len(self.recorder.edges)

        output = super().execute(code)

        if syntax_ok and stripped_code:
            self._cell_history.append(stripped_code)
        else:
            logger.debug("Skipping cell history append due to syntax error or empty code.")

        if self.annotate_on_execute and self._cell_history:
            self._annotate_after_execution(
                code=stripped_code,
                output=output,
                syntax_ok=syntax_ok,
                prev_edge_count=prev_edge_count,
            )

        return output

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._reset_tracking(clear_history=True)

    # --------------------------------------------------------------------- #
    # Public utilities
    # --------------------------------------------------------------------- #
    def reset_tracking(self) -> None:
        """Manually reset provenance recorder and history while keeping the world alive."""
        self._reset_tracking(clear_history=True)
        if self.auto_wrap_apis:
            self._install_api_wrapper(reset=False)

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    def _install_api_wrapper(self, *, reset: bool) -> None:
        if self.shell is None:
            logger.warning("Interactive shell unavailable; cannot install API wrapper.")
            return

        real_apis = self.apis
        if isinstance(real_apis, APIsWrapper):
            real_apis = real_apis._real  # type: ignore[attr-defined]
        self._real_apis = real_apis

        if reset:
            self.recorder = Recorder()
            self._last_edge_count = 0
            self._annotation_events.clear()
            self._cell_history.clear()

        self.apis = APIsWrapper(real_apis, self.recorder)
        self.shell.user_ns["apis"] = self.apis
        self.shell.user_ns["recorder"] = self.recorder
        self.shell.user_ns.setdefault("iter_provenance", iter_provenance)

    def _annotate_after_execution(
        self,
        *,
        code: str,
        output: str,
        syntax_ok: bool,
        prev_edge_count: int,
    ) -> None:
        if not self._cell_history:
            return

        new_edges = self.recorder.edges[prev_edge_count:]
        cell_index = len(self._cell_history) - 1
        for edge in new_edges:
            edge.setdefault("cell_index", cell_index)

        stats = self._build_stats(new_edges=new_edges)

        stdout_capture = ""
        annotation_error: str | None = None
        buffer: io.StringIO | None
        if self.capture_annotation_stdout:
            buffer = io.StringIO()
            ctx: contextlib.AbstractContextManager[Any] = contextlib.redirect_stdout(buffer)
        else:
            buffer = None
            ctx = contextlib.nullcontext()

        with ctx:
            try:
                annotate_edges(self._cell_history, self.recorder.edges)
            except Exception as exc:  # pragma: no cover - defensive
                annotation_error = str(exc)
                logger.exception("Failed to annotate edges after execute.")
            finally:
                if buffer is not None:
                    stdout_capture = buffer.getvalue()

        if self.log_annotation_stdout and stdout_capture.strip():
            logger.info(stdout_capture.rstrip())

        event = AnnotationEvent(
            cell_index=cell_index,
            code=code,
            output=output,
            syntax_ok=syntax_ok,
            edge_range=(prev_edge_count, len(self.recorder.edges)),
            stats=stats,
            stdout=stdout_capture,
            error=annotation_error,
        )
        self._annotation_events.append(event)
        self._last_edge_count = len(self.recorder.edges)

    def _build_stats(self, *, new_edges: Sequence[Dict[str, Any]]) -> AnnotationStats:
        edges = self.recorder.edges
        total_edges = len(edges)
        edges_with_snippets = sum(1 for edge in edges if edge.get("bridge_snippets"))
        edges_with_bridge_vars = sum(1 for edge in edges if edge.get("bridge_var_names"))
        edges_with_invalid_call_id = sum(
            1 for edge in edges if not isinstance(edge.get("dst", {}).get("call_id"), int)
        )

        stats = AnnotationStats(
            total_edges=total_edges,
            edges_with_snippets=edges_with_snippets,
            edges_with_bridge_vars=edges_with_bridge_vars,
            edges_with_invalid_call_id=edges_with_invalid_call_id,
            new_edges=len(new_edges),
        )
        return stats

    def _reset_tracking(self, *, clear_history: bool) -> None:
        self.recorder = Recorder()
        self._last_edge_count = 0
        self._annotation_events.clear()
        if clear_history:
            self._cell_history.clear()

        if self.auto_wrap_apis and self._real_apis is not None and self.shell is not None:
            self.apis = APIsWrapper(self._real_apis, self.recorder)
            self.shell.user_ns["apis"] = self.apis
            self.shell.user_ns["recorder"] = self.recorder


__all__ = ["WorldWrapper", "AnnotationEvent", "AnnotationStats"]


