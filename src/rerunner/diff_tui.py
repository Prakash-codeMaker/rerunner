"""Interactive side-by-side Textual viewer for cassette diffs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Static

from rerunner.cassette import Cassette
from rerunner.cassette_ops import (
    diff_cassettes_report_from_objects,
    extract_model_from_bodies,
    extract_tokens_from_body,
)
from rerunner.models import CassetteEntry

_MAX_DETAIL_CHARS = 8_000


def _bounded(text: str) -> str:
    if len(text) <= _MAX_DETAIL_CHARS:
        return text
    omitted = len(text) - _MAX_DETAIL_CHARS
    return f"{text[:_MAX_DETAIL_CHARS]}\n\n… truncated {omitted:,} characters …"


def _json_preview(value: Any) -> str:
    try:
        return _bounded(json.dumps(value, indent=2, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return _bounded(str(value))


def _content_text(value: Any) -> str:
    """Flatten common text-bearing content blocks without hiding unknown payloads."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        pieces: list[str] = []
        for part in value:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict):
                text_value = part.get("text")
                if isinstance(text_value, str):
                    pieces.append(text_value)
                elif isinstance(part.get("content"), str):
                    pieces.append(part["content"])
                elif part.get("type") in {"image", "image_url", "input_image"}:
                    pieces.append("[image content]")
                else:
                    pieces.append(_json_preview(part))
            else:
                pieces.append(str(part))
        return "\n".join(piece for piece in pieces if piece)
    if value is None:
        return ""
    return _json_preview(value)


def _extract_prompt(body: str) -> str:
    """Extract chat/input text, falling back to the complete formatted request JSON."""
    if not body:
        return "(no recorded request body)"
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return _bounded(body)

    if not isinstance(payload, dict):
        return _json_preview(payload)

    messages = payload.get("messages")
    if isinstance(messages, list):
        sections: list[str] = []
        system = payload.get("system")
        if system is not None:
            system_text = _content_text(system)
            if system_text:
                sections.append(f"system:\n{system_text}")
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or message.get("type") or "message")
            content = _content_text(message.get("content"))
            if content:
                sections.append(f"{role}:\n{content}")
        if sections:
            return _bounded("\n\n".join(sections))

    for key in ("prompt", "input", "system"):
        value = payload.get(key)
        if value is not None:
            text = _content_text(value)
            if text:
                return _bounded(text)

    return _json_preview(payload)


def _extract_output(body: str) -> str:
    """Extract common OpenAI, Anthropic, and Gemini output shapes."""
    if not body:
        return "(no recorded response body)"
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return _bounded(body)

    if not isinstance(payload, dict):
        return _json_preview(payload)

    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        message = choice.get("message")
        if isinstance(message, dict):
            content = _content_text(message.get("content"))
            if content:
                return _bounded(content)
        text_value = choice.get("text")
        if isinstance(text_value, str) and text_value:
            return _bounded(text_value)

    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text:
        return _bounded(output_text)

    content = payload.get("content")
    if content is not None:
        content_value = _content_text(content)
        if content_value:
            return _bounded(content_value)

    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        candidate = candidates[0]
        if isinstance(candidate, dict):
            candidate_content = candidate.get("content")
            if isinstance(candidate_content, dict):
                parts = _content_text(candidate_content.get("parts"))
                if parts:
                    return _bounded(parts)

    output = payload.get("output")
    if output is not None:
        output_value = _content_text(output)
        if output_value:
            return _bounded(output_value)

    text_value = payload.get("text")
    if isinstance(text_value, str) and text_value:
        return _bounded(text_value)

    return _json_preview(payload)


def _entry_tokens(entry: CassetteEntry | None) -> int | None:
    if entry is None or entry.response is None:
        return None
    body = entry.response.body or "\\n".join(entry.response.chunks)
    return extract_tokens_from_body(body)


def _format_tokens(value: int | None) -> str:
    return f"{value:,}" if value is not None else "—"


def _detail_text(
    heading: str,
    body: str,
    *,
    changed: bool,
    side: str,
) -> Text:
    """Create markup-safe Rich text and mark changed content on both sides."""
    text = Text()
    if changed:
        style = "bold red" if side == "a" else "bold green"
        body_style = "red" if side == "a" else "green"
        text.append(f"{heading}  •  CHANGED\n", style=style)
        text.append(body, style=body_style)
    else:
        text.append(f"{heading}\n", style="bold cyan")
        text.append(body, style="white")
    return text


class CassetteDiffApp(App[None]):
    """Navigate aligned cassette steps and inspect prompts and outputs side by side."""

    TITLE = "Rerunner Cassette Diff"
    SUB_TITLE = "↑/↓ select step · q quit"

    CSS = """
    Screen {
        layout: vertical;
    }
    #summary {
        height: 3;
        padding: 0 1;
        border: round $primary;
        content-align: left middle;
    }
    #steps {
        height: 11;
        min-height: 7;
        border-bottom: heavy $primary;
    }
    #comparison {
        height: 1fr;
        min-height: 12;
    }
    .compare-panel {
        width: 1fr;
        height: 1fr;
        border: round $accent;
        margin: 0 1;
    }
    .panel-title {
        height: 2;
        padding: 0 1;
        content-align: center middle;
        text-style: bold;
        background: $surface;
    }
    .detail-scroll {
        height: 1fr;
        padding: 0 1;
    }
    .panel-meta {
        height: auto;
        min-height: 2;
        padding: 1 0;
        color: $text-muted;
        border-bottom: solid $surface;
    }
    .detail-value {
        height: auto;
        min-height: 2;
        padding: 1 0;
    }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("escape", "quit", "Quit"),
    ]

    def __init__(
        self,
        cassette_a_path: Path | str,
        cassette_b_path: Path | str,
        cassette_a: Cassette,
        cassette_b: Cassette,
        report: dict[str, Any],
    ) -> None:
        super().__init__()
        self.cassette_a_path = str(cassette_a_path)
        self.cassette_b_path = str(cassette_b_path)
        self.cassette_a = cassette_a
        self.cassette_b = cassette_b
        self.report = report

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(self._summary(), id="summary")
        yield DataTable(id="steps", cursor_type="row", zebra_stripes=True)
        with Horizontal(id="comparison"):
            with Vertical(classes="compare-panel"):
                yield Static("CASSETTE A", id="a-title", classes="panel-title")
                with VerticalScroll(id="a-scroll", classes="detail-scroll"):
                    yield Static("", id="a-meta", classes="panel-meta")
                    yield Static("", id="a-prompt", classes="detail-value")
                    yield Static("", id="a-output", classes="detail-value")
            with Vertical(classes="compare-panel"):
                yield Static("CASSETTE B", id="b-title", classes="panel-title")
                with VerticalScroll(id="b-scroll", classes="detail-scroll"):
                    yield Static("", id="b-meta", classes="panel-meta")
                    yield Static("", id="b-prompt", classes="detail-value")
                    yield Static("", id="b-output", classes="detail-value")
        yield Footer()

    def _summary(self) -> Text:
        token_delta = int(self.report.get("token_delta", 0))
        sign = "+" if token_delta > 0 else ""
        summary = Text()
        summary.append("A ", style="bold yellow")
        summary.append(f"{self.report['steps_a']} steps  ")
        summary.append("B ", style="bold green")
        summary.append(f"{self.report['steps_b']} steps  ")
        summary.append("TOKEN Δ ", style="bold cyan")
        summary.append(f"{sign}{token_delta:,}  ")
        summary.append("PROMPT CHANGES ", style="bold cyan")
        summary.append(f"{self.report['prompt_diffs']}  ")
        summary.append("STATUS CHANGES ", style="bold cyan")
        summary.append(str(self.report["status_diffs"]))
        return summary

    def on_mount(self) -> None:
        table = self.query_one("#steps", DataTable)
        table.add_columns("Step", "Type", "A tokens", "B tokens", "Δ tokens", "Drift")
        steps = self.report.get("steps", [])
        for index, step in enumerate(steps):
            entry_a = self.cassette_a.entries[index] if index < len(self.cassette_a.entries) else None
            entry_b = self.cassette_b.entries[index] if index < len(self.cassette_b.entries) else None
            tokens_a = _entry_tokens(entry_a)
            tokens_b = _entry_tokens(entry_b)
            if tokens_a is not None and tokens_b is not None:
                delta_value = tokens_b - tokens_a
                delta = f"+{delta_value:,}" if delta_value > 0 else f"{delta_value:,}"
            else:
                delta = "—"
            drift = ", ".join(step.get("reasons", [])) if step.get("drift") else "MATCH"
            table.add_row(
                str(step.get("index", index + 1)),
                str(step.get("type", "Unknown")),
                _format_tokens(tokens_a),
                _format_tokens(tokens_b),
                delta,
                drift,
                key=str(index),
            )
        if steps:
            self._show_step(0)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show_step(event.cursor_row)

    def _show_step(self, index: int) -> None:
        steps = self.report.get("steps", [])
        if not 0 <= index < len(steps):
            return

        entry_a = self.cassette_a.entries[index] if index < len(self.cassette_a.entries) else None
        entry_b = self.cassette_b.entries[index] if index < len(self.cassette_b.entries) else None
        step = steps[index]

        prompt_a = self._prompt_for(entry_a)
        prompt_b = self._prompt_for(entry_b)
        output_a = self._output_for(entry_a)
        output_b = self._output_for(entry_b)

        prompt_changed = self._prompt_signature(entry_a) != self._prompt_signature(entry_b)
        output_changed = output_a != output_b
        drift_label = ", ".join(step.get("reasons", [])) if step.get("drift") else "MATCH"

        self.query_one("#a-title", Static).update(
            Text(f"A · {Path(self.cassette_a_path).name} · STEP {index + 1}", style="bold yellow")
        )
        self.query_one("#b-title", Static).update(
            Text(f"B · {Path(self.cassette_b_path).name} · STEP {index + 1}", style="bold green")
        )

        self.query_one("#a-meta", Static).update(self._metadata(entry_a, "A", drift_label))
        self.query_one("#b-meta", Static).update(self._metadata(entry_b, "B", drift_label))
        self.query_one("#a-prompt", Static).update(
            _detail_text("PROMPT / REQUEST", prompt_a, changed=prompt_changed, side="a")
        )
        self.query_one("#b-prompt", Static).update(
            _detail_text("PROMPT / REQUEST", prompt_b, changed=prompt_changed, side="b")
        )
        self.query_one("#a-output", Static).update(
            _detail_text("MODEL OUTPUT / RESULT", output_a, changed=output_changed, side="a")
        )
        self.query_one("#b-output", Static).update(
            _detail_text("MODEL OUTPUT / RESULT", output_b, changed=output_changed, side="b")
        )

    @staticmethod
    def _prompt_signature(entry: CassetteEntry | None) -> str | None:
        if entry is None:
            return None
        if entry.entry_type == "http" and entry.request is not None:
            return entry.request.body
        return json.dumps(
            {"args": entry.side_effect_args, "kwargs": entry.side_effect_kwargs},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

    @staticmethod
    def _prompt_for(entry: CassetteEntry | None) -> str:
        if entry is None:
            return "(no matching step in this cassette)"
        if entry.entry_type == "http":
            if entry.request is None:
                return "(HTTP request missing)"
            return _extract_prompt(entry.request.body)
        args = _json_preview(entry.side_effect_args or [])
        kwargs = _json_preview(entry.side_effect_kwargs or {})
        return f"Tool: {entry.side_effect_name or 'tool'}\nArgs: {args}\nKwargs: {kwargs}"

    @staticmethod
    def _output_for(entry: CassetteEntry | None) -> str:
        if entry is None:
            return "(no matching step in this cassette)"
        if entry.entry_type == "http":
            if entry.response is None:
                return "(HTTP response missing)"
            body = entry.response.body or "\\n".join(entry.response.chunks)
            return _extract_output(body)
        if entry.side_effect_exception:
            return f"Exception:\n{entry.side_effect_exception}"
        return _json_preview(entry.side_effect_result)

    @staticmethod
    def _metadata(entry: CassetteEntry | None, side: str, drift: str) -> Text:
        text = Text()
        if entry is None:
            text.append(f"{side}: step missing", style="bold red")
            return text
        if entry.entry_type == "http":
            request = entry.request
            response = entry.response
            model = extract_model_from_bodies(
                request.body if request is not None else "",
                response.body if response is not None else "",
            )
            status = str(response.status_code) if response is not None else "no response"
            target = (
                f"{request.method} {request.url}"
                if request is not None
                else "HTTP request unavailable"
            )
            text.append(f"{target}\n", style="bold")
            text.append(f"HTTP {status} · ", style="cyan")
            text.append(f"model {model or 'unknown'} · ", style="cyan")
            text.append(f"{drift}")
        else:
            name = entry.side_effect_name or "tool"
            status = "ERROR" if entry.side_effect_exception else "OK"
            text.append(f"{entry.entry_type.upper()} · {name}\n", style="bold")
            text.append(f"{status} · {drift}")
        return text


def run_diff_tui(cassette_a_path: Path | str, cassette_b_path: Path | str) -> bool:
    """Launch the interactive viewer and return whether the cassettes contain drift."""
    cassette_a = Cassette.load(cassette_a_path, verify_integrity=False)
    cassette_b = Cassette.load(cassette_b_path, verify_integrity=False)
    report = diff_cassettes_report_from_objects(cassette_a, cassette_b)
    CassetteDiffApp(
        cassette_a_path,
        cassette_b_path,
        cassette_a,
        cassette_b,
        report,
    ).run()
    return bool(report.get("has_drift"))
