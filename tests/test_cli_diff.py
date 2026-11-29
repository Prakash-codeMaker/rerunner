"""Tests verifying rerunner CLI inspect and diff commands."""

from __future__ import annotations

from pathlib import Path
from typer.testing import CliRunner

from rerunner import Cassette
from rerunner.cli import app
from rerunner.models import CassetteEntry, RecordedRequest, RecordedResponse

runner = CliRunner(env={"COLUMNS": "200"})


def test_cli_inspect_command(tmp_path: Path) -> None:
    cassette_file = tmp_path / "inspect_test.zst"
    cassette = Cassette(cassette_file)

    # Add HTTP entry with tokens
    req = RecordedRequest(method="POST", url="https://api.openai.com/v1/chat", request_key="key1")
    resp = RecordedResponse(
        status_code=200,
        body='{"choices": [], "usage": {"total_tokens": 150}}',
        is_streaming=True,
        chunks=["data: chunk1", "data: chunk2"],
        chunk_delays_ms=[12.5, 15.0],
    )
    cassette.append(CassetteEntry(step=1, entry_type="http", request=req, response=resp))

    # Add Tool entry
    cassette.append(
        CassetteEntry(
            step=2,
            entry_type="tool",
            side_effect_name="query_database",
            side_effect_args=["SELECT 1"],
            side_effect_result={"ok": True},
        )
    )
    cassette.save()

    result = runner.invoke(app, ["inspect", str(cassette_file)])
    assert result.exit_code == 0
    assert "POST" in result.output
    assert "/v1/chat" in result.output
    assert "query_database(...)" in result.output
    assert "150" in result.output
    assert "27.5ms" in result.output


def test_cli_inspect_does_not_truncate_url_at_80_columns(tmp_path: Path) -> None:
    narrow_runner = CliRunner(env={"COLUMNS": "80"})
    cassette_file = tmp_path / "inspect_narrow.jsonl"
    cassette = Cassette(cassette_file)
    cassette.append(
        CassetteEntry(
            step=1,
            entry_type="http",
            request=RecordedRequest(
                method="POST",
                url="https://api.openai.com/v1/chat/completions",
                request_key="key1",
            ),
            response=RecordedResponse(
                status_code=200,
                body='{"choices": [], "usage": {"total_tokens": 42}}',
            ),
        )
    )
    cassette.save()

    result = narrow_runner.invoke(app, ["inspect", str(cassette_file)])
    assert result.exit_code == 0
    # Reconstruct text from column 3 ("Method / URL / Function") across folded table rows
    target_fragments = [
        line.split("│")[3].strip()
        for line in result.output.splitlines()
        if line.count("│") >= 7 and "Method / URL / Function" not in line
    ]
    joined_target = "".join(target_fragments)
    assert "api.openai.com/v1/chat/completions" in joined_target
    assert "…" not in result.output


def test_cli_diff_identical_cassettes(tmp_path: Path) -> None:
    cassette_a = tmp_path / "a.jsonl"
    cassette_b = tmp_path / "b.jsonl"

    c1 = Cassette(cassette_a)
    req = RecordedRequest(method="GET", url="https://api.example.com", request_key="k1")
    resp = RecordedResponse(status_code=200, body='{"usage": {"total_tokens": 50}}')
    c1.append(CassetteEntry(step=1, entry_type="http", request=req, response=resp))
    c1.save()

    c2 = Cassette(cassette_b)
    c2.append(CassetteEntry(step=1, entry_type="http", request=req, response=resp))
    c2.save()

    result = runner.invoke(app, ["diff", str(cassette_a), str(cassette_b)])
    assert result.exit_code == 0
    assert "structurally identical" in result.output

    # With fail-on-drift
    result_fail = runner.invoke(app, ["diff", str(cassette_a), str(cassette_b), "--fail-on-drift"])
    assert result_fail.exit_code == 0


def test_cli_diff_with_drift_and_fail_on_drift(tmp_path: Path) -> None:
    cassette_a = tmp_path / "drift_a.jsonl"
    cassette_b = tmp_path / "drift_b.jsonl"

    c1 = Cassette(cassette_a)
    req_a = RecordedRequest(method="GET", url="https://api.example.com/v1", request_key="k1")
    resp_a = RecordedResponse(status_code=200, body='{"usage": {"total_tokens": 100}}')
    c1.append(CassetteEntry(step=1, entry_type="http", request=req_a, response=resp_a))
    c1.save()

    c2 = Cassette(cassette_b)
    req_b = RecordedRequest(method="GET", url="https://api.example.com/v2", request_key="k2")
    resp_b = RecordedResponse(status_code=200, body='{"usage": {"total_tokens": 150}}')
    c2.append(CassetteEntry(step=1, entry_type="http", request=req_b, response=resp_b))
    # Extra step in b
    c2.append(
        CassetteEntry(
            step=2,
            entry_type="tool",
            side_effect_name="search",
            side_effect_args=["query"],
            side_effect_result="found",
        )
    )
    c2.save()

    # Without --fail-on-drift: prints drift info, exits 0
    result = runner.invoke(app, ["diff", str(cassette_a), str(cassette_b)])
    assert result.exit_code == 0
    assert "Token Delta" in result.output
    assert "+50 tokens" in result.output

    # With --fail-on-drift: exits 1
    result_fail = runner.invoke(app, ["diff", str(cassette_a), str(cassette_b), "--fail-on-drift"])
    assert result_fail.exit_code == 1
    assert "Structural drift detected" in result_fail.output


async def test_cli_diff_tui_renders_changed_prompts_outputs_and_token_deltas(tmp_path: Path) -> None:
    from rerunner.diff_tui import CassetteDiffApp
    from rerunner.models import CassetteEntry, RecordedRequest, RecordedResponse
    from textual.widgets import DataTable, Static

    cassette_a = tmp_path / "tui_a.jsonl"
    cassette_b = tmp_path / "tui_b.jsonl"

    first_request_a = RecordedRequest(
        method="POST",
        url="https://api.example.com/chat",
        body='{"model":"gpt-test","messages":[{"role":"user","content":"old prompt"}]}',
        request_key="first",
    )
    first_response_a = RecordedResponse(
        status_code=200,
        body='{"choices":[{"message":{"content":"old answer"}}],"usage":{"total_tokens":10}}',
    )
    second_request = RecordedRequest(
        method="POST",
        url="https://api.example.com/chat",
        body='{"model":"gpt-test","messages":[{"role":"user","content":"shared prompt"}]}',
        request_key="second",
    )
    second_response = RecordedResponse(
        status_code=200,
        body='{"choices":[{"message":{"content":"shared answer"}}],"usage":{"total_tokens":20}}',
    )

    cassette_a_obj = Cassette(cassette_a)
    cassette_a_obj.append(
        CassetteEntry(
            step=1,
            entry_type="http",
            request=first_request_a,
            response=first_response_a,
        )
    )
    cassette_a_obj.append(
        CassetteEntry(
            step=2,
            entry_type="http",
            request=second_request,
            response=second_response,
        )
    )
    cassette_a_obj.save()

    cassette_b_obj = Cassette(cassette_b)
    cassette_b_obj.append(
        CassetteEntry(
            step=1,
            entry_type="http",
            request=RecordedRequest(
                method="POST",
                url="https://api.example.com/chat",
                body='{"model":"gpt-test","messages":[{"role":"user","content":"new prompt"}]}',
                request_key="first",
            ),
            response=RecordedResponse(
                status_code=200,
                body='{"choices":[{"message":{"content":"new answer"}}],"usage":{"total_tokens":15}}',
            ),
        )
    )
    cassette_b_obj.append(
        CassetteEntry(
            step=2,
            entry_type="http",
            request=second_request,
            response=second_response,
        )
    )
    cassette_b_obj.append(
        CassetteEntry(
            step=3,
            entry_type="tool",
            side_effect_name="search",
            side_effect_args=["extra"],
            side_effect_result={"found": True},
        )
    )
    cassette_b_obj.save()

    from rerunner.cassette_ops import diff_cassettes_report_from_objects

    loaded_a = Cassette.load(cassette_a, verify_integrity=False)
    loaded_b = Cassette.load(cassette_b, verify_integrity=False)
    report = diff_cassettes_report_from_objects(loaded_a, loaded_b)
    app = CassetteDiffApp(cassette_a, cassette_b, loaded_a, loaded_b, report)

    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        table = app.query_one("#steps", DataTable)
        assert table.row_count == 3
        assert "old prompt" in str(app.query_one("#a-prompt", Static).render())
        assert "new prompt" in str(app.query_one("#b-prompt", Static).render())
        assert "old answer" in str(app.query_one("#a-output", Static).render())
        assert "new answer" in str(app.query_one("#b-output", Static).render())
        assert "TOKEN" in str(app.query_one("#summary", Static).render())

        table.focus()
        table.move_cursor(row=1, column=0)
        await pilot.pause()
        assert "shared prompt" in str(app.query_one("#a-prompt", Static).render())
        assert "shared answer" in str(app.query_one("#b-output", Static).render())


def test_cli_diff_tui_keeps_fail_on_drift_exit_behavior(
    tmp_path: Path, monkeypatch
) -> None:
    from rerunner import diff_tui
    from rerunner.models import CassetteEntry, RecordedRequest, RecordedResponse

    cassette_a = tmp_path / "tui_cli_a.jsonl"
    cassette_b = tmp_path / "tui_cli_b.jsonl"
    for path, body in (
        (cassette_a, '{"choices":[],"usage":{"total_tokens":5}}'),
        (cassette_b, '{"choices":[],"usage":{"total_tokens":8}}'),
    ):
        cassette = Cassette(path)
        cassette.append(
            CassetteEntry(
                step=1,
                entry_type="http",
                request=RecordedRequest(
                    method="POST",
                    url="https://api.example.com/chat",
                    request_key="cli",
                ),
                response=RecordedResponse(status_code=200, body=body),
            )
        )
        cassette.save()

    monkeypatch.setattr(diff_tui, "run_diff_tui", lambda _a, _b: True)
    result = runner.invoke(
        app,
        ["diff", str(cassette_a), str(cassette_b), "--tui", "--fail-on-drift"],
    )
    assert result.exit_code == 1
    assert "Structural drift detected" in result.output
