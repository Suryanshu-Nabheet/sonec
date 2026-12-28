"""Agent runtime integration test."""

from __future__ import annotations

from pathlib import Path

import pytest
from sonec.agent.runtime import AgentRuntime
from sonec.app import build_agent
from sonec.core.config import load_settings
from sonec.core.events import EventBus
from sonec.core.types import Message, Role, ToolCall
from sonec.llm.provider import MockProvider
from sonec.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_agent_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    provider = MockProvider(
        [
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="fs_write",
                        arguments={"path": "out.txt", "content": "done"},
                    )
                ],
            ),
            Message(role=Role.ASSISTANT, content="Wrote out.txt"),
        ]
    )
    settings = load_settings(workspace=tmp_path, provider="mock", max_iterations=5)
    agent, *_ = build_agent(settings=settings, provider=provider, persist_memory=False)
    result = await agent.run("Write out.txt with done")
    assert result.completed
    assert result.success is False  # success requires environment grading
    assert (tmp_path / "out.txt").read_text() == "done"
    assert result.iterations == 2
    assert result.harness_version
    assert result.tool_schema_hash


@pytest.mark.asyncio
async def test_runtime_reuse_scopes_events_and_closes_each_run_log(tmp_path: Path) -> None:
    events = EventBus()
    provider = MockProvider(
        [
            Message(role=Role.ASSISTANT, content="first complete"),
            Message(role=Role.ASSISTANT, content="second complete"),
        ]
    )
    runtime = AgentRuntime(
        provider,
        ToolRegistry(),
        events=events,
        log_dir=tmp_path / "trajectories",
    )

    first = await runtime.run("first task")
    second = await runtime.run("second task")

    first_started = next(event for event in first.events if event.kind.value == "started")
    second_started = next(event for event in second.events if event.kind.value == "started")
    assert first_started.payload["run_id"] != second_started.payload["run_id"]
    assert all(
        event.payload.get("run_id") != first_started.payload["run_id"]
        for event in second.events
    )
    logs = sorted((tmp_path / "trajectories").glob("*.jsonl"))
    assert len(logs) == 2
    assert all('"type": "run_end"' in path.read_text(encoding="utf-8") for path in logs)


@pytest.mark.asyncio
async def test_runtime_blocks_immediate_retry_of_same_failed_tool_call() -> None:
    repeated_call = lambda call_id: ToolCall(  # noqa: E731
        id=call_id,
        name="not_registered",
        arguments={"path": "missing.py"},
    )
    provider = MockProvider(
        [
            Message(role=Role.ASSISTANT, tool_calls=[repeated_call("first")]),
            Message(role=Role.ASSISTANT, tool_calls=[repeated_call("second")]),
            Message(role=Role.ASSISTANT, content="I inspected the error and stopped retrying."),
        ]
    )
    runtime = AgentRuntime(provider, ToolRegistry(), log_dir=None)
    result = await runtime.run("Use the unavailable tool")
    tool_results = [message for message in result.messages if message.role == Role.TOOL]
    assert len(tool_results) == 2
    assert "Unknown tool" in (tool_results[0].content or "")
    assert "Repeated unchanged tool call blocked" in (tool_results[1].content or "")


@pytest.mark.asyncio
async def test_runtime_nudges_after_extended_read_only_exploration(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Project\n", encoding="utf-8")
    responses = [
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ToolCall(
                    id=f"read-{index}",
                    name="fs_read",
                    arguments={"path": "README.md"},
                )
            ],
        )
        for index in range(12)
    ]
    responses.append(Message(role=Role.ASSISTANT, content="The project title is Project."))
    provider = MockProvider(responses)
    settings = load_settings(workspace=tmp_path, provider="mock", max_iterations=20)
    agent, *_ = build_agent(settings=settings, provider=provider, persist_memory=False)

    result = await agent.run("Read the README and report its title.")

    nudges = [
        message
        for message in result.messages
        if message.role == Role.USER and "Progress check:" in (message.content or "")
    ]
    assert result.completed
    assert len(nudges) == 1
    assert "read-only tool calls without editing" in (nudges[0].content or "")
    warning = next(
        event
        for event in result.events
        if event.message == "agent is exploring without making an edit"
    )
    assert warning.payload["explore_calls_without_edit"] == 12
