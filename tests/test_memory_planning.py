"""Memory and planning tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from sonec.app import build_runtime
from sonec.core.config import load_settings
from sonec.core.types import Message, Role
from sonec.llm.provider import MockProvider
from sonec.memory.store import FileMemoryStore
from sonec.planning.planner import Planner, heuristic_plan


def test_memory_notes(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "mem")
    note_id = store.add_note("prefer pytest", tags=["testing"])
    assert note_id
    hits = store.search_notes("pytest")
    assert hits
    # reload
    store2 = FileMemoryStore(tmp_path / "mem")
    assert store2.search_notes("pytest")


@pytest.mark.asyncio
async def test_runtime_can_save_and_retrieve_durable_memory(tmp_path: Path) -> None:
    settings = load_settings(workspace=tmp_path, provider="mock")
    first_store = FileMemoryStore(tmp_path / "memory")
    first_provider = MockProvider(
        [
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[
                    {
                        "id": "remember",
                        "name": "memory_note",
                        "arguments": {
                            "text": "Project verification uses pytest and ruff.",
                            "tags": ["project", "verification"],
                        },
                    }
                ],
            ),
            Message(role=Role.ASSISTANT, content="Saved the reusable project checks."),
        ]
    )
    runtime, *_ = build_runtime(
        settings=settings,
        provider=first_provider,
        memory=first_store,
        persist_memory=False,
        log_dir=tmp_path / "first-run",
    )
    assert {spec.name for spec in runtime.core_specs} >= {"memory_note", "memory_search"}
    await runtime.run("Remember the project's verification commands")

    second_store = FileMemoryStore(tmp_path / "memory")
    assert second_store.search_notes("project verification")
    second_provider = MockProvider(
        [
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[
                    {
                        "id": "recall",
                        "name": "memory_search",
                        "arguments": {"query": "verification commands"},
                    }
                ],
            ),
            Message(role=Role.ASSISTANT, content="The project uses pytest and ruff."),
        ]
    )
    runtime2, *_ = build_runtime(
        settings=settings,
        provider=second_provider,
        memory=second_store,
        persist_memory=False,
        log_dir=tmp_path / "second-run",
    )
    result = await runtime2.run("Recall the verification commands")
    tool_result = next(message for message in result.messages if message.role == Role.TOOL)
    assert "pytest" in (tool_result.content or "")
    assert any(
        "PROJECT MEMORY" in (message.content or "")
        and "pytest" in (message.content or "")
        for message in second_provider.calls[0].messages
    )


def test_heuristic_plan() -> None:
    plan = heuristic_plan("Add logging")
    assert plan.steps
    assert plan.goal == "Add logging"


@pytest.mark.asyncio
async def test_planner_with_invalid_llm_json() -> None:
    provider = MockProvider([Message(role=Role.ASSISTANT, content="not-json")])
    plan = await Planner(provider).create_plan("Ship feature X")
    assert plan.steps
