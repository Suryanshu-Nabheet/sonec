"""Agent memory: short-term transcript + durable notes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from sonec.core.types import Message, new_id, utc_now


class MemoryStore(Protocol):
    def add_message(self, message: Message) -> None: ...

    def messages(self) -> list[Message]: ...

    def add_note(self, text: str, *, tags: list[str] | None = None) -> str: ...

    def search_notes(self, query: str, *, limit: int = 10) -> list[dict[str, object]]: ...

    def clear_messages(self) -> None: ...


class InMemoryStore:
    """Process-local memory suitable for single runs and tests."""

    def __init__(self) -> None:
        self._messages: list[Message] = []
        self._notes: list[dict[str, object]] = []

    def add_message(self, message: Message) -> None:
        self._messages.append(message)

    def messages(self) -> list[Message]:
        return list(self._messages)

    def add_note(self, text: str, *, tags: list[str] | None = None) -> str:
        note_id = new_id("note_")
        self._notes.append(
            {
                "id": note_id,
                "text": text,
                "tags": list(tags or []),
                "created_at": utc_now().isoformat(),
            }
        )
        return note_id

    def search_notes(self, query: str, *, limit: int = 10) -> list[dict[str, object]]:
        needle = query.lower().strip()
        limit = max(0, limit)
        if limit == 0:
            return []
        if not needle:
            return list(reversed(self._notes[-limit:]))
        query_terms = set(re.findall(r"[a-z0-9_]+", needle))
        ranked: list[tuple[int, int, dict[str, object]]] = []
        for index, note in enumerate(self._notes):
            tags = note.get("tags", [])
            searchable = " ".join(
                [str(note.get("text", "")), *(str(tag) for tag in tags)]  # type: ignore[union-attr]
            ).lower()
            note_terms = set(re.findall(r"[a-z0-9_]+", searchable))
            overlap = len(query_terms & note_terms)
            if overlap or needle in searchable:
                phrase_bonus = int(needle in searchable)
                ranked.append((overlap + phrase_bonus, index, note))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [note for _, _, note in ranked[:limit]]

    def clear_messages(self) -> None:
        self._messages.clear()


class FileMemoryStore(InMemoryStore):
    """Persists notes to disk; transcript stays in-memory per run."""

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._notes_path = self.directory / "notes.jsonl"
        self._load_notes()

    def _load_notes(self) -> None:
        if not self._notes_path.exists():
            return
        with self._notes_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                self._notes.append(json.loads(line))

    def add_note(self, text: str, *, tags: list[str] | None = None) -> str:
        note_id = super().add_note(text, tags=tags)
        note = self._notes[-1]
        with self._notes_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(note, ensure_ascii=False) + "\n")
        return note_id
