"""Filesystem tool tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from sonec.core.errors import SecurityError
from sonec.core.workspace import Workspace
from sonec.filesystem.service import FilesystemTools


@pytest.mark.asyncio
async def test_write_read_edit_search(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    fs = FilesystemTools(ws)
    write = await fs.write_file({"path": "src/hello.py", "content": "print('hi')\n"})
    assert write.ok

    read = await fs.read_file({"path": "src/hello.py"})
    assert "print('hi')" in read.content

    edit = await fs.edit_file(
        {"path": "src/hello.py", "old_string": "print('hi')", "new_string": "print('hello')"}
    )
    assert edit.ok
    assert "hello" in (tmp_path / "src" / "hello.py").read_text()

    listed = await fs.list_dir({"path": "src"})
    assert any("hello.py" in e for e in listed.data["entries"])  # type: ignore[index]

    search = await fs.search({"query": "hello"})
    assert search.data["matches"]  # type: ignore[index]


@pytest.mark.asyncio
async def test_patch_applies_multiple_unique_edits(tmp_path: Path) -> None:
    target = tmp_path / "src" / "calc.py"
    target.parent.mkdir()
    target.write_text("def calc(x):\n    value = x + 1\n    return value\n", encoding="utf-8")
    fs = FilesystemTools(Workspace(tmp_path))
    result = await fs.patch_file(
        {
            "path": "src/calc.py",
            "changes": [
                {"old_string": "value = x + 1", "new_string": "value = x"},
                {"old_string": "return value", "new_string": "return value * 2"},
            ],
        }
    )
    assert result.ok
    assert target.read_text(encoding="utf-8") == (
        "def calc(x):\n    value = x\n    return value * 2\n"
    )


@pytest.mark.asyncio
async def test_patch_failure_does_not_write_partial_changes(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    original = "value = x + 1\n"
    target.write_text(original, encoding="utf-8")
    fs = FilesystemTools(Workspace(tmp_path))
    result = await fs.patch_file(
        {
            "path": "calc.py",
            "changes": [
                {"old_string": "x + 1", "new_string": "x"},
                {"old_string": "not present", "new_string": "also absent"},
            ],
        }
    )
    assert not result.ok
    assert target.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
async def test_patch_rejects_path_escape(tmp_path: Path) -> None:
    fs = FilesystemTools(Workspace(tmp_path))
    with pytest.raises(SecurityError):
        await fs.patch_file(
            {"path": "../outside.py", "changes": [{"old_string": "x", "new_string": "y"}]}
        )
