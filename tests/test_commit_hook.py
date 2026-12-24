"""Verify the commit-msg hook strips AI attribution but keeps human co-authors.

Runs git against a throwaway temp repo so it never touches the real project
history. Skipped automatically if git isn't on PATH (CI without git would be
unusual, but this keeps the test honest about its one real dependency).
"""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SRC = REPO_ROOT / ".githooks" / "commit-msg"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )


class TempRepo:
    """A scratch git repo with the project's commit-msg hook installed."""

    def __init__(self, path: Path):
        self.path = path
        _run(path, "init", "-q", "-b", "main")
        _run(path, "config", "user.name", "Test User")
        _run(path, "config", "user.email", "test@example.com")
        hooks_dir = path / "hooks"
        hooks_dir.mkdir()
        hook_dst = hooks_dir / "commit-msg"
        hook_dst.write_bytes(HOOK_SRC.read_bytes())
        hook_dst.chmod(0o755)
        _run(path, "config", "core.hooksPath", "hooks")
        (path / "README.md").write_text("placeholder\n")
        _run(path, "add", "README.md")

    def commit(self, message: str) -> str:
        _run(self.path, "commit", "-q", "-m", message)
        result = _run(self.path, "log", "-1", "--format=%B")
        return result.stdout


@pytest.fixture
def tmp_repo(tmp_path: Path) -> TempRepo:
    return TempRepo(tmp_path)


def test_hook_removes_claude_but_keeps_humans(tmp_repo: TempRepo):
    msg = tmp_repo.commit(
        "add tools\n\n"
        "Co-Authored-By: Claude <noreply@anthropic.com>\n"
        "Co-Authored-By: A Friend <friend@example.com>\n"
    )
    assert "Claude" not in msg
    assert "A Friend" in msg


def test_hook_removes_generated_with_claude_line(tmp_repo: TempRepo):
    msg = tmp_repo.commit("fix bug\n\nGenerated with Claude Code\n")
    assert "Generated with" not in msg
    assert "Claude" not in msg


def test_hook_removes_claude_session_line(tmp_repo: TempRepo):
    msg = tmp_repo.commit("fix bug\n\nClaude-Session: https://example.com/abc\n")
    assert "Claude-Session" not in msg


def test_hook_leaves_plain_message_untouched(tmp_repo: TempRepo):
    msg = tmp_repo.commit("add delivery evidence tool\n")
    assert msg.strip() == "add delivery evidence tool"
