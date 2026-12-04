"""Checks on the README block writer, and on the rule that README prose has no typed results."""

import re

import pytest

from src.common import README_PATH, write_readme_block


def test_block_writer_replaces_only_between_markers(tmp_path):
    path = tmp_path / "README.md"
    path.write_text("intro\n<!-- X:START -->\nold\n<!-- X:END -->\noutro\n", encoding="utf-8")
    write_readme_block("X", "new line 1\nnew line 2", path=path)
    assert path.read_text(encoding="utf-8") == (
        "intro\n<!-- X:START -->\nnew line 1\nnew line 2\n<!-- X:END -->\noutro\n")


def test_block_writer_gives_the_same_file_when_run_twice(tmp_path):
    path = tmp_path / "README.md"
    path.write_text("<!-- X:START -->\n<!-- X:END -->\n", encoding="utf-8")
    write_readme_block("X", "value 1", path=path)
    once = path.read_text(encoding="utf-8")
    write_readme_block("X", "value 1", path=path)
    assert path.read_text(encoding="utf-8") == once


def test_block_writer_refuses_missing_markers(tmp_path):
    path = tmp_path / "README.md"
    path.write_text("no markers here\n", encoding="utf-8")
    with pytest.raises(ValueError):
        write_readme_block("X", "value", path=path)


# Numbers that may appear in hand-written README prose: names, versions and the
# definition of xG. None of them is a result.
ALLOWED_IN_PROSE = ["2015/16", "Ligue 1", "3.11", "M4", "θ = 0", "CC BY-SA 4.0"]


def test_readme_prose_has_no_typed_numbers():
    text = README_PATH.read_text(encoding="utf-8")
    text = re.sub(r"<!-- (\w+):START -->.*?<!-- \1:END -->", "", text, flags=re.S)  # generated blocks
    text = re.sub(r"```.*?```", "", text, flags=re.S)                                # code: commands, model spec
    text = re.sub(r"\]\([^)]*\)", "]", text)                                         # link targets
    text = re.sub(r"(?m)^\s*\d+\. ", "", text)                                       # list numbering
    for allowed in ALLOWED_IN_PROSE:
        text = text.replace(allowed, "")
    assert re.findall(r"[^\n]*\d[^\n]*", text) == []
