"""The command line is the shortest path to trying the library; it must not break silently."""
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ruaccent.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = os.environ.get("RUACCENT_WEIGHTS") or os.environ.get("RUACCENT_TEST_V2_WORKDIR")
needs_weights = pytest.mark.skipif(not WEIGHTS, reason="set RUACCENT_TEST_V2_WORKDIR=<dir> (or RUACCENT_WEIGHTS)")


def run(*args, stdin=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-m", "ruaccent", "--workdir", WEIGHTS or "", *args],
                          capture_output=True, text=True, input=stdin, env=env, timeout=300)


def test_help_works_without_weights():
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-m", "ruaccent", "--help"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "--analyze" in r.stdout


def test_empty_stdin_exits_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("   \n"))
    assert main([]) == 0
    assert capsys.readouterr().out == ""


@needs_weights
def test_inprocess_cli_modes(monkeypatch, capsys):
    assert main(["--workdir", WEIGHTS, "На воротах висел замок."]) == 0
    assert capsys.readouterr().out.strip() == "На вор+отах вис+ел зам+ок."

    monkeypatch.setattr(sys, "stdin", io.StringIO("Все елки зеленые."))
    assert main(["--workdir", WEIGHTS, "--yo"]) == 0
    assert capsys.readouterr().out.strip() == "Все ёлки зелёные."

    assert main(["--workdir", WEIGHTS, "--analyze", "Висел замок."]) == 0
    recs = json.loads(capsys.readouterr().out)
    homo = [x for x in recs if x["source"] == "homograph"]
    assert homo and homo[0]["out"] == "зам+ок"
    assert 0.0 <= homo[0]["prob"] <= 1.0 and len(homo[0]["cands"]) == len(homo[0]["probs"])


@needs_weights
def test_subprocess_text_argument():
    r = run("На воротах висел замок.")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "На вор+отах вис+ел зам+ок."
