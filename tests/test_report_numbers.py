"""The report's numbers: generated from results/, up to date, and never typed by hand in report/report.tex."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_TEX = REPO_ROOT / "report" / "report.tex"
GENERATED = REPO_ROOT / "report" / "generated"

_spec = importlib.util.spec_from_file_location("make_report_numbers", REPO_ROOT / "scripts/make_report_numbers.py")
mrn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mrn)


def tex_body() -> str:
    """report.tex without its comments."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in MAIN_TEX.read_text().splitlines())


def test_formatting():
    assert mrn.fmt_rate(0.5) == "0.5"
    assert mrn.fmt_rate(1.0) == "1.0"
    assert mrn.fmt_rate(0.65) == "0.65"
    assert mrn.fmt_signed(-0.5) == "$-$0.5"
    assert mrn.fmt_signed(0.0) == "$+$0.0"
    assert mrn.fmt_signed(-0.0) == "$+$0.0"
    assert mrn.fmt_ci(-0.9, -0.1, signed=True) == "[$-$0.9, $-$0.1]"
    assert mrn.fmt_succ(3, 10) == "3/10"
    assert mrn.setting_key(4, 0.0) == "d4" and mrn.setting_key(0, 75.0) == "n75"


def test_generated_files_are_up_to_date():
    out = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/make_report_numbers.py"), "--check"], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr


def test_every_key_used_in_the_report_exists():
    numbers = mrn.collect(REPO_ROOT / "results")
    used = set(re.findall(r"\\R\{([^}]+)\}", tex_body()))
    assert used, "the report uses no generated number"
    assert sorted(used - numbers.keys()) == []


def test_headline_numbers_match_the_csv():
    n = mrn.collect(REPO_ROOT / "results")
    # Delay and compensation on Wall: seeds 1 and 5 pooled (20 episodes).
    assert n["dino-d4-succ"] == "4/20"
    assert n["jepa-d4-succ"] == "2/20"
    assert n["jepa-c4-succ"] == "18/20"
    assert n["jepa-c4-gainci"] == "[$+$0.6, $+$0.95]"
    # Seed 1 alone: the references of the noise rows and of the surprise runs.
    assert n["dino-d0s1-succ"] == "8/10" and n["dino-d4s1-succ"] == "3/10"
    assert n["dino-n75-succ"] == "6/10"
    assert n["pm-c4-succ"] == "9/10"


def test_surprise_rows_compare_with_the_seed1_plain_run():
    table = mrn.render(mrn.collect(REPO_ROOT / "results"))["table_fixes.tex"]
    assert r"DINO-WM & delay 4 & surprise & 3/10 & 1/10" in table


@pytest.mark.parametrize(
    "pattern, what",
    [
        (r"\b\d+/\d+\b", "a success count such as 3/10"),
        (r"\b\d+\.\d{2,}\b", "a number with two or more decimals"),
        (r"\b\d+\.\d+\s*\\%", "a percentage with decimals"),
        (r"\b(?!95\\%)\d+\\%", "a percentage other than the 95% confidence level"),
    ],
)
def test_no_result_number_is_typed_in_main_tex(pattern, what):
    found = re.findall(pattern, tex_body())
    assert not found, f"report.tex types {what} by hand: {found}; use \\R{{key}} from report/generated/numbers.tex"
