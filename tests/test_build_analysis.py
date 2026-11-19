"""The report of the history experiment: method names, and a page built from made-up numbers."""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_analysis  # noqa: E402


def test_what_a_method_name_says() -> None:
    cases = {
        "srs": ("srs", False, "none", "mean"),
        "bestrand+50-mean": ("bestrand", True, "none", "mean"),
        "tiny-gp-irt": ("tiny", False, "irt", "gp-IRT"),
        "srs-p-irt": ("srs", False, "irt", "p-IRT"),
        "anchors-factor-plug-in": ("anchors", False, "factor", "plug-in"),
        "srs-curve": ("srs", False, "curve", "corrected"),
        "bestrand+50-irt-seed": ("bestrand", True, "irt", "corrected, fitted on seed"),
        "tiny+50-ridge": ("tiny", True, "ridge", "corrected"),
    }
    for name, (selector, extra, predictor, how) in cases.items():
        assert build_analysis.parse_method(name) == {
            "selector": selector,
            "extra": extra,
            "predictor": predictor,
            "how": how,
        }
    # every method of every arm's config is understood
    for arm in build_analysis.ARMS:
        for entry in build_analysis.config_of(REPO, arm)["methods"]:
            what = build_analysis.parse_method(entry["name"])
            assert what["selector"] in build_analysis.SELECTORS, entry["name"]
            assert what["predictor"] in build_analysis.PREDICTORS, entry["name"]


def test_a_page_from_made_up_numbers(tmp_path: Path) -> None:
    out = tmp_path / "page.html"
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts/build_analysis.py"), "--repo", str(REPO), "--demo",
         "--out", str(out)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert "mixed_focus" in done.stdout
    page = out.read_text(encoding="utf-8")
    assert "/*__DATA__*/null" not in page and "MADE-UP NUMBERS" in page
    start = page.index("const DATA = ") + len("const DATA = ")
    data = json.loads(page[start : page.index(";\n", start)].replace("<\\/", "</"))
    assert data["demo"] is True and [arm["key"] for arm in data["arms"]] == list(
        build_analysis.ARMS
    )
    assert {row["task"] for row in data["rows"]} == {"gsm8k", "mmlu_pro"}
    mixed = [row for row in data["rows"] if row["arm"] == "mixed" and row["task"] == "gsm8k"]
    assert len({row["method"] for row in mixed}) == 83
    # the main interval of a method is its first; a plug-in method has none
    srs = [row for row in mixed if row["method"] == "srs" and row["n"] == 30]
    assert [row["interval"] for row in srs] == ["t", "z", "exact", "wilson"]
    assert [row["main"] for row in srs] == [True, False, False, False]
    plug = next(row for row in mixed if row["method"] == "srs-curve-plug-in")
    assert plug["coverage"] is None and plug["main"] is True
    # a method that adds 50 random items is counted with them
    extra = next(row for row in mixed if row["method"] == "bestrand+50-mean" and row["n"] == 30)
    assert extra["n_used"] == 80
