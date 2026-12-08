"""The seven Tier 1 benchmarks and the controls still load exactly the questions
that the recorded Condition A and B results were scored on.

    AEH_ROOT=/path/with/data python -m unittest tests.test_tier1_unchanged -v

For every record in results/A/large.jsonl and results/B/B_slog.jsonl (git-ignored
copies of the study runs), the loader must return an item with the same id,
benchmark, category, kind, number of options and answer index, and the two
result files must agree with each other on run settings.  Skipped when the
result files are not on this machine.  Also checks that the frozen eval settings
in config.yaml are the ones those runs recorded.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from aeh import CONFIG_PATH, RESULTS_DIR
from aeh.datasets import CONTROL, TIER1, load

A_FILE = RESULTS_DIR / "A" / "large.jsonl"
B_FILE = RESULTS_DIR / "B" / "B_slog.jsonl"


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _eval_config() -> dict:
    """The eval: section of config.yaml.  PyYAML where available (the instance);
    otherwise a minimal reader for the flat `key: value` lines of that section,
    enough for the Mac, which has no third-party packages."""
    text = CONFIG_PATH.read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)["eval"]
    except ModuleNotFoundError:
        pass
    out, inside = {}, False
    for line in text.splitlines():
        if line.startswith("eval:"):
            inside = True
            continue
        if inside and line and not line.startswith(" "):
            break
        if inside and line.startswith("  ") and not line.startswith("    ") and ":" in line and not line.strip().startswith("#"):
            key, _, val = line.strip().partition(":")
            val = val.split("#")[0].strip().strip("'\"")
            if val.startswith("["):
                out[key] = [v.strip() for v in val.strip("[]").split(",")]
            elif val.isdigit():
                out[key] = int(val)
            elif val:
                out[key] = val
    return out


@unittest.skipUnless(A_FILE.is_file(), f"{A_FILE} not present")
class Tier1UnchangedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = _rows(A_FILE)
        cls.b = _rows(B_FILE) if B_FILE.is_file() else []
        cls.items, cls.loaded = {}, []
        for name in TIER1 + CONTROL:
            split = "test" if name in TIER1 else "validation"
            try:
                items = load(name, split)
            except ModuleNotFoundError as e:      # copa needs pyarrow (instance only)
                print(f"\n{name}: not loadable here ({e.name} missing); skipped")
                continue
            cls.loaded.append(name)
            for it in items:
                cls.items[it.id] = it

    def test_every_recorded_question_still_loads_identically(self):
        for r in self.a + self.b:
            if r["benchmark"] not in self.loaded:
                continue
            it = self.items.get(r["id"])
            self.assertIsNotNone(it, r["id"])
            self.assertEqual(it.benchmark, r["benchmark"], r["id"])
            self.assertEqual(it.category, r["category"], r["id"])
            self.assertEqual(it.kind, r["kind"], r["id"])
            self.assertEqual(it.n_options, r["n_options"], r["id"])
            self.assertEqual(it.answer, r["answer"], r["id"])

    def test_recorded_counts_are_complete(self):
        """Every loaded Tier 1 / control question appears in the A file once."""
        ids = [r["id"] for r in self.a if r["benchmark"] in self.loaded]
        self.assertGreaterEqual(len(self.loaded), len(TIER1))
        self.assertEqual(len(ids), len(set(ids)), "duplicate ids in A results")
        self.assertEqual(set(ids), set(self.items))

    def test_runs_used_the_frozen_settings(self):
        ev = _eval_config()
        self.assertTrue(ev.get("frozen"))
        for rows in (self.a, self.b):
            if not rows:
                continue
            run = rows[0]["run"]
            self.assertEqual(run["template"], ev["template"])
            self.assertEqual(run["shots"], ev["shots"])
            self.assertEqual(run["demo_draws"], ev["demo_draws"])
            self.assertEqual(run["seed"], ev["seed"])
            self.assertEqual(sorted(run["methods"]), sorted(ev["methods"]))
            self.assertTrue(all(rows[0]["run"][k] == r["run"][k] for r in rows
                                for k in ("template", "shots", "demo_draws", "seed", "model_revision")))


if __name__ == "__main__":
    unittest.main()
