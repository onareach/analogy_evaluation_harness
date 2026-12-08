"""The figures of the vetting for corpus v2: judgments by role and judge, the audit, derived tasks, API usage.

    python scripts/report_vetting_v2.py

Reads the vetting work folder (data/exports/training_corpus/vetting/v2) and writes, under
docs/training_corpus/v2/:

    vetting_report.md                  the tables
    vetting_statistics.json            the same figures
    vetting_audit_disagreements.tsv    every audited candidate whose two judgments differ, with both judgments

No source text and no reasons are written; every judgment with its reason stays in the work folder.

The audit compares two judgments of one candidate. Where the two judges are the same model under the same
configuration, their agreement is the repeatability of that judge; where they are different models, it is
agreement between models. The two are reported apart and are never pooled.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from vet_training_corpus import (DISPOSITIONS, DOCS, WORK, api_stats, candidates, cell, judge_name, judgments,
                                 read_jsonl, role)


def kappa(pairs: list) -> float | None:
    """Cohen's kappa of two accept-or-not judgments."""
    n = len(pairs)
    if not n:
        return None
    same = sum(a == b for a, b in pairs) / n
    p1, p2 = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = p1 * p2 + (1 - p1) * (1 - p2)
    return None if chance == 1 else round((same - chance) / (1 - chance), 3)


def kind_of(pair: str) -> str:
    first, second = pair.split(", audited by ")
    return "same-model repeatability" if first == second else "cross-model agreement"


def refinement_kind(e: dict) -> str:
    text = next((t for t in reversed(e["transformations"]) if t.startswith("derived from candidate")), "")
    if "made a recognition task" in text:
        return "completion made a recognition task"
    if "left out" in text:
        return "competing choice left out (E-KAR)"
    return "wrong choices made again without the competing one"


def main() -> None:
    pool = candidates()
    rows = read_jsonl(WORK / "judgments.jsonl")
    first, audit = judgments("first"), judgments("audit")
    stats: dict = {}

    by_role = defaultdict(lambda: defaultdict(Counter))
    for j in rows:
        by_role[role(j["pass"])][j["pass"]][judge_name(j)] += 1
    stats["judgments"] = {"all": len(rows), "by role": {r: sum(sum(c.values()) for c in p.values()) for r, p in by_role.items()},
                          "by role, pass and judge": {r: {p: dict(c) for p, c in sorted(passes.items())}
                                                      for r, passes in sorted(by_role.items())}}
    stats["candidates"] = {"registered": len(pool), "with a production judgment": len(first),
                           "by stage": dict(Counter(e["_stage"] for e in pool.values())),
                           "production judgments adopted from a calibration pass": sum("adopted_from" in j for j in first.values())}

    # Production judgments.
    production = {"by judge": defaultdict(Counter), "by stage": defaultdict(Counter), "by cell and judge": defaultdict(Counter),
                  "by stage and judge": defaultdict(Counter), "defects of candidates not accepted, by source": defaultdict(Counter)}
    for i, j in first.items():
        e, who, d = pool[i], judge_name(j), j["disposition"]
        production["by judge"][who][d] += 1
        production["by stage"][e["_stage"]][d] += 1
        production["by stage and judge"][f"{e['_stage']} | {who}"][d] += 1
        production["by cell and judge"][f"{cell(e)} | {who}"][d] += 1
        if d != "ACCEPT":
            for x in j["defects"]:
                production["defects of candidates not accepted, by source"][e["source"]][x] += 1
    stats["production"] = {k: {kk: dict(vv) for kk, vv in sorted(v.items())} for k, v in production.items()}

    # Derived tasks.
    derived = defaultdict(Counter)
    for i, e in pool.items():
        if e["_stage"] == "refined":
            key = f"{e['source']} | {refinement_kind(e)}"
            derived[key]["made"] += 1
            if i in first:
                derived[key][first[i]["disposition"]] += 1
    stats["derived tasks"] = {k: dict(v) for k, v in sorted(derived.items())}

    # The audit.
    sample = read_jsonl(WORK / "audit_sample.jsonl")
    strata = defaultdict(Counter)
    for i, j in first.items():
        strata[f"{cell(pool[i])} | {judge_name(j)}"]["candidates"] += 1
    for r in sample:
        strata[r["cell"]]["drawn"] += 1
        strata[r["cell"]]["judged"] += r["id"] in audit
    pairs, by_source, listed = defaultdict(list), defaultdict(lambda: defaultdict(list)), []
    for i, a in audit.items():
        j, e = first[i], pool[i]
        pair = f"{judge_name(j)}, audited by {judge_name(a)}"
        pairs[pair].append((j["disposition"], a["disposition"]))
        by_source[pair][e["source"]].append((j["disposition"], a["disposition"]))
        if j["disposition"] != a["disposition"]:
            if j["disposition"] == "ACCEPT":
                outcome = "left out: accepted, then not accepted by the second judge"
            elif a["disposition"] == "ACCEPT":
                outcome = "stays out: not accepted by the production judgment; the second judgment does not admit it"
            else:
                outcome = "stays out: accepted by neither"
            listed.append((i, e["_stage"], cell(e), judge_name(j), j["disposition"], ",".join(j["defects"]),
                           judge_name(a), a["disposition"], ",".join(a["defects"]), kind_of(pair), outcome))

    def summary(ps: list) -> dict:
        table = Counter(f"{a} then {b}" for a, b in ps)
        binary = [(a == "ACCEPT", b == "ACCEPT") for a, b in ps]
        accepted = [b for a, b in binary if a]
        declined = [b for a, b in binary if not a]
        return {"audited": len(ps), "same disposition": sum(a == b for a, b in ps),
                "same accept-or-not": sum(a == b for a, b in binary), "kappa of accept-or-not": kappa(binary),
                "accepted by the production judgment": len(accepted),
                "of those, not accepted by the second judge (left out)": len(accepted) - sum(accepted),
                "not accepted by the production judgment": len(declined),
                "of those, accepted by the second judge (they stay out)": sum(declined),
                "production judgment then audit judgment": dict(sorted(table.items()))}

    stats["audit"] = {
        "sample": {"drawn": len(sample), "judged": len(audit), "strata": len(strata),
                   "by stratum": {k: dict(v) for k, v in sorted(strata.items())}},
        "by pair of judges": {pair: {"kind": kind_of(pair), **summary(ps),
                                     "by source": {s: summary(v) for s, v in sorted(by_source[pair].items())}}
                              for pair, ps in sorted(pairs.items())},
        "disagreements": len(listed),
        "disagreements by outcome": dict(Counter(row[-1] for row in listed)),
        "defects named by the second judge for accepted candidates it did not accept": dict(Counter(
            x for i, a in audit.items() if first[i]["disposition"] == "ACCEPT" and a["disposition"] != "ACCEPT"
            for x in a["defects"]).most_common()),
    }
    stats["api"] = {"production (pass first)": api_stats(("first",)), "audit": api_stats(("audit",)),
                    "production and audit": api_stats(("first", "audit"))}

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "vetting_statistics.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with (DOCS / "vetting_audit_disagreements.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("example_id\tstage\tcell\tproduction_judge\tproduction_disposition\tproduction_defects\taudit_judge\t"
                     "audit_disposition\taudit_defects\tkind\toutcome\n")
        for row in sorted(listed):
            handle.write("\t".join(row) + "\n")

    def dispositions(c: dict) -> str:
        n = sum(c.get(d, 0) for d in DISPOSITIONS)
        return f"{n} | {c.get('ACCEPT', 0)} | {c.get('QUESTIONABLE', 0)} | {c.get('REJECT', 0)} | {100 * c.get('ACCEPT', 0) / n:.1f} %"

    out = ["# Vetting for corpus v2: figures", "",
           "Written by `scripts/report_vetting_v2.py` from the vetting work folder. The same figures are in "
           "`vetting_statistics.json`. All judgments were made by AI judges; none was checked by a person.", "",
           "## Judgments by role", "",
           "| Role | Pass | Judge | Judgments |", "|---|---|---|---|"]
    for r, passes in stats["judgments"]["by role, pass and judge"].items():
        for p, c in passes.items():
            for who, n in sorted(c.items()):
                out.append(f"| {r} | `{p}` | {who} | {n} |")
    c = stats["candidates"]
    out += ["", f"{stats['judgments']['all']} judgments in all. {c['registered']} candidates are registered and "
            f"{c['with a production judgment']} have a production judgment, of which "
            f"{c['production judgments adopted from a calibration pass']} were adopted from the calibration pass made under "
            "exactly the production configuration.", "",
            "## Production judgments", "", "### By judge", "",
            "| Judge | Assessed | Accepted | Questionable | Rejected | Accepted % |", "|---|---|---|---|---|---|"]
    out += [f"| {k} | {dispositions(v)} |" for k, v in stats["production"]["by judge"].items()]
    out += ["", "### By stage and judge", "", "| Stage | Judge | Assessed | Accepted | Questionable | Rejected | Accepted % |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {k} | {dispositions(v)} |" for k, v in stats["production"]["by stage and judge"].items()]
    out += ["", "### By source, form, task and judge", "",
            "| Source | Form | Task | Judge | Assessed | Accepted | Questionable | Rejected | Accepted % |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {k} | {dispositions(v)} |" for k, v in stats["production"]["by cell and judge"].items()]
    out += ["", "### Defects named for candidates that were not accepted", "", "| Source | Defects (a candidate may have several) |", "|---|---|"]
    out += [f"| {k} | {', '.join(f'{x} {n}' for x, n in sorted(v.items(), key=lambda t: -t[1]))} |"
            for k, v in stats["production"]["defects of candidates not accepted, by source"].items()]
    out += ["", "## Derived tasks", "", "| Source and kind | Made | Accepted | Questionable | Rejected |", "|---|---|---|---|---|"]
    out += [f"| {k} | {v['made']} | {v.get('ACCEPT', 0)} | {v.get('QUESTIONABLE', 0)} | {v.get('REJECT', 0)} |"
            for k, v in stats["derived tasks"].items()]
    a = stats["audit"]
    out += ["", "## The audit", "",
            f"{a['sample']['drawn']} candidates were drawn in {a['sample']['strata']} strata (source, form, task and production "
            f"judge), a tenth of each; {a['sample']['judged']} have a second judgment. The second judge was given the prompt and "
            "the examples and nothing of the first judgment.", ""]
    for pair, s in a["by pair of judges"].items():
        out += [f"### {s['kind'].capitalize()}: {pair}", "",
                "| | Audited | Same disposition | Same accept-or-not | Kappa | Accepted by the first | Of those, not by the second | "
                "Not accepted by the first | Of those, accepted by the second |", "|---|---|---|---|---|---|---|---|---|"]
        for name, t in [("All", s)] + list(s["by source"].items()):
            out.append(f"| {name} | {t['audited']} | {t['same disposition']} | {t['same accept-or-not']} "
                       f"({100 * t['same accept-or-not'] / t['audited']:.1f} %) | {t['kappa of accept-or-not']} | "
                       f"{t['accepted by the production judgment']} | {t['of those, not accepted by the second judge (left out)']} | "
                       f"{t['not accepted by the production judgment']} | {t['of those, accepted by the second judge (they stay out)']} |")
        out += ["", "Production judgment then audit judgment: " + "; ".join(
            f"{k} {v}" for k, v in s["production judgment then audit judgment"].items()) + ".", ""]
    out += [f"Candidates whose two judgments differ: {a['disagreements']}, listed in `vetting_audit_disagreements.tsv`.", "",
            "| Outcome | Candidates |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in sorted(a["disagreements by outcome"].items())]
    out += ["", "Defects the second judge named for accepted candidates it did not accept: " + ", ".join(
        f"{k} {v}" for k, v in a["defects named by the second judge for accepted candidates it did not accept"].items()) + ".", "",
        "### Strata", "", "| Source | Form | Task | Production judge | Candidates | Drawn | Judged |", "|---|---|---|---|---|---|---|"]
    out += [f"| {k} | {v['candidates']} | {v.get('drawn', 0)} | {v.get('judged', 0)} |" for k, v in a["sample"]["by stratum"].items()]
    out += ["", "## API usage", "",
            "| | Requests | Failed or retried | Examples | Input tokens | Of which cached | Visible output | Reasoning | Cost | "
            "Examples a minute | Elapsed minutes |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, u in stats["api"].items():
        if u:
            out.append(f"| {name} | {u['requests']} | {u['failed_or_retried']} | {u['examples']} | {u['input_tokens']:,} | "
                       f"{u['cached_input_tokens']:,} | {u['visible_output_tokens']:,} | {u['reasoning_tokens']:,} | "
                       f"${u['cost_usd']:.4f} | {u['examples_per_minute']} | {u['elapsed_minutes']} |")
    (DOCS / "vetting_report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"written: {DOCS / 'vetting_report.md'}; {len(listed)} audit disagreements listed")


if __name__ == "__main__":
    main()
