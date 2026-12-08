"""Download the AEH benchmark sources, verify them, and write a provenance manifest.

Run from the code folder with the project environment active:
    python scripts/download_data.py
Paths default to $AEH_ROOT/data/raw, where AEH_ROOT defaults to ~/aeh. Set the
variable to relocate the whole project (e.g. a Google Drive folder on Colab),
or pass --root to override just this script.

Optional flags:
    --force              re-download files even if they already exist
    --only relbert,arn   process only the named sources (for retrying one)

The script is idempotent: a second run with the same manifest present re-pins
every Hugging Face source to the commit hash recorded on the first run, so the
files cannot change silently. Exit code 0 means every file is present and every
row count matches the published figures; anything else exits 1.
"""

# Store type hints as strings instead of evaluating them, so that newer hint
# syntax such as "str | None" (Python 3.10+) does not break on older Pythons.
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

# --------------------------------------------------------------------------- #
# 1. What to download                                                          #
# --------------------------------------------------------------------------- #

# Each source is a Hugging Face dataset repository ("hf"), a plain web download
# ("url"), or a zip archive from which named members are extracted ("url_zip").
# "patterns" limits an hf download to the listed files.
SOURCES = {
    "relbert": {
        "kind": "hf",
        "repo_id": "relbert/analogy_questions",
        "patterns": [f"dataset/{name}/*.jsonl"
                     for name in ("sat", "u2", "u4", "google", "bats", "scan")] + ["README.md"],
        "citation": "Ushio, Espinosa-Anke, Schockaert & Camacho-Collados 2021, ACL",
        "license": "CC-BY-NC-4.0 (per README)",
    },
    "analobench": {
        "kind": "hf",
        "repo_id": "jhu-clsp/AnaloBench",
        "patterns": ["AnaloBench-T1-Subset-S1.csv", "AnaloBench-T1-Full-S1.csv", "README.md"],
        "citation": "Ye et al. 2024, EMNLP",
        "license": "see README.md",
    },
    "ekar": {
        "kind": "hf",
        "repo_id": "jiangjiechen/ekar_english",
        "patterns": ["validation.json", "test.json", "README.md"],
        "citation": "Chen et al. 2022, ACL Findings",
        "license": "see README.md",
    },
    "arn": {
        "kind": "url",
        "url": ("https://zenodo.org/records/11044026/files/"
                "Analogical%20Reasoning%20on%20Narratives%20(ARN)%20dataset.xlsx"
                "%20-%20Sheet1.csv?download=1"),
        "filename": "arn.csv",
        "zenodo_record": 11044026,
        "citation": "Sourati, Ilievski, Sommerauer & Jiang 2024, TACL",
        "license": "see Zenodo record page",
    },
    # Non-analogy sets (decided 2026-11-12, see docs/aeh_work_plan.md step 14a).
    # PIQA is the control: same physical/functional knowledge analogies need,
    # no pair-to-pair mapping.  COPA is a secondary diagnostic (cause/effect is
    # itself a relation).  Only the validation splits carry public labels.
    "piqa": {
        "kind": "url_zip",
        "url": "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip",
        "members": ["dev.jsonl", "dev-labels.lst"],     # matched by basename inside the zip
        "citation": "Bisk, Zellers, Le Bras, Gao & Choi 2020, AAAI",
        "license": "see https://yonatanbisk.com/piqa/ (AFL-3.0 per the HF dataset card)",
        "role": "non-analogy control",
    },
    "copa": {
        "kind": "hf",
        "repo_id": "aps/super_glue",
        "patterns": ["copa/validation-00000-of-00001.parquet", "README.md"],
        "citation": "Roemmele, Bejan & Gordon 2011 (COPA); SuperGLUE packaging, Wang et al. 2019",
        "license": "BSD 2-Clause (COPA, per SuperGLUE)",
        "role": "secondary diagnostic (not a control)",
    },
    # Training data for condition B (Phase 4): SLOG (Li, Weissenhorn, Kim &
    # Koller 2023), the structural-generalization extension of COGS.  Files are
    # fetched from GitHub at a pinned commit, so the raw URL cannot change
    # silently; sha256 values below were taken during the lexical-exposure
    # investigation of 2026-11-14 (docs/lexical_exposure/summary.json).
    # The generalization set is a password-protected zip (password "SLOG",
    # given in the repository README); aeh/slog.py reads it in place.
    "slog": {
        "kind": "github",
        "repo": "bingzhilee/SLOG",
        "commit": "1c55df85006d58b842520c79dcb8e1b43df2836f",
        "files": ["data/cogs_LF/train.tsv", "data/cogs_LF/dev.tsv", "data/cogs_LF/test.tsv",
                  "data/generalization_sets.zip", "README.md"],
        "citation": "Li, Weissenhorn, Kim & Koller 2023, EMNLP (SLOG); Kim & Linzen 2020, EMNLP (COGS)",
        "license": "see README.md in the repository",
        "role": "training data, condition B (semantic parsing); never used for analogy evaluation",
    },
    # SCAN provenance sidecars (Tier 2 prototype, 2026-11-16; docs/scan/).  The
    # questions themselves are relbert's dataset/scan/*.jsonl above.  These two
    # sources let aeh/scan.py recover what relbert's flat conversion dropped:
    # the 45 relation mappings it was built from (relbert's intermediate
    # dataset) and the original 65 source->target domain mappings with their
    # science/metaphor labels (the SCAN authors' CSV).
    "scan_original": {
        "kind": "github",
        "repo": "taczin/SCAN_analogies",
        "commit": "91cb1ef118178be2710e09d16d381ea8b1d1fab4",
        "files": ["data/SCAN_dataset.csv", "LICENSE", "README.md"],
        "citation": "Czinczoll, Yannakoudakis, Mishra & Shutova 2022, Findings of EMNLP (SCAN)",
        "license": "MIT (LICENSE file in the repository)",
        "role": "provenance for the scan benchmark: original domain mappings and analogy_type labels",
    },
    "scan_mappings": {
        "kind": "hf",
        "repo_id": "relbert/scientific_and_creative_analogy",
        "patterns": ["data.jsonl", "README.md"],
        "citation": "Ushio et al. (relbert) packaging of Czinczoll et al. 2022",
        "license": "other (dataset card); underlying data MIT",
        "role": "provenance for the scan benchmark: the 45 term lists relbert's scan questions enumerate",
    },
}

# Expected SHA-256 of files whose content is pinned (a mismatch fails verification).
EXPECTED_SHA256 = {
    "slog": {
        "data/cogs_LF/train.tsv": "4cd17fc70cad89bd93304bb46bf5feae10c429680783b35c0bf57bd4d4d50c04",
        "data/cogs_LF/dev.tsv": "177128c3f64be56732a102db119139bbec33a771c485a525ea0f9f4e45926a5c",
        "data/cogs_LF/test.tsv": "b880e0b534f0b050ec43a8d7ede3e3113311561451806f6b72063f4561d3872f",
        "data/generalization_sets.zip": "99a13618b033b9f5721107f4c163d035d92a2fee340b217a5a1f6abc63842647",
    },
    "scan_original": {
        "data/SCAN_dataset.csv": "64fad80964c3584ad51930c70f031ede97938fa6dd716a42745ea8faa74d3c25",
        "LICENSE": "e8761e80aa178c63b52e3ef81f191695500ba7ca28d1039492c073671121dc02",
    },
}

# Expected row counts. A single integer means exact; a (low, high) pair means
# "anywhere in this range". Paths are relative to each source's folder.
EXPECTED = {
    "relbert": {
        "dataset/sat/test.jsonl": 337,    "dataset/sat/valid.jsonl": 37,
        "dataset/u2/test.jsonl": 228,     "dataset/u2/valid.jsonl": 24,
        "dataset/u4/test.jsonl": 432,     "dataset/u4/valid.jsonl": 48,
        "dataset/google/test.jsonl": 500, "dataset/google/valid.jsonl": 50,
        "dataset/bats/test.jsonl": 1799,  "dataset/bats/valid.jsonl": 199,
        "dataset/scan/test.jsonl": 1616,  "dataset/scan/valid.jsonl": 178,
    },
    "analobench": {
        "AnaloBench-T1-Subset-S1.csv": 340,
        "AnaloBench-T1-Full-S1.csv": 2460,
    },
    "ekar": {
        "test.json": 262,
        "validation.json": (118, 119),
    },
    "arn": {
        "arn.csv": 1095,
    },
    "piqa": {
        "dev.jsonl": 1838,
        "dev-labels.lst": 1838,
    },
    "copa": {
        "copa/validation-00000-of-00001.parquet": 100,
    },
    # SLOG paper, Section 3.4: 32,755 training examples, 4,046 validation and
    # 4,046 in-distribution test; generalization set 17 cases x 1,000 = 17,000
    # (counted inside the zip).  None means "present, no row count".
    "slog": {
        "data/cogs_LF/train.tsv": 32755,
        "data/cogs_LF/dev.tsv": 4046,
        "data/cogs_LF/test.tsv": 4046,
        "data/generalization_sets.zip": 17000,
        "README.md": None,
    },
    # SCAN paper, Section 3: 449 analogies in 65 mappings; the released CSV has
    # 451 rows (one per word pair, excluding the domain-name pair).  relbert's
    # intermediate file groups them by target domain into 45 term lists.
    "scan_original": {
        "data/SCAN_dataset.csv": 451,
        "LICENSE": None,
        "README.md": None,
    },
    "scan_mappings": {
        "data.jsonl": 45,
        "README.md": None,
    },
}

# Discrepancies between the released files and the published descriptions,
# verified on first download (2026-11-10). Written into the manifest.
NOTES = {
    "analobench": "README says 24.4k rows for T1-Full-S1; the file has 2,460 rows "
                  "(Index 0-2459, 340 distinct source sentences). HF viewer agrees.",
    "arn": "Paper reports 1,096 items; released CSV has 1,095 (ids 1-1096, id 753 absent). "
           "Cells far/low 294, near/low 294, far/high 254, near/high 253.",
}

# CSV cells in AnaloBench and ARN contain line breaks; raise the field limit
# so the csv module never refuses a long cell.
csv.field_size_limit(10_000_000)

# All AEH scripts resolve their paths from one environment variable so the
# whole project can be relocated (e.g. to Google Drive on Colab) by setting it.
AEH_ROOT = Path(os.environ.get("AEH_ROOT", "~/aeh")).expanduser()
DEFAULT_RAW = AEH_ROOT / "data" / "raw"

# --------------------------------------------------------------------------- #
# 2. Small helpers                                                             #
# --------------------------------------------------------------------------- #

def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks so large files do not fill memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_records(path: Path) -> list:
    """Load a .json file that is either one JSON array or JSON Lines."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """Return (header, rows) using the csv module, which understands quoted
    cells containing newlines. Blank trailing rows are dropped."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        rows = [row for row in reader if any(cell.strip() for cell in row)]
    return header, rows


def count_rows(path: Path) -> int:
    """Number of records in a data file, dispatching on its suffix."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    if suffix == ".csv":
        return len(read_csv_rows(path)[1])
    if suffix == ".json":
        return len(load_json_records(path))
    if suffix == ".lst":                       # one label per line (PIQA)
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    if suffix == ".parquet":                   # SuperGLUE packaging of COPA
        import pyarrow.parquet as pq           # installed with `datasets`
        return pq.read_metadata(path).num_rows
    if suffix == ".tsv":                       # SLOG / COGS: no header, one record per line
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    if suffix == ".zip":                       # SLOG generalization set: rows of gen_cogsLF.tsv inside
        import zipfile
        with zipfile.ZipFile(path) as archive:
            member = next(i for i in archive.infolist() if i.filename.endswith("gen_cogsLF.tsv"))
            with archive.open(member, pwd=b"SLOG") as handle:
                return sum(1 for line in handle if line.strip())
    if suffix in (".md", ""):                  # README / LICENSE: presence only
        return None
    raise ValueError(f"Do not know how to count rows in {path}")


def matches(found, expected) -> bool:
    if expected is None:                       # presence only
        return True
    if found is None:
        return False
    if isinstance(expected, tuple):
        low, high = expected
        return low <= found <= high
    return found == expected


# ----------------------------------------------------------------------------- #
# 3. The two download mechanisms and a file summary helper function they share. #
# ----------------------------------------------------------------------------- #

def fetch_hf(name: str, spec: dict, root: Path, pinned: str | None, force: bool) -> dict:
    """Download selected files from a Hugging Face dataset repo into root/name."""
    dest = root / name
    expected_files = list(EXPECTED[name])
    if not force and all((dest / f).is_file() for f in expected_files) and pinned:
        print(f"[{name}] files present, pinned to {pinned[:12]}; skipping download")
        revision = pinned
    else:
        # Use the pinned commit if we have one; otherwise ask the API for the
        # current one so that this run becomes the pin for all future runs.
        revision = pinned or HfApi().dataset_info(spec["repo_id"]).sha
        print(f"[{name}] downloading {spec['repo_id']} @ {revision[:12]} -> {dest}")
        snapshot_download(
            repo_id=spec["repo_id"],
            repo_type="dataset",
            revision=revision,
            local_dir=str(dest),
            allow_patterns=spec["patterns"],
        )
    return {
        "kind": "huggingface",
        "repo_id": spec["repo_id"],
        "revision": revision,
        "url": f"https://huggingface.co/datasets/{spec['repo_id']}/tree/{revision}",
        "citation": spec["citation"],
        "license": spec["license"],
        "files": describe_files(dest, expected_files),
    }


def fetch_url(name: str, spec: dict, root: Path, force: bool) -> dict:
    """Download one file from a fixed URL into root/name/filename."""
    dest_dir = root / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec["filename"]
    if dest.is_file() and not force:
        print(f"[{name}] {dest.name} present; skipping download")
    else:
        print(f"[{name}] downloading {spec['url'][:70]}... -> {dest}")
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "aeh-download/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            dest.write_bytes(response.read())
    return {
        "kind": "url",
        "url": spec["url"],
        "zenodo_record": spec.get("zenodo_record"),
        "citation": spec["citation"],
        "license": spec["license"],
        "files": describe_files(dest_dir, [spec["filename"]]),
    }


def fetch_url_zip(name: str, spec: dict, root: Path, force: bool) -> dict:
    """Download a zip archive from a fixed URL and extract the listed members
    (matched by basename, so the archive's internal folder name does not matter)
    into root/name.  The archive itself is not kept."""
    import io
    import zipfile
    dest_dir = root / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted = list(spec["members"])
    if all((dest_dir / m).is_file() for m in wanted) and not force:
        print(f"[{name}] {', '.join(wanted)} present; skipping download")
    else:
        print(f"[{name}] downloading {spec['url'][:70]}... -> {dest_dir}")
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "aeh-download/1.0"})
        with urllib.request.urlopen(request, timeout=300) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        by_base = {Path(info.filename).name: info for info in archive.infolist() if not info.is_dir()}
        for member in wanted:
            if member not in by_base:
                raise FileNotFoundError(f"{member} not in archive; it has {sorted(by_base)}")
            (dest_dir / member).write_bytes(archive.read(by_base[member]))
    return {
        "kind": "url_zip",
        "url": spec["url"],
        "citation": spec["citation"],
        "license": spec["license"],
        "role": spec.get("role"),
        "files": describe_files(dest_dir, wanted),
    }


def fetch_github(name: str, spec: dict, root: Path, force: bool) -> dict:
    """Download the listed files of a GitHub repository at one pinned commit into
    root/name/<same relative path>.  raw.githubusercontent.com serves a file at a
    commit hash immutably, so the pin is the provenance; the sha256 in
    EXPECTED_SHA256 is checked afterwards in main()."""
    dest_dir = root / name
    files = list(spec["files"])
    for rel in files:
        dest = dest_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and not force:
            print(f"[{name}] {rel} present; skipping download")
            continue
        url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/{rel}"
        print(f"[{name}] downloading {url[:90]}... -> {dest}")
        request = urllib.request.Request(url, headers={"User-Agent": "aeh-download/1.0"})
        with urllib.request.urlopen(request, timeout=300) as response:
            dest.write_bytes(response.read())
    return {
        "kind": "github",
        "repo": spec["repo"],
        "revision": spec["commit"],
        "url": f"https://github.com/{spec['repo']}/tree/{spec['commit']}",
        "citation": spec["citation"],
        "license": spec["license"],
        "files": describe_files(dest_dir, files),
    }


def describe_files(folder: Path, relative_paths: list[str]) -> dict:
    """Size, checksum, and row count for each expected file that exists."""
    out = {}
    for rel in relative_paths:
        path = folder / rel
        if path.is_file():
            out[rel] = {"bytes": path.stat().st_size,
                        "sha256": sha256_of(path),
                        "rows": count_rows(path)}
        else:
            out[rel] = {"missing": True}
    return out


# --------------------------------------------------------------------------- #
# 4. Content checks that decide later design questions                         #
# --------------------------------------------------------------------------- #

def check_ekar_labels(root: Path) -> dict:
    """E-KAR's test split is described as 'blinded'. Do its rows carry answers?"""
    records = load_json_records(root / "ekar" / "test.json")
    labelled = sum(1 for r in records if str(r.get("answerKey", "")).strip())
    present = labelled == len(records)
    print(f"[ekar] test rows with an answerKey: {labelled}/{len(records)}"
          + ("" if present else "  <-- use the validation split as the reported set"))
    return {"test_labels_present": present, "test_rows_labelled": labelled}


def check_arn_balance(root: Path) -> dict:
    """Confirm ARN parsed correctly and record the subgroup sizes."""
    header, rows = read_csv_rows(root / "arn" / "arn.csv")
    col = {name: i for i, name in enumerate(header)}   # header names already stripped
    answers, cells = {}, {}
    for row in rows:
        answers[row[col["correct_answer"]].strip()] = answers.get(row[col["correct_answer"]].strip(), 0) + 1
        key = f"{row[col['analogy_level']]}/{row[col['distractor_similarity']]}"
        cells[key] = cells.get(key, 0) + 1
    print(f"[arn] correct_answer counts: {answers}")
    print(f"[arn] level/distractor cells: {cells}")
    if set(answers) - {"1", "2"}:
        raise ValueError(f"ARN correct_answer has unexpected values: {set(answers)}")
    return {"correct_answer_counts": answers, "cells": cells}


# --------------------------------------------------------------------------- #
# 5. Main                                                                      #
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_RAW,
                    help=f"raw-data folder (default: $AEH_ROOT/data/raw = {DEFAULT_RAW})")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument("--only", default="", help="comma-separated source names")
    args = parser.parse_args()

    root = args.root.expanduser()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "MANIFEST.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"sources": {}}
    wanted = [s.strip() for s in args.only.split(",") if s.strip()] or list(SOURCES)

    manifest = {"created": datetime.now().astimezone().isoformat(timespec="seconds"),
                "root": str(root),
                "sources": dict(old["sources"])}   # keep entries for sources not processed now

    for name in wanted:
        spec = SOURCES[name]
        if spec["kind"] == "hf":
            pinned = old["sources"].get(name, {}).get("revision")
            manifest["sources"][name] = fetch_hf(name, spec, root, pinned, args.force)
        elif spec["kind"] == "url_zip":
            manifest["sources"][name] = fetch_url_zip(name, spec, root, args.force)
        elif spec["kind"] == "github":
            manifest["sources"][name] = fetch_github(name, spec, root, args.force)
        else:
            manifest["sources"][name] = fetch_url(name, spec, root, args.force)
        if spec.get("role"):
            manifest["sources"][name]["role"] = spec["role"]
        if name in NOTES:
            manifest["sources"][name]["notes"] = NOTES[name]

    # Verification table.
    failures = []
    print(f"\n{'file':48} {'expected':>14} {'found':>8}  status")
    for name in wanted:
        for rel, expected in EXPECTED[name].items():
            info = manifest["sources"][name]["files"].get(rel, {})
            found = info.get("rows")
            exp_text = f"{expected[0]}-{expected[1]}" if isinstance(expected, tuple) else str(expected)
            ok = (not info.get("missing")) and matches(found, expected)
            print(f"{name + '/' + rel:48} {exp_text:>14} {str(found):>8}  {'OK' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"{name}/{rel}: expected {exp_text}, found {found}")
            want_sha = EXPECTED_SHA256.get(name, {}).get(rel)
            if want_sha and info.get("sha256") != want_sha:
                failures.append(f"{name}/{rel}: sha256 {info.get('sha256')} != expected {want_sha}")

    if "ekar" in wanted and not failures:
        manifest["sources"]["ekar"]["checks"] = check_ekar_labels(root)
    if "arn" in wanted and not failures:
        manifest["sources"]["arn"]["checks"] = check_arn_balance(root)

    if failures:
        print("\nVERIFICATION FAILED:\n  " + "\n  ".join(failures))
        print("Manifest NOT written. Resolve the mismatch before running any evaluation.")
        return 1

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nMANIFEST.json written to {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())