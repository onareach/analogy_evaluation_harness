#!/usr/bin/env python3
"""Fetch the source files the corpus builders read, at pinned revisions, and check every checksum.

    python fetch_sources.py            fetch what is missing, then check everything
    python fetch_sources.py --check    check only; fetch nothing

Eight source files go under data/raw/ and one tokenizer file under data/exports/, at the paths
the builders' configuration names.  Nothing here is redistributed by this repository: each file
comes from its publisher, at the commit recorded when the study obtained it (2026-12-04).

A file is accepted only if its SHA-256 equals the recorded one:
    source files    docs/retained_source_files.sha256
    tokenizer file  config/training_corpus_v1.toml, [tokenizer] sha256
A file that is already present with the right checksum is not fetched again.  A file with a wrong
checksum is never kept under its final name.

Only the standard library is used.  Licences of the sources: docs/sources.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import tomllib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CHECKSUMS = ROOT / "docs" / "retained_source_files.sha256"
CONFIG = ROOT / "config" / "training_corpus_v1.toml"

GITHUB = "https://raw.githubusercontent.com/{repo}/{rev}/{path}"
HF_DATASET = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
HF_MODEL = "https://huggingface.co/{repo}/resolve/{rev}/{path}"

ANALOGYKB = ("siyuyuan/analogykb", "81d6db5ab9caed41e723b47993f3e6daa051104f")
STORY_GH = ("loginaway/StoryAnalogy", "32ddf0e560d2d52af55e3c43bba6ee5aebdbefc3")
STORY_HF = ("JoeyCheng/story_analogy", "d70152d3847927e15a2e741ee0c6839fcfc4cc89")
PARC = ("orensul/ParallelPARC", "5b88971a6ce1ba120e8bc6f78f2b2c8d623dc622")
EKAR = ("jiangjiechen/ekar_english", "a4aa3ae597a4308ef79cd34138a2ddeba611ed51")
FLAN = ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a")
PARC_DIR = "parallelparc/github_orensul_ParallelPARC/"

# (path under data/raw, URL).  The AnalogyKB archive comes first: three files are unpacked from it.
DOWNLOADS = [
    ("analogykb/AnalogyKB.zip",
     GITHUB.format(repo=ANALOGYKB[0], rev=ANALOGYKB[1], path="AnalogyKB.zip")),
    ("ekar_english/train.json",
     HF_DATASET.format(repo=EKAR[0], rev=EKAR[1], path="train.json")),
    ("story_analogy/huggingface_JoeyCheng_story_analogy/StoryAnalogy.csv",
     HF_DATASET.format(repo=STORY_HF[0], rev=STORY_HF[1], path="StoryAnalogy.csv")),
    ("story_analogy/github_loginaway_StoryAnalogy/src/data/storyanalogy_multiple_choice.json",
     GITHUB.format(repo=STORY_GH[0], rev=STORY_GH[1], path="src/data/storyanalogy_multiple_choice.json")),
    (PARC_DIR + "datasets/gold_test_set/gold_set_analogies_w_challenging_distractors_w_randoms.csv",
     GITHUB.format(repo=PARC[0], rev=PARC[1],
                   path="datasets/gold_test_set/gold_set_analogies_w_challenging_distractors_w_randoms.csv")),
    (PARC_DIR + "datasets/silver_training_set/silver_set_analogies_w_challenging_distractors_w_random.csv",
     GITHUB.format(repo=PARC[0], rev=PARC[1],
                   path="datasets/silver_training_set/silver_set_analogies_w_challenging_distractors_w_random.csv")),
]
# Unpacked from analogykb/AnalogyKB.zip (member name -> path under data/raw).
UNPACK = {
    "Same_Relation_ConceptNet.json": "analogykb/Same_Relation_ConceptNet.json",
    "Same_Relation_Wikidata.json": "analogykb/Same_Relation_Wikidata.json",
    "Analogous_Relation_Wikidata.json": "analogykb/Analogous_Relation_Wikidata.json",
}
TOKENIZER_URL = HF_MODEL.format(repo=FLAN[0], rev=FLAN[1], path="tokenizer.json")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recorded_checksums() -> dict[str, str]:
    out = {}
    for line in CHECKSUMS.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def download(url: str, dest: Path, expected: str) -> None:
    """Fetch to a temporary name; keep the file only if its checksum is the recorded one."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "aeh-fetch-sources"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    got = sha256_of(tmp)
    if got != expected:
        tmp.unlink()
        raise SystemExit(f"FAILED {dest.relative_to(ROOT)}: fetched file has sha256 {got}, recorded {expected}.\n"
                         f"  {url}\n  Nothing was kept. The publisher's file differs from the one the study used.")
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="check the files that are present; fetch nothing")
    args = ap.parse_args()

    recorded = recorded_checksums()
    tok = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["tokenizer"]
    wanted = [(RAW / rel, recorded[rel], url) for rel, url in DOWNLOADS]
    unpacked = [(RAW / rel, recorded[rel], member) for member, rel in UNPACK.items()]
    tokenizer = (ROOT / tok["path"], tok["sha256"], TOKENIZER_URL)

    problems = 0

    def state(path: Path, expected: str) -> str:
        if not path.exists():
            return "missing"
        return "ok" if sha256_of(path) == expected else "wrong"

    for path, expected, url in wanted + [tokenizer]:
        s = state(path, expected)
        if s == "wrong":
            print(f"WRONG CHECKSUM  {path.relative_to(ROOT)}  (remove it and run again)")
            problems += 1
        elif s == "missing" and args.check:
            print(f"MISSING         {path.relative_to(ROOT)}")
            problems += 1
        elif s == "missing":
            print(f"fetching        {path.relative_to(ROOT)}")
            download(url, path, expected)
            print(f"ok (fetched)    {path.relative_to(ROOT)}")
        else:
            print(f"ok              {path.relative_to(ROOT)}")

    archive = RAW / DOWNLOADS[0][0]
    for path, expected, member in unpacked:
        s = state(path, expected)
        if s == "wrong":
            print(f"WRONG CHECKSUM  {path.relative_to(ROOT)}  (remove it and run again)")
            problems += 1
        elif s == "missing" and (args.check or not archive.exists()):
            print(f"MISSING         {path.relative_to(ROOT)}")
            problems += 1
        elif s == "missing":
            with zipfile.ZipFile(archive) as z:
                data = z.read(member)
            got = hashlib.sha256(data).hexdigest()
            if got != expected:
                print(f"WRONG CHECKSUM  {member} inside the archive: {got}, recorded {expected}")
                problems += 1
                continue
            path.write_bytes(io.BytesIO(data).getvalue())
            print(f"ok (unpacked)   {path.relative_to(ROOT)}")
        else:
            print(f"ok              {path.relative_to(ROOT)}")

    if problems:
        print(f"\n{problems} file(s) missing or wrong.")
        return 1
    print("\nAll eight source files and the tokenizer file are present with their recorded checksums.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
