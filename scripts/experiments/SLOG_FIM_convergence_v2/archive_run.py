#!/usr/bin/env python3
"""Copy experiment files to the S3 research archive and verify them there.

Nothing is ever deleted, locally or on S3.

For every file: SHA-256 of the local file; upload (skipped when the object
already holds the same bytes); download the object back as a stream and compare
its SHA-256 and size with the local file.  For a checkpoint folder the
checkpoint_meta.json read back from S3 must also name the expected experiment,
run, seed, learning rate and update count.  The result is written to
ARCHIVE_VERIFIED.json in the folder and uploaded beside the files.

    archive_run.py dir --dir <folder> --s3-dest s3://bucket/prefix/ [--expect key=value ...]
    archive_run.py run --out <run folder> --ckpt <checkpoint folder> --s3-run s3://bucket/.../models/<run>/ \
                       --expect experiment_id=... run_id=... seed=... learning_rate=...

Exit code 0 only if every file is verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RECORD = "ARCHIVE_VERIFIED.json"
EXIT_NOT_VERIFIED = 5


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_uri(uri: str) -> tuple[str, str]:
    assert uri.startswith("s3://"), uri
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def s3_size(uri: str) -> int | None:
    bucket, key = split_uri(uri)
    p = subprocess.run(["aws", "s3api", "head-object", "--bucket", bucket, "--key", key,
                        "--query", "ContentLength", "--output", "text"], capture_output=True, text=True)
    return int(p.stdout.strip()) if p.returncode == 0 and p.stdout.strip().isdigit() else None


def s3_sha256(uri: str) -> tuple[str, int]:
    """SHA-256 and size of the object's current bytes (streamed download)."""
    p = subprocess.Popen(["aws", "s3", "cp", uri, "-", "--only-show-errors"], stdout=subprocess.PIPE)
    h, n = hashlib.sha256(), 0
    for block in iter(lambda: p.stdout.read(1 << 20), b""):
        h.update(block)
        n += len(block)
    if p.wait() != 0:
        raise RuntimeError(f"download failed: {uri}")
    return h.hexdigest(), n


def parse_expect(items: list[str]) -> dict:
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= 1e-12 * max(abs(float(a)), abs(float(b)), 1e-30)
    return a == b


def s3_json(uri: str):
    p = subprocess.run(["aws", "s3", "cp", uri, "-", "--only-show-errors"], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return None


def local_checkpoint_problems(local: Path, hashes: dict) -> list:
    """A checkpoint folder must agree with its own checkpoint_meta.json before it is uploaded."""
    meta_file = local / "checkpoint_meta.json"
    if not meta_file.is_file():
        return []
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    problems = []
    for name, key in (("model.safetensors", "weights_sha256"), ("training_state.pt", "training_state_sha256")):
        if meta.get(key) is None:
            continue
        if name not in hashes:
            problems.append(f"{name} is missing")
        elif hashes[name] != meta[key]:
            problems.append(f"{name} sha256 {hashes[name][:16]} differs from checkpoint_meta.json {meta[key][:16]}")
    if meta.get("resumable") and "training_state.pt" not in hashes:
        problems.append("checkpoint_meta.json says resumable but training_state.pt is missing")
    return problems


def update_manifest(path: Path, s3_uri: str | None, name: str, local: Path, record: dict) -> None:
    """Add one archived checkpoint to the run's checkpoint manifest (and copy the manifest to S3)."""
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"checkpoints": {}}
    meta_file = local / "checkpoint_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    for key in ("experiment_id", "run_id", "parent_run", "seed", "learning_rate"):
        if key in meta:
            manifest[key] = meta[key]
    manifest["checkpoints"][name] = {
        "verified": record["verified"], "verified_utc": record["verified_utc"], "s3_dest": record["s3_dest"],
        "kind": meta.get("kind"), "semantic_updates": meta.get("semantic_updates"),
        "fim_updates": meta.get("fim_updates"), "total_updates": meta.get("total_updates"),
        "dev_loss": meta.get("dev_loss"), "resumable": meta.get("resumable"),
        "early_stopping_enforced": meta.get("early_stopping_enforced"),
        "weights_sha256": meta.get("weights_sha256"), "training_state_sha256": meta.get("training_state_sha256"),
        "trainer_sha256": meta.get("trainer_sha256"), "created_utc": meta.get("created_utc"),
        "total_bytes": record["total_bytes"], "seconds": record.get("seconds"),
        "files": [{"file": e["file"], "bytes": e["bytes"], "sha256": e["sha256"]} for e in record["files"]],
        "refused": record.get("refused"),
    }
    manifest["updated_utc"] = utc_now()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    if s3_uri:
        subprocess.run(["aws", "s3", "cp", str(path), s3_uri, "--only-show-errors"], check=False)


def archive_dir(local: Path, dest: str, expect: dict | None = None, recursive: bool = True,
                skip_dirs: tuple = (), immutable: bool = False) -> dict:
    """Upload and verify one folder.  With immutable=True the destination is written once: if a verified
    archive with different content is already there, nothing is uploaded and the result is not verified."""
    t_start = time.time()
    dest = dest.rstrip("/") + "/"
    walker = local.rglob("*") if recursive else local.glob("*")
    files = sorted(p for p in walker if p.is_file() and p.name != RECORD
                   and not any(part.endswith((".partial", ".download")) or part in skip_dirs
                               for part in p.relative_to(local).parts))
    hashes = {f.relative_to(local).as_posix(): sha256_file(f) for f in files}

    def refuse(reason: str) -> dict:
        print(f"  REFUSED: {reason}", flush=True)
        return {"verified": False, "verified_utc": utc_now(), "local_dir": str(local), "s3_dest": dest,
                "refused": reason, "files": [{"file": k, "bytes": (local / k).stat().st_size, "sha256": v}
                                             for k, v in hashes.items()],
                "metadata_check": None, "total_bytes": sum((local / k).stat().st_size for k in hashes)}

    problems = local_checkpoint_problems(local, hashes)
    if problems:
        return refuse("local checkpoint fails its own checksums; nothing uploaded: " + "; ".join(problems))
    if immutable:
        existing = s3_json(dest + RECORD)
        if existing and existing.get("verified"):
            recorded = {e["file"]: e["sha256"] for e in existing.get("files", [])}
            if recorded != hashes:
                changed = sorted(k for k in set(recorded) | set(hashes) if recorded.get(k) != hashes.get(k))
                return refuse(f"a verified archive with different content already exists at {dest} "
                              f"(differing files: {changed}); it was not overwritten")

    entries, all_ok = [], True
    for f in files:
        rel = f.relative_to(local).as_posix()
        uri = dest + rel
        size, sha = f.stat().st_size, hashes[rel]
        uploaded = False
        remote_sha, remote_size = None, s3_size(uri)
        if remote_size == size:
            remote_sha, remote_size = s3_sha256(uri)
        if remote_sha != sha:
            subprocess.run(["aws", "s3", "cp", str(f), uri, "--only-show-errors"], check=True)
            uploaded = True
            remote_sha, remote_size = s3_sha256(uri)
        ok = remote_sha == sha and remote_size == size
        all_ok &= ok
        entries.append({"file": rel, "bytes": size, "sha256": sha, "s3_uri": uri, "s3_sha256": remote_sha,
                        "s3_bytes": remote_size, "uploaded_now": uploaded, "verified": ok})
        print(f"  {'OK ' if ok else 'BAD'} {rel} {size} bytes sha256 {sha[:16]}... "
              f"{'uploaded' if uploaded else 'already on S3'}", flush=True)

    meta_check = None
    if expect:
        meta_uri = dest + "checkpoint_meta.json"
        p = subprocess.run(["aws", "s3", "cp", meta_uri, "-", "--only-show-errors"], capture_output=True, text=True)
        if p.returncode != 0:
            meta_check = {"located": False, "matches": False, "error": p.stderr.strip()[:300]}
        else:
            remote_meta = json.loads(p.stdout)
            fields = {k: {"expected": v, "found": remote_meta.get(k), "ok": same(remote_meta.get(k), v)}
                      for k, v in expect.items()}
            weights = next((e for e in entries if e["file"] == "model.safetensors"), None)
            if weights is not None:
                fields["weights_sha256_equals_uploaded_file"] = {
                    "expected": weights["sha256"], "found": remote_meta.get("weights_sha256"),
                    "ok": remote_meta.get("weights_sha256") == weights["sha256"]}
            meta_check = {"located": True, "s3_uri": meta_uri, "fields": fields,
                          "matches": all(v["ok"] for v in fields.values())}
        all_ok &= meta_check["matches"]
        print(f"  metadata on S3: {'matches' if meta_check['matches'] else 'DOES NOT MATCH'} {expect}", flush=True)

    record = {"verified": bool(all_ok), "verified_utc": utc_now(), "local_dir": str(local), "s3_dest": dest,
              "method": "SHA-256 of the local file compared with SHA-256 of the object downloaded from S3",
              "files": entries, "metadata_check": meta_check,
              "total_bytes": sum(e["bytes"] for e in entries), "seconds": round(time.time() - t_start, 1)}
    try:
        (local / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    # The record goes up last, so its presence on S3 with verified=true means every file was checked.
    p = subprocess.run(["aws", "s3", "cp", "-", dest + RECORD, "--only-show-errors"],
                       input=json.dumps(record, indent=2) + "\n", text=True)
    if p.returncode != 0:
        record["verified"] = False
        record["refused"] = "the verification record could not be written to S3"
    return record


def archive_run(out: Path, ckpt: Path, s3_run: str, expect: dict) -> dict:
    s3_run = s3_run.rstrip("/") + "/"
    manifest_path = out / "checkpoint_manifest.json"
    listed = json.loads((out / "checkpoints.json").read_text(encoding="utf-8")) if (out / "checkpoints.json").is_file() else {}
    result = {"run_dir": str(out), "ckpt_dir": str(ckpt), "s3_run": s3_run, "started_utc": utc_now(),
              "checkpoints": {}, "expect": expect}
    ok = True
    for folder in sorted(p for p in ckpt.iterdir() if p.is_dir() and (p / "model.safetensors").is_file()
                         and not p.name.endswith(".partial")):
        meta = json.loads((folder / "checkpoint_meta.json").read_text(encoding="utf-8"))
        exp = dict(expect)
        exp["semantic_updates"] = meta["semantic_updates"]
        if folder.name in listed:
            exp["semantic_updates"] = listed[folder.name]["semantic_updates"]
            exp["weights_sha256"] = listed[folder.name]["weights_sha256"]
        print(f"checkpoint {folder.name} -> {s3_run}{folder.name}/", flush=True)
        # Kept checkpoints (ckpt_S..., best_S...) are written once; the rolling best/ and resume/ folders
        # of a run are replaced by the state they hold when the run is archived.
        fixed = folder.name.startswith(("ckpt_S", "best_S"))
        rec = archive_dir(folder, s3_run + folder.name + "/", exp, immutable=fixed)
        update_manifest(manifest_path, s3_run + "checkpoint_manifest.json", folder.name, folder, rec)
        result["checkpoints"][folder.name] = {
            "verified": rec["verified"], "semantic_updates": meta["semantic_updates"],
            "weights_sha256": meta.get("weights_sha256"), "resumable": meta.get("resumable"),
            "s3_dest": rec["s3_dest"], "bytes": rec["total_bytes"], "refused": rec.get("refused")}
        ok &= rec["verified"]
    print(f"run files {out} -> {s3_run}", flush=True)
    skip = tuple(p.name for p in out.iterdir() if p.is_dir() and (p / "model.safetensors").is_file())
    small = archive_dir(out, s3_run, None, skip_dirs=skip)
    result["run_files"] = {"verified": small["verified"], "files": len(small["files"]), "bytes": small["total_bytes"]}
    ok &= small["verified"]
    result["verified"] = bool(ok)
    result["finished_utc"] = utc_now()
    (out / "archive_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["aws", "s3", "cp", str(out / "archive_manifest.json"), s3_run + "archive_manifest.json",
                    "--only-show-errors"], check=False)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dir")
    d.add_argument("--dir", type=Path, required=True)
    d.add_argument("--s3-dest", required=True)
    d.add_argument("--expect", nargs="*", default=[])
    d.add_argument("--allow-missing", action="store_true", help="exit 0 if the folder does not exist")
    d.add_argument("--immutable", action="store_true",
                   help="never replace a verified archive that holds different content")
    d.add_argument("--manifest", type=Path, help="checkpoint manifest (JSON) to update with this archive")
    d.add_argument("--manifest-s3", help="S3 location for a copy of the manifest")
    d.add_argument("--name", help="name of this checkpoint in the manifest (default: folder name)")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--ckpt", type=Path, required=True)
    r.add_argument("--s3-run", required=True)
    r.add_argument("--expect", nargs="*", default=[])
    args = ap.parse_args()
    if args.mode == "dir":
        folder = args.dir.expanduser()
        if not folder.is_dir():
            print(f"{folder} does not exist")
            return 0 if args.allow_missing else 2
        rec = archive_dir(folder, args.s3_dest, parse_expect(args.expect), immutable=args.immutable)
        if args.manifest:
            update_manifest(args.manifest.expanduser(), args.manifest_s3, args.name or folder.name, folder, rec)
    else:
        rec = archive_run(args.out.expanduser(), args.ckpt.expanduser(), args.s3_run, parse_expect(args.expect))
    print(f"ARCHIVE {'VERIFIED' if rec['verified'] else 'NOT VERIFIED'}", flush=True)
    return 0 if rec["verified"] else EXIT_NOT_VERIFIED


if __name__ == "__main__":
    raise SystemExit(main())
