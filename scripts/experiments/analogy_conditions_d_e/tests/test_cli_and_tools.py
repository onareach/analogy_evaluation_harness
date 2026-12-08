"""Unit tests of the command line, the two configurations and the comparison tools (pure Python)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
sys.path.insert(0, str(FOLDER))

import cli  # noqa: E402
import compare_exposure  # noqa: E402
import streams  # noqa: E402
import verify_stream_order  # noqa: E402

PLACEHOLDERS = {k: f"/x/{k.lower()}" for k in (
    "PY", "DE", "MODELS", "CKPT", "ANALOGY_TRAIN", "ANALOGY_VAL", "OVERLAP_REPORT", "SLOG_TRAIN", "SLOG_DEV",
    "SUBSET", "FIM_TRAIN", "FIM_HELDOUT", "S3")}
BASE = ["--run-id", "r", "--out", "/x/out", "--pattern", "A,A,I", "--cycles", "5",
        "--analogy-train", "t", "--analogy-val", "v", "--fim", "f", "--fim-heldout", "h"]


def parse(argv):
    ap = cli.build_parser({})
    args = ap.parse_args(argv)
    return args, cli.validate_args(ap, args)


def config(name):
    cfg = json.loads((FOLDER / "configs" / name).read_text(encoding="utf-8"))
    argv = [word.format(**PLACEHOLDERS) for word in cfg["cmd"]]
    assert argv[0] == "/x/py" and argv[1] == "/x/de/train_interleaved.py"
    args, pattern = parse(argv[2:])
    return cfg, args, pattern


@pytest.mark.parametrize("name, budget", [
    ("condition_d.json", {"S": 0, "A": 2500, "I": 1250, "total": 3750}),
    ("condition_e1.json", {"S": 5000, "A": 2500, "I": 1250, "total": 8750}),
])
def test_configuration_command_parses_and_agrees_with_its_settings(name, budget):
    cfg, args, pattern = config(name)
    s = cfg["settings"]
    assert ",".join(pattern) == s["pattern"] == args.pattern
    assert streams.budget(pattern, args.cycles) == budget == s["budget"]
    for key, value in s.items():
        if key not in ("pattern", "budget"):
            assert getattr(args, key) == value, key
    assert args.run_id == cfg["run_id"] and not args.run_id.startswith("smoke_")
    assert str(args.out).endswith(cfg["run_id"]) and str(args.ckpt_dir).endswith(cfg["run_id"])
    assert args.auto_resume and not args.smoke and args.overlap_report is not None
    assert args.cycles in args.save_at_cycles
    assert streams.run_id_problem(args.run_id, args.smoke) is None


def test_d_and_e1_differ_only_where_intended():
    _, d, _ = config("condition_d.json")
    _, e, _ = config("condition_e1.json")
    different = {k for k in vars(d) if getattr(d, k) != getattr(e, k)}
    assert different == {"run_id", "out", "ckpt_dir", "pattern", "semantic_train", "semantic_dev",
                         "dev_subset_ids", "max_hours"}
    for key in ("analogy_train", "analogy_val", "fim", "fim_heldout", "seed", "seed_a", "lr", "warmup_cycles",
                "batch_size", "grad_accum", "max_source_len_a", "max_target_len_a", "max_source_len_i",
                "max_target_len_i", "max_grad_norm", "overlap_report"):
        assert getattr(d, key) == getattr(e, key)


@pytest.mark.parametrize("flag", ["--resume-from", "--init-from", "--resume-weights-sha256", "--parent-run",
                                  "--schedule", "--no-early-stop", "--restore-test-only"])
def test_no_argument_can_start_a_run_from_other_weights(flag, capsys):
    ap = cli.build_parser({})
    assert flag not in ap._option_string_actions
    with pytest.raises(SystemExit) as err:
        ap.parse_args(BASE + [flag, "x"])
    assert err.value.code == 2
    capsys.readouterr()


def test_defaults():
    args, pattern = parse(BASE + ["--smoke"])
    assert pattern == ("A", "A", "I")
    assert (args.batch_size, args.grad_accum, args.lr, args.warmup_cycles, args.seed, args.seed_a) == \
        (2, 8, 1e-4, 17, 42, 42)
    assert (args.max_source_len_a, args.max_target_len_a) == (512, 128)
    assert (args.max_source_len_i, args.max_target_len_i) == (512, 256)
    assert (args.val_every_cycles, args.slog_val_every_cycles, args.resume_every_cycles) == (125, 250, 25)
    assert args.model == "large" and args.max_grad_norm == 1.0
    ap = cli.build_parser({"prefix": "P: ", "max_source_len": 64, "max_target_len": 512})
    a = ap.parse_args(BASE)
    assert (a.prefix, a.max_source_len_s, a.max_target_len_s) == ("P: ", 64, 512)


@pytest.mark.parametrize("argv", [
    BASE,                                                         # no overlap report and not --smoke
    BASE + ["--smoke", "--pattern", "A,X"],
    BASE + ["--smoke", "--cycles", "0"],
    BASE + ["--smoke", "--semantic-train", "s"],                  # S file without S in the pattern
    BASE + ["--smoke", "--pattern", "S,A,I"],                     # S in the pattern without S files
    BASE[:8] + ["--fim", "f", "--fim-heldout", "h", "--smoke"],   # A in the pattern without analogy files
    BASE + ["--overlap-report", "o", "--analogy-val-limit", "5"],  # smoke-only limit
    BASE + ["--overlap-report", "o", "--debug-stop-after-cycle", "2"],
    BASE + ["--overlap-report", "o", "--model", "small"],
    BASE + ["--smoke", "--save-at-cycles", "6"],                  # beyond the last cycle
    BASE + ["--smoke", "--lr", "nan"],
    BASE + ["--smoke", "--warmup-cycles", "-1"],
    BASE + ["--smoke", "--grad-accum", "0"],
])
def test_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as err:
        parse(argv)
    assert err.value.code == 2
    capsys.readouterr()


def test_valid_variants():
    parse(BASE + ["--overlap-report", "o"])
    parse(BASE + ["--smoke", "--analogy-val-limit", "5", "--debug-stop-after-cycle", "2", "--model", "small"])
    _, pattern = parse(["--run-id", "r", "--out", "o", "--pattern", "S,I", "--cycles", "2", "--semantic-train", "s",
                        "--semantic-dev", "d", "--dev-subset-ids", "i", "--fim", "f", "--fim-heldout", "h"])
    assert pattern == ("S", "I")                                  # no analogy stream: no overlap report needed


# ---------------------------------------------------------------- compare_exposure

def update_rows(pattern, cycles, lr_shift=0.0, digest_change_at=None):
    rows, counts = [], {s: 0 for s in "SAI"}
    for total in range(len(pattern) * cycles):
        s = streams.stream_for_update(pattern, total)
        counts[s] += 1
        digest = f"{s}{counts[s]:04d}"
        if digest_change_at == (s, counts[s]):
            digest = "changed"
        rows.append({"total": total + 1, "stream": s, "stream_update": counts[s], "batch_digest": digest,
                     "examples": 16, "src_tokens": 100 + counts[s], "tgt_tokens": 50,
                     "lr_applied": 1e-4 * streams.lr_factor(total, len(pattern), 3) + (lr_shift if s == "I" else 0),
                     "loss_mean": 1.0 / (total + 1), "seconds": 0.5 * total})
    return rows


def write_updates(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def run_main(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tool"] + [str(a) for a in argv])
    return module.main()


def test_compare_exposure_identical_streams(tmp_path, monkeypatch, capsys):
    d = write_updates(tmp_path / "d.jsonl", update_rows(streams.parse_pattern("A,A,I"), 6))
    e = write_updates(tmp_path / "e.jsonl", update_rows(streams.parse_pattern("S,S,A,S,S,A,I"), 6))
    assert run_main(compare_exposure, [d, e, "--streams", "A", "I"], monkeypatch) == 0
    assert "EXPOSURE IDENTICAL" in capsys.readouterr().out
    assert run_main(compare_exposure, [d, e, "--streams", "S"], monkeypatch) == 1      # D has no S updates


def test_compare_exposure_reports_the_first_difference(tmp_path, monkeypatch, capsys):
    d = write_updates(tmp_path / "d.jsonl", update_rows(("A", "A", "I"), 6))
    changed = write_updates(tmp_path / "c.jsonl", update_rows(("A", "A", "I"), 6, digest_change_at=("A", 5)))
    assert run_main(compare_exposure, [d, changed, "--streams", "A", "I"], monkeypatch) == 1
    out = capsys.readouterr().out
    assert "A: DIFFERENT: first difference at position 5" in out and "batch_digest" in out
    assert "I: identical" in out
    lr = write_updates(tmp_path / "lr.jsonl", update_rows(("A", "A", "I"), 6, lr_shift=1e-9))
    assert run_main(compare_exposure, [d, lr, "--streams", "I"], monkeypatch) == 1
    assert "lr_applied" in capsys.readouterr().out
    short = write_updates(tmp_path / "s.jsonl", update_rows(("A", "A", "I"), 4))
    assert run_main(compare_exposure, [d, short, "--streams", "A"], monkeypatch) == 1
    assert run_main(compare_exposure, [d, short, "--streams", "A", "--allow-unequal-length"], monkeypatch) == 0
    capsys.readouterr()


# ---------------------------------------------------------------- verify_stream_order --compare

def order_file(path, pattern, digests_by_stream):
    path.write_text(json.dumps({"pattern": pattern, "streams": {
        s: {"digests": d, "examples": 16 * len(d), "sha256": "f" * 64, "sequence_digest": streams.batch_digest(d)}
        for s, d in digests_by_stream.items()}}), encoding="utf-8")
    return path


def test_verify_stream_order_compare(tmp_path, monkeypatch, capsys):
    a, i = ["a1", "a2", "a3", "a4"], ["i1", "i2"]
    x = order_file(tmp_path / "x.json", "A,A,I", {"A": a, "I": i})
    y = order_file(tmp_path / "y.json", "S,S,A,S,S,A,I", {"S": ["s"] * 8, "A": a, "I": i})
    assert run_main(verify_stream_order, ["--compare", x, y, "--streams", "A", "I"], monkeypatch) == 0
    assert "STREAM ORDER IDENTICAL" in capsys.readouterr().out
    assert run_main(verify_stream_order, ["--compare", x, y, "--streams", "S"], monkeypatch) == 1
    z = order_file(tmp_path / "z.json", "A,A,I", {"A": ["a1", "a2", "zz", "a4"], "I": i})
    assert run_main(verify_stream_order, ["--compare", x, z, "--streams", "A", "I"], monkeypatch) == 1
    out = capsys.readouterr().out
    assert "first difference at update 3" in out and "I: identical" in out
    w = order_file(tmp_path / "w.json", "A,A,I", {"A": a[:3], "I": i})
    assert run_main(verify_stream_order, ["--compare", x, w, "--streams", "A"], monkeypatch) == 1
    capsys.readouterr()
