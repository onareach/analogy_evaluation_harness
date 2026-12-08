#!/usr/bin/env bash
# Step 02, verification: print the versions that matter and compare them with the study's.
#
#   ./02_environment/check.sh
#
# Exit code 0: Python, torch and transformers are present and within the bounds of
# requirements.txt. A difference from the study's exact versions is reported, not refused.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

run "$PY" - <<'EOF'
import importlib, platform, sys

STUDY = {"python": "3.13.13", "torch": "2.15.0+cu132", "transformers": "5.22.2",
         "huggingface_hub": "2.4.0", "datasets": "5.2.0", "safetensors": "0.8.0",
         "sentencepiece": "0.2.3", "accelerate": "1.15.0", "yaml": "6.0.3", "tqdm": "4.70.1"}
print(f"{'package':18} {'here':16} {'study':16}")
here = {"python": platform.python_version()}
missing = []
for name in list(STUDY)[1:]:
    try:
        here[name] = getattr(importlib.import_module(name), "__version__", "?")
    except Exception as e:                      # not installed, or it cannot be imported here
        here[name] = "MISSING"
        missing.append(f"{name} ({type(e).__name__})")
for name, want in STUDY.items():
    note = "" if here[name] == want else ("  <- differs" if here[name] != "MISSING" else "  <- MISSING")
    print(f"{name:18} {here[name]:16} {want:16}{note}")
if missing:
    sys.exit("Not usable: " + ", ".join(missing) + ". Run ./02_environment/setup.sh")

import torch, transformers
def major_minor(v): return tuple(int(x) for x in v.split("+")[0].split(".")[:2])
problems = []
if major_minor(torch.__version__) < (2, 4):
    problems.append("torch is older than 2.4")
if major_minor(transformers.__version__)[0] != 5:
    problems.append("transformers is not 5.x")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB; CUDA {torch.version.cuda}")
    if p.total_memory < 14 * 2**30:
        print("NOTE: training D and E peaked at 12.3 GB on the study's 15 GB card.")
else:
    print("GPU: none visible. Steps 05 to 09, 15 and 16 do not need one; training and full evaluation do.")
if problems:
    sys.exit("Outside the bounds of requirements.txt: " + "; ".join(problems))
print("ok")
EOF
