#!/usr/bin/env python3
"""Generate a Colab notebook that runs one experiment from a Drive bundle.

Usage:
    python3 scripts/make_colab_notebook.py --name <experiment> --number 101 \
        --entry "python scripts/train.py --out {OUT}" \
        [--preflight "python scripts/train.py --smoke --out {OUT}/smoke"] \
        [--pip "zarr>=3,<4" --pip "pydicom>=2.4"] [--secret HF_READ_TOKEN] [--no-gpu] \
        [--pip-constraint "torch==2.11.0"] [--pip-uninstall torchcodec] \
        [--gpu-type A100] [--torch-index https://download.pytorch.org/whl/cu128] [--runtime-version latest]
        [--local-runtime /workspace/LLM2FINAL]

The notebook (never hand-edit it; regenerate) does, cell by cell, each cell importing what it uses:
  1. mount Drive, find EXACTLY ONE bundles/<name>_*.zip, copy it to /content, verify its sha256
     against the .sha256 sidecar, extract to /content/<run_id>/src, write a small config JSON
  2. copy the named Colab secrets into the environment (a subprocess cannot read them itself), install
     missing / too-old packages (version check without importing), then run the preflight command in a
     fresh interpreter (read one real sample, 2 GPU steps on synthetic data). With --torch-index, it first
     checks which CUDA the installed torch was built for and, if it is not the index's (a runtime on
     "Latest" rather than 2026.07 has another torch), installs the pinned torch from that index
  3. run the entry command with cwd on local disk, tee stdout to a log, and in `finally` mirror
     the output folder and the log to Drive runs/<run_id>/ with sha256 verification
The entry command should itself call scripts/ops_mirror.mirror_tree() after each unit of work
(video / fold / seed) so a disconnect loses at most one unit.

--runtime-version latest leaves the runtime's version out of the notebook's metadata, so Colab starts whatever image it has now
(2026-11-24: GPUs on 2026.07 were hard to get, and the owner accepts the small differences of a newer image outside the
submission). A job that needs vLLM then takes --torch-index, which puts the pinned torch back; a job that does not is best
given no torch pin at all and runs on the image's own torch.

--local-runtime PATH makes the notebook for a Colab local runtime (the kernel is a Jupyter on another machine; the owner's decision of
2026-11-24, docs/RULES.md). It does not mount Drive or read Colab's secrets: PATH on that machine stands for Drive's project folder
(bundles/, data/, runs/, weights/), which the owner fills before the run and brings back after it; a secret comes from the
environment, or is asked for. The jobs still write their scratch under /content, which the kernel's user must be able to create.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Part of cell 2 when the notebook has a torch index: the vLLM wheel (0.26.0+cu129) needs a torch built for CUDA 12.
# Colab's runtime 2026.07 has torch 2.11.0+cu128 (Python 3.12); on 2026-11-17 an A100 runtime came up on a newer image
# (Python 3.13, a torch without CUDA 12's runtime) and vLLM stopped at "libcudart.so.12: cannot open shared object file".
# It asks a fresh interpreter, as the kernel has already imported the old torch, and pins torch and torchvision to the
# index's build of the pinned versions, and torchaudio (when there) to torch's version.
TORCH_BLOCK = '''
def torch_build():
    done = subprocess.run([sys.executable, "-c", "import sys, torch; print(torch.__version__, torch.version.cuda, sys.version.split()[0])"],
                          capture_output=True, text=True)
    return (done.stdout.split() + ["?", "?", "?"])[:3]
if CFG.get("torch_index"):
    wanted = CFG["torch_index"].rstrip("/").rsplit("/", 1)[-1]
    version, cuda, python = torch_build()
    print("TORCH", version, "CUDA", cuda, "Python", python)
    if "cu" + cuda.replace(".", "") != wanted:
        pins = [pin + "+" + wanted for pin in CFG["pip_constraints"] if re.split(r"[<>=!~ ]", pin, maxsplit=1)[0] in ("torch", "torchvision")]
        try:
            importlib.metadata.version("torchaudio")  # Its versions follow torch's, so it takes torch's pin, not its own (a newer image's).
            pins += [pin.replace("torch", "torchaudio", 1) for pin in pins if pin.startswith("torch==")]
        except importlib.metadata.PackageNotFoundError:
            pass
        done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--index-url", CFG["torch_index"], *pins],
                              capture_output=True, text=True)
        print(done.stdout[-2000:], done.stderr[-2000:])
        if done.returncode != 0:
            raise RuntimeError(f"torch install failed with {done.returncode}")
        version, cuda, python = torch_build()
        print("TORCH", version, "CUDA", cuda, "Python", python)
        if "cu" + cuda.replace(".", "") != wanted:
            raise RuntimeError(("torch is not the build the jobs need", version, cuda, wanted))
'''


def cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.strip() + "\n"}


def build(name: str, entry: str, preflight: str | None, pips: list[str], gpu: bool, config: dict,
          secrets: tuple = (), pip_constraints: tuple = (), pip_uninstall: tuple = (), gpu_type: str = "T4",
          torch_index: str | None = None, runtime_version: str = "2026.07", local_root: str | None = None) -> dict:
    drive_colab = config["drive_project_colab"]
    cfg = {"name": name, "entry": entry, "preflight": preflight, "pips": pips, "gpu": gpu,
           "secrets": list(secrets), "pip_constraints": list(pip_constraints), "pip_uninstall": list(pip_uninstall),
           "drive_project": local_root or drive_colab}
    if torch_index:
        cfg["torch_index"] = torch_index
    if local_root:
        cfg["local_runtime"] = True
    latest = runtime_version == "latest"
    runtime = f"ランタイムは {gpu_type} GPU、バージョンは最新（Latest）のままでよい。" if latest else f"ランタイムは {gpu_type} GPU、バージョン {runtime_version}。"
    if torch_index:
        runtime += "2 つ目のセルが、torch が CUDA 12 用でなければ入れ替えてから続ける。" if latest else "バージョンが Latest でも、2 つ目のセルが torch を CUDA 12 用に入れ替えてから続ける。"
    elif latest:
        runtime += "torch はランタイムのものをそのまま使う。"
    if local_root:
        # A Colab local runtime: the kernel is a Jupyter on another machine, which has neither Drive nor Colab's secrets.
        runtime = (f"「ローカル ランタイムに接続」で繋いだ計算機の GPU で動かす。Drive はマウントしない。実行の前に、その計算機の `{local_root}` に、"
                   "`bundles/` のこの job の bundle（zip と .sha256）と、job が読む `data/` のフォルダを置く。結果は同じ場所の `runs/` と `weights/` に出るので、終わったら Drive に戻す。")
    header = {"cell_type": "markdown", "metadata": {}, "source": (
        f"# {config['short']} — {name}\n\n"
        "Generated by `scripts/make_colab_notebook.py`; do not edit by hand.\n"
        "Drive is used only to read the bundle/data and to receive mirrored outputs.\n\n"
        f"**実行はご本人が行ってください**（ルール 6.1）。{runtime if gpu else 'GPU は要りません。'}"
        "上から順に実行します。\n")}
    mount = "" if local_root else 'from google.colab import drive\ndrive.mount("/content/drive")\n'
    placed = ('if not (Path(CFG["drive_project"]) / "bundles").is_dir():\n'
              '    raise RuntimeError(("put bundles/ and the data/ folders the job reads under", CFG["drive_project"]))\n') if local_root else ""
    secret_lines = ('''    if not os.environ.get(secret):
        import getpass
        value = getpass.getpass(secret + " (Enter to go on without it): ")
        if value:
            os.environ[secret] = value
''' if local_root else '''    from google.colab import userdata
    os.environ[secret] = userdata.get(secret)
''')
    c1 = cell(f'''
import hashlib, json, shutil, time, zipfile
from pathlib import Path
{mount}CFG = {cfg!r}
{placed}project = Path(CFG["drive_project"])
bundles = sorted((project / "bundles").glob(CFG["name"] + "_*.zip"))
if len(bundles) != 1:
    raise RuntimeError(("need exactly one bundle", [b.name for b in bundles]))
run_id = CFG["name"] + "_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
run_root = Path("/content") / run_id
local_zip = run_root / bundles[0].name
run_root.mkdir(parents=True)
shutil.copyfile(bundles[0], local_zip)
expected = (bundles[0].parent / (bundles[0].name + ".sha256")).read_text().split()[0]
actual = hashlib.sha256(local_zip.read_bytes()).hexdigest()
if actual != expected:
    raise RuntimeError(("bundle sha256 mismatch", expected, actual))
with zipfile.ZipFile(local_zip) as archive:
    archive.extractall(run_root / "src")
    manifest = json.loads(archive.read("MANIFEST.json"))
CFG.update(run_id=run_id, run_root=str(run_root), commit=manifest["commit"])
Path("/content/ops_config.json").write_text(json.dumps(CFG))
print("BUNDLE_OK", bundles[0].name, actual[:16], "commit", manifest["commit"][:12], "run_id", run_id)
''')
    c2 = cell('''
import importlib.metadata, json, os, re, subprocess, sys
from pathlib import Path
CFG = json.loads(Path("/content/ops_config.json").read_text())
for secret in CFG["secrets"]:
''' + secret_lines + '''if CFG["gpu"]:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU runtime required: Runtime > Change runtime type > GPU")
    print("GPU", torch.cuda.get_device_name(0))
''' + (TORCH_BLOCK.strip() + "\n" if torch_index else "") + '''def needs_install(spec):
    name = re.split(r"[<>=!~ ]", spec, maxsplit=1)[0]
    try:
        installed = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return True
    # The whole lower bound, an exact pin and the major of an upper bound: a newer image can hold a package that is
    # there but outside the spec (transformers 5.4 for ">=5.5.3,<6", or 6).
    parts = lambda text: tuple(int(part) for part in re.findall(r"[0-9]+", text)[:3])
    have = parts(installed)
    lower, exact, upper = (re.search(pattern, spec) for pattern in (r">=\\s*([0-9][0-9.]*)", r"==\\s*([0-9][0-9.]*)", r"<\\s*([0-9]+)"))
    return bool((lower and have < parts(lower.group(1))) or (exact and have[:len(parts(exact.group(1)))] != parts(exact.group(1)))
                or (upper and have[:1] >= (int(upper.group(1)),)))
missing = [spec for spec in CFG["pips"] if needs_install(spec)]
if missing:
    wheels = Path(CFG["run_root"]) / "src" / "extras"
    offline = ["--no-index", "--find-links", str(wheels)] if any(wheels.glob("*.whl")) else []
    constraints = []
    if CFG["pip_constraints"]:
        Path("/tmp/constraints.txt").write_text("\\n".join(CFG["pip_constraints"]) + "\\n")
        constraints = ["-c", "/tmp/constraints.txt"]
    # A subprocess's stderr does not reach the notebook, so a failure would show as an exit code alone.
    done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *offline, *constraints, *missing],
                          capture_output=True, text=True)
    print(done.stdout[-2000:], done.stderr[-2000:])
    if done.returncode != 0:
        raise RuntimeError(f"pip install failed with {done.returncode}")
    for name in CFG["pip_uninstall"]:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", name], check=True)
print("DEPS_OK", {spec: not needs_install(spec) for spec in CFG["pips"]})
if CFG["preflight"]:
    out = Path(CFG["run_root"]) / "out"
    out.mkdir(parents=True, exist_ok=True)
    source = Path(CFG["run_root"]) / "src" / "source"
    command = CFG["preflight"].replace("{OUT}", str(out))
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    log_path = out / "preflight.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, shell=True, cwd=source, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        sys.path.insert(0, str(source / "scripts"))
        from ops_mirror import mirror_file
        dest = Path(CFG["drive_project"]) / "runs" / CFG["run_id"] / "preflight.log"
        mirror_file(log_path, dest)
        raise RuntimeError(f"preflight failed with {return_code}; log mirrored to {dest}")
    print("PREFLIGHT_OK")
''')
    c3 = cell('''
import json, os, subprocess, sys
from pathlib import Path
CFG = json.loads(Path("/content/ops_config.json").read_text())
run_root = Path(CFG["run_root"])
out = run_root / "out"
out.mkdir(parents=True, exist_ok=True)
source = run_root / "src" / "source"
sys.path.insert(0, str(source / "scripts"))
from ops_mirror import mirror_tree
dest = Path(CFG["drive_project"]) / "runs" / CFG["run_id"]
log_path = out / "run.log"
command = CFG["entry"].replace("{OUT}", str(out))
env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OPS_RUN_ID": CFG["run_id"],
       "OPS_MIRROR_DEST": str(dest)}
return_code = None
try:
    with log_path.open("w") as log:
        process = subprocess.Popen(command, shell=True, cwd=source, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        return_code = process.wait()
finally:
    (out / "ops_run.json").write_text(json.dumps({**CFG, "return_code": return_code}, indent=2))
    mirror_tree(out, dest)
print("RUN_DONE return_code", return_code, "->", dest)
if return_code != 0:
    raise RuntimeError(f"entry failed with {return_code}; log mirrored to {dest}")
''')
    cells = [header, c1, c2, c3]
    for index, item in enumerate(cells):
        item["id"] = f"cell-{index}"  # nbformat 4.5 requires an id on every cell
    return {"cells": cells, "metadata": {
        "accelerator": "GPU" if gpu else "None",
        "colab": {"gpuType": gpu_type, "provenance": [], **({} if latest else {"runtime_attributes": {"runtime_version": runtime_version}})} if gpu and not local_root
        else {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--number", required=True, type=int)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--preflight")
    parser.add_argument("--pip", action="append", default=[])
    parser.add_argument("--secret", action="append", default=[], help="Colab secret to pass to the job")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--pip-constraint", action="append", default=[], help="pin for pip install, like pip -c")
    parser.add_argument("--pip-uninstall", action="append", default=[], help="remove after installing")
    parser.add_argument("--gpu-type", default="T4", help="Colab's accelerator in the notebook's metadata and header")
    parser.add_argument("--torch-index", help="PyTorch wheel index whose CUDA build the jobs need, like https://download.pytorch.org/whl/cu128")
    parser.add_argument("--runtime-version", default="2026.07", help="Colab's runtime version in the metadata and header; 'latest' leaves it out")
    parser.add_argument("--local-runtime", metavar="PATH", help="for a Colab local runtime: the folder on that machine that stands for Drive's project folder, like /workspace/LLM2FINAL")
    args = parser.parse_args()
    config = json.loads((ROOT / "ops_config.json").read_text())
    notebook = build(args.name, args.entry, args.preflight, args.pip, not args.no_gpu, config, tuple(args.secret),
                     tuple(args.pip_constraint), tuple(args.pip_uninstall), args.gpu_type, args.torch_index, args.runtime_version, args.local_runtime)
    path = ROOT / "notebooks" / f"{args.number:03d}_colab_{args.name}.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
