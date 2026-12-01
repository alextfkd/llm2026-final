#!/usr/bin/env python3
"""The training rows of the final submission's two models, and the records of the first stage's folder, to the owner's own Hugging Face
account as a private dataset. Runs on Colab (CPU) from a bundle; the owner runs it.

Usage (from the generated notebook):
    python scripts/hfrows_job.py --out {OUT}
    python scripts/hfrows_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-12-01_HFPUB.md. The training jobs read their rows from Google Drive (LLM2FINAL/data/<pack>/<commit>/), under names
the code holds fixed, so the repository alone cannot train anything. This job sends those files at the paths the jobs read them from: a
reader puts them at the same paths of a Drive of their own and the fixed names and hashes still hold. Only the files a training reads are
sent (rows, manifest, done): never the saved searches, the review file or anything else of a pack. The first stage's weights go to a
model repository of their own (scripts/hfupload21_job.py); what goes here from that folder is its two small records, the experiment's id
and the merged files' hashes, which the second stage checks before it starts.

Nothing of a row is printed or written to {OUT}: names, sizes and hashes only. The repository is made private; making it public is the
owner's own step.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import hfupload_job  # noqa: E402
import hfupload21_job  # noqa: E402,F401  Adds sft21_squad to the upload's tables.
import hfupload24_job  # noqa: E402,F401  Adds sft_hop8 to the upload's tables.
from cv01_job import STAGE, log, write_json  # noqa: E402
from sft01_common import DONE, MERGED_DONE, ROWS  # noqa: E402
from sft01_eval import sha256_of  # noqa: E402
from sft12_common import SFT11_DATA_COMMIT  # noqa: E402
from sft17_common import MANIFEST  # noqa: E402
from sft21_common import FIRST, JAQUAD, JSQUAD, KEY_FILE  # noqa: E402
from sft24_common import ARM as HOP_ARM, DATA as HOP_DATA  # noqa: E402

REPO = "llm2026-final-training-rows"
CODE = "https://github.com/alextfkd/llm2026-final"
HOP_COMMIT = "b035bde86671"  # The bundle whose run wrote Drive data/sft24/<commit>/ (run sft24hop_20261129T170544Z): sft_hop8's rows.
PACK_FILES = (ROWS, MANIFEST, DONE)
README = "README.md"
KEPT_BY_HUB = (".gitattributes",)
# Each folder under Drive LLM2FINAL/: the files sent, what they are, and the arm whose README names their sources.
SENT = (
    (f"data/sft11/{SFT11_DATA_COMMIT}", PACK_FILES, "The second stage's rows of the answer model (14,876): a question, ten retrieved chunks, an evidence line, "
                                                    "and the answer with its chunk id.", "sft11_more"),
    (f"data/{JAQUAD[0]}/{JAQUAD[1]}", PACK_FILES, "The first stage's rows from JaQuAD (21,924): a question over ten passages with made-up chunk ids.", None),
    (f"data/{JSQUAD[0]}/{JSQUAD[1]}", PACK_FILES, "The first stage's rows from JSQuAD (12,001), made the same way.", None),
    (f"data/{HOP_DATA}/{HOP_COMMIT}", (ROWS, DONE), "The query generation model's rows (832): a question, eight retrieved chunks, and the bridge entity and "
                                                    "query to write (or the empty answer).", HOP_ARM),
    (f"weights/sft01/{FIRST}", (KEY_FILE,), "The first stage's experiment id (hashes only).", None),
    (f"weights/sft01/{FIRST}/merged", (MERGED_DONE,), "The first stage's merged files' hashes and the settings of its training. The weights themselves are in "
                                                      f"the model repository {hfupload_job.repo_name(FIRST)}.", None),
)
SOURCES_OF = {f"data/{JAQUAD[0]}/{JAQUAD[1]}": hfupload_job.ARMS[FIRST][:1], f"data/{JSQUAD[0]}/{JSQUAD[1]}": hfupload_job.ARMS[FIRST][1:]}


def sent_names() -> list:
    return [f"{folder}/{name}" for folder, names, _, _ in SENT for name in names]


def sources_of(folder: str, arm: str | None) -> tuple:
    return hfupload_job.ARMS[arm] if arm else SOURCES_OF.get(folder, ())


def readme() -> str:
    table = "\n".join(f"| `{folder}/` | {', '.join(f'`{name}`' for name in names)} | {what} |" for folder, names, what, _ in SENT)
    lines = dict.fromkeys(hfupload_job.SOURCES[name] for folder, _, _, arm in SENT for name in sources_of(folder, arm))
    sources = "\n".join(f"- {line}" for line in lines)
    return ("---\nlicense: cc-by-sa-4.0\nlanguage:\n- ja\n---\n"
            f"# {REPO}\n\n"
            "The training rows of the two models fine-tuned for the final task of the LLM course 2 2026 "
            f"({hfupload_job.repo_name(HOP_ARM)}, the query generation model, and {hfupload_job.repo_name(hfupload21_job.TRAINED_FROM_IT)}, the answer model), "
            f"with the records of the answer model's first training stage. The code that made and trained on them is at {CODE}.\n\n"
            "## Files\n"
            "The files are at the paths the training jobs read them from, under `LLM2FINAL/` of a Google Drive. Put them at the same paths, "
            f"and the first stage's weights (the model repository {hfupload_job.repo_name(FIRST)}) into `weights/sft01/{FIRST}/merged/`: "
            "the folder names and hashes the code holds fixed then match.\n\n"
            "| folder | files | what |\n|---|---|---|\n"
            f"{table}\n\n"
            "Every row was made on Colab by mechanical rules, from the datasets below and the chunk set distributed for the course. "
            "The jobs that made them never read the course's test questions. Nobody has read the rows.\n\n"
            f"## Sources and licences\n{sources}\n- {hfupload_job.CHUNKS}\n")


def stage(drive: Path, local: Path) -> dict:
    """The files to send, copied to the local disk at the same paths; each one's size and hash. Stops if a pack is unfinished or a file is missing."""
    missing = [name for name in sent_names() if not (Path(drive) / name).is_file()]
    if missing:
        raise RuntimeError(f"engineering 失敗: Drive にないファイルがある: {missing}")
    if local.exists():
        shutil.rmtree(local)
    files = {}
    for name in sent_names():
        source, target = Path(drive) / name, local / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if target.stat().st_size != source.stat().st_size or not target.stat().st_size:
            raise RuntimeError(f"engineering 失敗: 写したファイルの大きさが違うか、空である: {name}")
        files[name] = {"size": target.stat().st_size, "sha256": sha256_of(target)}
        log("写した:", name, files[name]["size"], "バイト")
    return files


def check_remote(api, repo_id: str, revision: str, local: Path) -> dict:
    """The repository at the revision holds exactly the files sent, each the same as on the local disk."""
    wanted = [*sent_names(), README]
    siblings = {sibling.rfilename: sibling for sibling in api.dataset_info(repo_id, revision=revision, files_metadata=True).siblings}
    extra = sorted(set(siblings) - set(wanted) - set(KEPT_BY_HUB))
    missing = sorted(set(wanted) - set(siblings))
    wrong = []
    for name in sorted(set(wanted) & set(siblings)):
        sibling, path = siblings[name], local / name
        digest = hfupload_job.lfs_sha256(sibling)
        same = digest == sha256_of(path) if digest else sibling.blob_id == hfupload_job.git_blob_sha1(path)
        if sibling.size != path.stat().st_size or not same:
            wrong.append(name)
    if extra or missing or wrong:
        raise RuntimeError(f"上げたものが手元と違う: 余計 {extra} / 足りない {missing} / 中身が違う {wrong}")
    return {"files": {name: siblings[name].size for name in wanted}}


def upload(out: Path, work: Path, drive: Path, api) -> dict:
    STAGE["name"] = "行と記録を写す"
    local = Path(work) / "hfrows"
    files = stage(drive, local)
    (local / README).write_text(readme(), encoding="utf-8")
    who = api.whoami()
    if not hfupload_job.can_write(who):
        raise RuntimeError("HF_WRITE_TOKEN に書き込みの権限がない")
    repo_id = f"{who['name']}/{REPO}"
    STAGE["name"] = "アップロード"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(local), commit_message="HFPUB training rows")
    info = api.dataset_info(repo_id)
    record = {"repo_id": repo_id, "revision": info.sha, "private": info.private, "files": files}
    write_json(out / "upload.json", {**record, "verified": False})
    log("上げた:", repo_id, "revision", info.sha, "/ 非公開" if info.private else "/ 公開になっている")
    STAGE["name"] = "上げたものを読み直す"
    record["remote"] = check_remote(api, repo_id, info.sha, local)
    write_json(out / "upload.json", {**record, "verified": True})
    return record


def smoke(out: Path, api) -> None:
    """The README and the list of files, and the write token, before anything is copied or sent."""
    out.mkdir(parents=True, exist_ok=True)
    text, names = readme(), sent_names()
    used = [hfupload_job.SOURCES[name] for folder, _, _, arm in SENT for name in sources_of(folder, arm)]
    checks = {"readme": all(line in text for line in (*used, hfupload_job.CHUNKS, "cc-by-sa-4.0", CODE)) and all(folder in text for folder, _, _, _ in SENT),
              "sources": len(used) >= 8,
              "names": len(names) == len(set(names)) == 13 and not any(part in name for name in names for part in ("searched", "review", "conflict", "repro"))}
    if not all(checks.values()):
        raise RuntimeError(f"合成データでの確認に失敗: {checks}")
    who = api.whoami()
    if not hfupload_job.can_write(who):
        raise RuntimeError("HF_WRITE_TOKEN に書き込みの権限がない（Write のトークンを作り直す）")
    write_json(out / "smoke_ok.json", {"checks": checks, "can_write": True})
    log("確認した: 書き込みのトークンが使える")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[hfrows]"
    import huggingface_hub
    from huggingface_hub import HfApi
    write = os.environ.get("HF_WRITE_TOKEN")
    if not write:
        raise RuntimeError("HF_WRITE_TOKEN がない（Colab の鍵アイコンに登録し、この notebook からのアクセスを有効にする）")
    log("huggingface_hub", huggingface_hub.__version__)
    api = HfApi(token=write)
    if args.smoke:
        smoke(args.out, api)
        return 0
    drive = Path(os.environ["OPS_MIRROR_DEST"]).parents[1]
    record = upload(args.out, args.out.parent / "work", drive, api)
    log("上げたファイル:", len(record["files"]), "個と README。合わせて", sum(item["size"] for item in record["files"].values()), "バイト")
    log("完了（公開にするのは本人。Hugging Face のリポジトリの Settings から）")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
