#!/usr/bin/env python3
"""One merged arm (SFT01's, SFT03's, SFT04's, SFT05's, SFT06's, SFT07's or RL01's) to the user's own Hugging Face account, as a private model. Runs on Colab from a bundle; the user runs it (rule 6.1).

Usage (from the generated notebook):
    python scripts/hfupload_job.py --arm sft_wiki --out {OUT}
    python scripts/hfupload_job.py --arm sft_wiki --smoke --out {OUT}/smoke

The rules ask a trained model to be on Hugging Face by 11/30 17:00 and kept there until the results; public or private
is free, and its README names the base model and each dataset's source, licence and changes (the dataset list).
Before anything is sent, the job checks the merged files on Drive weights/sft01/<arm>/merged/ (SFT03's, SFT04's, SFT05's and SFT07's arms live there too; SFT06's
sft_hop, the retrieval writer, lives in weights/sft06/, and RL01's rl1 in weights/rl01/) against the training's
record, that every file but the weights is the base model's own file at its pinned revision (config and chat template
unchanged), and that the weights hold the base's tensors under the same names, dtypes and shapes (the same structure).
It then sends those files and a README with HF_WRITE_TOKEN to <user>/<repo>, private. merged.json, the training's
record with its settings, is never sent (rule 6.9). Last, it reads the repository back at the new revision: no file
more or less, every file's size and hash, and whether HF_READ_TOKEN, the token the run notebooks read with, can see it.
{OUT}/upload.json holds the line for configs/derived_models.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
from cv01_job import STAGE, log, write_json  # noqa: E402
from sft01_common import ARMS as SFT01_ARMS, BASE_FILES, BASE_MODEL, BASE_REVISION, MERGED_DONE, merged_folder  # noqa: E402
from sft03_common import ARMS as SFT03_ARMS  # noqa: E402
from sft04_common import ARMS as SFT04_ARMS  # noqa: E402
from sft05_common import ARMS as SFT05_ARMS  # noqa: E402
from sft06_common import ARM as SFT06_ARM  # noqa: E402
from sft07_common import ARMS as SFT07_ARMS, SFT_JEM as SFT07_JEM, SOURCES as SFT07_SOURCES  # noqa: E402
from sft10_common import FOLDER as SFT10_FOLDER, SFT07_ARM as SFT10_START  # noqa: E402
from sft11_common import FOLDER as SFT11_FOLDER  # noqa: E402
from sft12_common import ARMS as SFT12_NAMES  # noqa: E402
from sft13_common import FOLDER as SFT13_FOLDER  # noqa: E402
from sft14_common import ARMS as SFT14_NAMES  # noqa: E402
from sft16_common import ARMS as SFT16_NAMES  # noqa: E402
from sft17_common import JSQUAD_SOURCE as SFT17_JSQUAD, NEAR_SOURCE as SFT17_NEAR  # noqa: E402
from sft18_common import FOLDER as SFT18_FOLDER  # noqa: E402
from sft19_common import ARMS as SFT19_NAMES  # noqa: E402
from sft20_common import FOLDER as SFT20_FOLDER  # noqa: E402
from sft21_common import SECOND as SFT21_FOLDER  # noqa: E402
from sft22_common import ARMS as SFT22_NAMES  # noqa: E402
from rl01_common import ARM as RL01_ARM, READER as RL01_READER, SOURCES as RL01_SOURCES  # noqa: E402
from rl02_common import FOLDER as RL02_FOLDER, ROUNDS as RL02_ROUNDS, arm_of as rl02_arm  # noqa: E402
from sft01_eval import copy_merged, sha256_of  # noqa: E402

SFT06_ARMS = {SFT06_ARM: ("jemhopqa_hop", "niilc_hop")}  # The retrieval writer: JEMHopQA's two-step and comparison rows, NIILC's one-step rows.
# SFT07's new rows come from both of SFT05's packs (AWQA01's and AWQA02's questions); a row's own source names only its form.
SFT07_UPLOAD = {arm: (*SFT07_JEM, *SFT07_SOURCES) for arm in SFT07_ARMS}
# RL01's rl1 starts from sft_jem, so its README names sft_jem's rows, then the questions of the reinforcement learning.
RL01_ARMS = {RL01_ARM: (*SFT01_ARMS[RL01_READER], *RL01_SOURCES)}
# RL02's rounds continue rl1 on RL01's questions: the same sources.
RL02_ARMS = {rl02_arm(round_): RL01_ARMS[RL01_ARM] for round_ in range(1, RL02_ROUNDS + 1)}
ARMS = {**SFT01_ARMS, **SFT03_ARMS, **SFT04_ARMS, **SFT05_ARMS, **SFT06_ARMS, **SFT07_UPLOAD, **RL01_ARMS, **RL02_ARMS}  # Each arm and the sources of its rows.
CARD_OF = {**{arm: "SFT01" for arm in SFT01_ARMS}, **{arm: "SFT03" for arm in SFT03_ARMS}, **{arm: "SFT04" for arm in SFT04_ARMS}, **{arm: "SFT05" for arm in SFT05_ARMS}, SFT06_ARM: "SFT06",
           **{arm: "SFT07" for arm in SFT07_ARMS}, RL01_ARM: "RL01", **{arm: "RL02" for arm in RL02_ARMS}}
WEIGHTS_OF = {SFT06_ARM: "sft06", RL01_ARM: "rl01", **{arm: RL02_FOLDER for arm in RL02_ARMS}}  # Drive weights/<folder>/<arm>/merged/; every other arm is in weights/sft01/.
PURPOSE = {SFT06_ARM: "It is the retrieval writer: given the question and five retrieved chunks, it names the bridge entity and writes a search query with it. "
                      "It writes no answer; the answers come from another model.\n\n",
           RL01_ARM: "It was trained in two steps on the data below: supervised fine-tuning, then reinforcement learning, in which answers the model itself wrote "
                     "to auto-wiki-qa questions were rewarded for the right answer and the right source chunk.\n\n"}
PURPOSE.update({arm: PURPOSE[RL01_ARM].replace("reinforcement learning,", "reinforcement learning in rounds,") for arm in RL02_ARMS})
# SFT10's sft10_pair (weights/sft01/sft10_pair_r1/) learns sft7_hint's rows and new rows in the same form from the same two packs: the same sources.
SFT10_ARMS = {SFT10_FOLDER: SFT07_UPLOAD[SFT10_START]}
ARMS.update(SFT10_ARMS)
CARD_OF.update({arm: "SFT10" for arm in SFT10_ARMS})
SFT11_ARMS = {SFT11_FOLDER: SFT07_UPLOAD[SFT10_START]}  # The same datasets as sft7_hint and sft10_pair: more rows of auto-wiki-qa.
ARMS.update(SFT11_ARMS)
CARD_OF.update({arm: "SFT11" for arm in SFT11_ARMS})
SFT12_ARMS = {arm: SFT07_UPLOAD[SFT10_START] for arm in SFT12_NAMES}  # The same datasets again: more questions of JEMHopQA and NIILC (the CV's own).
ARMS.update(SFT12_ARMS)
CARD_OF.update({arm: "SFT12" for arm in SFT12_ARMS})
SFT13_ARMS = {SFT13_FOLDER: SFT07_UPLOAD[SFT10_START]}  # sft10_pair's own rows once more: the same datasets, no new one.
ARMS.update(SFT13_ARMS)
CARD_OF.update({arm: "SFT13" for arm in SFT13_ARMS})
SFT14_ARMS = {arm: SFT07_UPLOAD[SFT10_START] for arm in SFT14_NAMES}  # A second pass on sft12_fold's or sft11_more's own rows: the same datasets, no new one.
ARMS.update(SFT14_ARMS)
CARD_OF.update({arm: "SFT14" for arm in SFT14_ARMS})
SFT16_ARMS = {arm: SFT07_UPLOAD[SFT10_START] for arm in SFT16_NAMES}  # sft11_more's own rows with the materials in the opposite order (and a note in the prompt): the same datasets, no new one.
ARMS.update(SFT16_ARMS)
CARD_OF.update({arm: "SFT16" for arm in SFT16_ARMS})
SFT18_ARMS = {SFT18_FOLDER: (*SFT07_UPLOAD[SFT10_START], SFT17_NEAR)}  # sft11_more's weights, trained on JaQuAD's paragraphs recombined into made-up tens and on its own rows again.
ARMS.update(SFT18_ARMS)
CARD_OF.update({arm: "SFT18" for arm in SFT18_ARMS})
# The last training: the same datasets as sft18_jq (sft11_more's and JaQuAD), more rows; the duo arms also learn JSQuAD's rows made the same way.
SFT19_ARMS = {arm: (*SFT18_ARMS[SFT18_FOLDER], *((SFT17_JSQUAD,) if SFT19_NAMES[arm][1] in ("duo", "full") else ())) for arm in SFT19_NAMES}
ARMS.update(SFT19_ARMS)
CARD_OF.update({arm: "SFT19" for arm in SFT19_ARMS})
SFT20_ARMS = {SFT20_FOLDER: SFT07_UPLOAD[SFT10_START]}  # sft11_more's own rows with the chunk id in the evidence line: the same datasets, no new one.
ARMS.update(SFT20_ARMS)
CARD_OF.update({arm: "SFT20" for arm in SFT20_ARMS})
SFT21_ARMS = {SFT21_FOLDER: (*SFT18_ARMS[SFT18_FOLDER], SFT17_JSQUAD)}  # One-hop rows first (JaQuAD, JSQuAD), then sft11_more's rows: the datasets of SFT19's full mix.
ARMS.update(SFT21_ARMS)
CARD_OF.update({arm: "SFT21" for arm in SFT21_ARMS})
SFT22_ARMS = {arm: SFT21_ARMS[SFT21_FOLDER] for arm in SFT22_NAMES}  # Another second stage on SFT21's first-stage weights: SFT21's datasets.
ARMS.update(SFT22_ARMS)
CARD_OF.update({arm: "SFT22" for arm in SFT22_ARMS})

WEIGHTS = next(name for name in BASE_FILES if name.endswith(".safetensors"))
README = "README.md"
SENT = (*BASE_FILES, README)
KEPT_BY_HUB = (".gitattributes",)
BY_SA = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"
BY_SA_3 = "CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/)"  # JaQuAD's own licence file.
JSQUAD = f"JSQuAD, a part of JGLUE (https://github.com/yahoojapan/JGLUE), is licensed under {BY_SA}. Modified: filtered and reformatted for training."
JAQUAD = f"JaQuAD (https://github.com/SkelterLabsInc/JaQuAD) is licensed under {BY_SA_3}. Modified: filtered and reformatted for training."
RULE_ROWS = ("Two-article questions made by mechanical rules from the chunk set distributed for the course (below), with no language model: "
             "which of two people was born first, whether two people come from the same prefecture, and the birth date or birthplace "
             "of a work's author or singer, each answer and source chunk taken from the chunks' opening sentences.")
# The dataset list's own form: source, licence and link, and what was changed.
SOURCES = {
    "niilc": f"NIILC QA (https://github.com/mynlp/niilc-qa) is licensed under {BY_SA}. Modified: filtered and reformatted for training.",
    "awqa": f"cl-nagoya/auto-wiki-qa (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) is licensed under {BY_SA}. "
            "Modified: filtered and reformatted for training.",
    "jemhopqa": f"JEMHopQA (https://github.com/aiishii/JEMHopQA) is licensed under {BY_SA}. "
                "Modified: filtered and reformatted for training, with contexts written from its derivations.",
    "multi_core": RULE_ROWS,
    "multi_more": RULE_ROWS,
    "jsquad_core": JSQUAD,
    "jsquad_more": JSQUAD,
    "jaquad_core": JAQUAD,
    "jaquad_more": JAQUAD,
    SFT17_NEAR: JAQUAD.replace("filtered and reformatted for training", "filtered, its paragraphs recombined into sets of ten with made-up ids, and reformatted for training"),
    SFT17_JSQUAD: JSQUAD.replace("filtered and reformatted for training", "filtered, its paragraphs recombined into sets of ten with made-up ids, and reformatted for training"),
    "awqa_mx": f"cl-nagoya/auto-wiki-qa (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) is licensed under {BY_SA}. "
               "Modified: filtered and reformatted for training.",  # The same line as `awqa`, so a README names the dataset once.
    "jemhopqa_hop": f"JEMHopQA (https://github.com/aiishii/JEMHopQA) is licensed under {BY_SA}. "
                    "Modified: filtered and reformatted for training; the target names and queries, and the contexts of the rows whose bridge the search did not show, "
                    "were written from its derivations by fixed rules.",
    "niilc_hop": f"NIILC QA (https://github.com/mynlp/niilc-qa) is licensed under {BY_SA}. Modified: filtered and reformatted for training (rows whose target is empty).",
    "awqa_nemo": f"cl-nagoya/auto-wiki-qa-nemotron (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa-nemotron) is licensed under {BY_SA}. "
                 "Modified: matched to the chunk set by rule, filtered and reformatted for training.",
}
CHUNKS = f"The chunk set distributed for the course, from Japanese Wikipedia, is licensed under {BY_SA}. Its chunks are the contexts of the training prompts."


def repo_name(arm: str) -> str:
    return "llm2026-final-" + arm.replace("_", "-")


def readme(arm: str) -> str:
    """No setting of the training: the rules forbid sharing hyperparameter values (6.9)."""
    sources = "\n".join(f"- {line}" for line in dict.fromkeys(SOURCES[name] for name in ARMS[arm]))
    return (f"---\nbase_model: {BASE_MODEL}\nlanguage:\n- ja\n---\n# {repo_name(arm)}\n\n"
            f"{BASE_MODEL} (https://huggingface.co/{BASE_MODEL}, Apache-2.0), fine-tuned with LoRA and merged back into its own weights, "
            "for the final task of the LLM course 2 2026. The architecture, the config and the chat template are the base model's, unchanged.\n\n"
            f"{PURPOSE.get(arm, '')}"
            f"## Training data\n{sources}\n- {CHUNKS}\n")


def tensors_of(path: Path) -> dict:
    """The safetensors header: each tensor's dtype and shape, without reading the weights."""
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    return {name: (info["dtype"], list(info["shape"])) for name, info in header.items() if name != "__metadata__"}


def base_tensors(api) -> dict:
    found = api.get_safetensors_metadata(BASE_MODEL, revision=BASE_REVISION).files_metadata[WEIGHTS]
    return {name: (info.dtype, list(info.shape)) for name, info in found.tensors.items()}


def check_against_base(folder: Path, api, download) -> dict:
    """The same model as the base but for the weights' values: the rules keep the structure, and the config but its inference settings."""
    others = [name for name in BASE_FILES if name != WEIGHTS]
    changed = [name for name in others if sha256_of(folder / name) != sha256_of(Path(download(name)))]
    if changed:
        raise RuntimeError(f"元のモデルと違うファイルがある（config と chat template は変えない）: {changed}")
    ours, base = tensors_of(folder / WEIGHTS), base_tensors(api)
    if ours != base:
        names = sorted(set(ours) ^ set(base)) or sorted(name for name in ours if ours[name] != base[name])
        raise RuntimeError(f"重みの構造が元のモデルと違う: {names[:5]}")
    return {"same_files": others, "tensors": len(ours)}


def git_blob_sha1(path: Path) -> str:
    """The id Hugging Face shows for a file kept in git rather than LFS."""
    digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def lfs_sha256(sibling) -> str | None:
    lfs = getattr(sibling, "lfs", None)
    if not lfs:
        return None
    return lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)


def check_remote(api, repo_id: str, revision: str, folder: Path) -> dict:
    """The repository at the revision holds exactly the files sent, each the same as on the local disk."""
    siblings = {sibling.rfilename: sibling for sibling in api.model_info(repo_id, revision=revision, files_metadata=True).siblings}
    extra = sorted(set(siblings) - set(SENT) - set(KEPT_BY_HUB))
    missing = sorted(set(SENT) - set(siblings))
    wrong = []
    for name in sorted(set(SENT) & set(siblings)):
        sibling, path = siblings[name], folder / name
        digest = lfs_sha256(sibling)
        same = digest == sha256_of(path) if digest else sibling.blob_id == git_blob_sha1(path)
        if sibling.size != path.stat().st_size or not same:
            wrong.append(name)
    if extra or missing or wrong:
        raise RuntimeError(f"上げたものが手元と違う: 余計 {extra} / 足りない {missing} / 中身が違う {wrong}")
    return {"files": {name: siblings[name].size for name in SENT}}


def read_check(reader, repo_id: str, revision: str) -> dict:
    """Whether the run notebooks' token can see the private model."""
    if reader is None:
        return {"ok": False, "why": "HF_READ_TOKEN がない"}
    try:
        reader.model_info(repo_id, revision=revision)
    except Exception as error:  # noqa: BLE001  Any refusal means the run notebook could not load it.
        return {"ok": False, "why": type(error).__name__}
    return {"ok": True}


def can_write(whoami: dict) -> bool:
    """False only when the token surely cannot write: a read token, or a fine-grained one with no repo.write."""
    token = (whoami.get("auth") or {}).get("accessToken") or {}
    role = token.get("role")
    if role == "read":
        return False
    if role == "fineGrained":
        grants = token.get("fineGrained") or {}
        scoped = [permission for scope in grants.get("scoped") or [] for permission in scope.get("permissions") or []]
        return "repo.write" in scoped + list(grants.get("global") or [])
    return True


def upload(arm: str, out: Path, work: Path, weights_root: Path, api, reader, download) -> dict:
    STAGE["name"] = "統合したモデルを写す"
    local = copy_merged(merged_folder(weights_root, arm), Path(work) / f"hfupload_{arm}")  # Every file against the training's record.
    (local / MERGED_DONE).unlink()  # The training's settings never leave (rule 6.9).
    STAGE["name"] = "元のモデルと比べる"
    base = check_against_base(local, api, download)
    log("元のモデルと比べた:", base["tensors"], "個の重み、ほかのファイルは同じ")
    (local / README).write_text(readme(arm), encoding="utf-8")
    who = api.whoami()
    if not can_write(who):
        raise RuntimeError("HF_WRITE_TOKEN に書き込みの権限がない")
    repo_id = f"{who['name']}/{repo_name(arm)}"
    STAGE["name"] = "アップロード"
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(local), allow_patterns=list(SENT), commit_message=f"{CARD_OF[arm]} {arm}")
    info = api.model_info(repo_id)
    record = {"arm": arm, "repo_id": repo_id, "revision": info.sha, "private": info.private, "base_check": base,
              "derived_models_entry": {repo_id: {"base": BASE_MODEL, "revision": info.sha}}}
    write_json(out / "upload.json", {**record, "verified": False})
    log("上げた:", repo_id, "revision", info.sha, "/ 非公開" if info.private else "/ 公開になっている")
    STAGE["name"] = "上げたものを読み直す"
    record["remote"] = check_remote(api, repo_id, info.sha, local)
    record["read_token"] = read_check(reader, repo_id, info.sha)
    write_json(out / "upload.json", {**record, "verified": True})
    return record


def smoke(out: Path, api) -> None:
    """The helpers on a made-up file, and the write token, before anything is copied or sent."""
    out.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}).encode()
    probe = out / "probe.safetensors"
    probe.write_bytes(struct.pack("<Q", len(header)) + header + bytes(12))
    text = out / "probe.txt"
    text.write_bytes(b"hello\n")
    checks = {"header": tensors_of(probe) == {"w": ("BF16", [2, 3])},
              "git_blob": git_blob_sha1(text) == "ce013625030ba8dba906f756967f9e9ca394464a",
              "readme": all(name in readme(arm) for arm in ARMS for name in ("Qwen/Qwen3.5-0.8B", "CC BY-SA 4.0", CHUNKS, *(SOURCES[source] for source in ARMS[arm])))}
    if not all(checks.values()):
        raise RuntimeError(f"合成データでの確認に失敗: {checks}")
    who = api.whoami()
    if not can_write(who):
        raise RuntimeError("HF_WRITE_TOKEN に書き込みの権限がない（Write のトークンを作り直す）")
    write_json(out / "smoke_ok.json", {"checks": checks, "can_write": True})
    log("確認した: 書き込みのトークンが使える")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[hfupload]"
    import huggingface_hub
    from huggingface_hub import HfApi, hf_hub_download
    write, read = os.environ.get("HF_WRITE_TOKEN"), os.environ.get("HF_READ_TOKEN")
    if not write:
        raise RuntimeError("HF_WRITE_TOKEN がない（Colab の鍵アイコンに登録し、この notebook からのアクセスを有効にする）")
    log("huggingface_hub", huggingface_hub.__version__)
    api = HfApi(token=write)
    if args.smoke:
        smoke(args.out, api)
        return 0
    drive = Path(os.environ["OPS_MIRROR_DEST"]).parents[1]

    def download(name: str) -> str:
        return hf_hub_download(BASE_MODEL, name, revision=BASE_REVISION, token=read or write)

    record = upload(args.arm, args.out, args.out.parent / "work", drive / "weights" / WEIGHTS_OF.get(args.arm, "sft01"), api, HfApi(token=read) if read else None, download)
    log("configs/derived_models.json に書く行:", json.dumps(record["derived_models_entry"], ensure_ascii=False))
    if record["read_token"]["ok"]:
        log("HF_READ_TOKEN で読めた。提出の notebook から読み込める")
    else:
        log("注意: HF_READ_TOKEN では読めない:", record["read_token"]["why"], "/ Read のトークンか、このリポジトリを読める権限が要る")
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
