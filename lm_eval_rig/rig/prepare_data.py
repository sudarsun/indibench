"""Prepare the translation data our task YAMLs read: data/*.jsonl, one sentence pair per line.

Usage (pick one):
    python -m rig.prepare_data --download                      # FLORES-200 tarball + IN22-Conv + IN22-Gen
    python -m rig.prepare_data --from-notebook /content/drive/MyDrive/agaram_repro/data
                                                               # reuse the Agaram notebook's prepared data
                                                               # (FLORES + IN22-Conv; add --in22-gen for IN22-Gen)

Output files (fields: id, eng_Latn, tam_Taml), and the counts they must have:
    flores_dev.jsonl       997   few-shot demonstrations for every translation task
    flores_devtest.jsonl  1012
    in22conv_test.jsonl   1503
    in22gen_test.jsonl    1024
plus data/MANIFEST.json: source, row count and sha256 of every file. Each run copies the manifest into
its provenance, so a result can always be tied to the exact data it used.

FLORES comes from the original 2022 FLORES-200 release (not FLORES+, whose sentences were later revised),
because that is what the published Agaram/Sarvam numbers used. IN22 is gated on Hugging Face: accept the
terms at huggingface.co/datasets/ai4bharat/IN22-Conv and IN22-Gen, and log in (HF_TOKEN) first.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from rig.common import DATA_DIR, sha256_file, write_json

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
EXPECTED = {"flores_dev.jsonl": 997, "flores_devtest.jsonl": 1012,
            "in22conv_test.jsonl": 1503, "in22gen_test.jsonl": 1024}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    for r in rows:   # alignment sanity: no empty side, every pair has an id
        if not (r.get("id") and r.get("eng_Latn", "").strip() and r.get("tam_Taml", "").strip()):
            raise ValueError(f"bad row in {path.name}: {r}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"duplicate ids in {path.name}")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "eng_Latn": r["eng_Latn"], "tam_Taml": r["tam_Taml"]},
                               ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- sources

def flores_from_tarball(tarball: Path, workdir: Path) -> dict[str, list[dict]]:
    if not (workdir / "flores200_dataset").exists():
        with tarfile.open(tarball) as t:
            t.extractall(workdir, filter="data")      # "data" filter: refuse unsafe paths inside the archive

    def lines(lang, split):
        hits = glob.glob(str(workdir / "**" / f"{lang}.{split}"), recursive=True)
        assert len(hits) == 1, f"expected one {lang}.{split}, found {hits}"
        return [l.rstrip("\n") for l in open(hits[0], encoding="utf-8")]

    out = {}
    for split in ("dev", "devtest"):
        en, ta = lines("eng_Latn", split), lines("tam_Taml", split)
        assert len(en) == len(ta), f"{split}: {len(en)} English vs {len(ta)} Tamil lines"
        out[split] = [{"id": f"flores_{split}_{i + 1}", "eng_Latn": e, "tam_Taml": t} for i, (e, t) in enumerate(zip(en, ta))]
    return out


def in22_from_hub(repo: str, prefix: str) -> list[dict]:
    """IN22 on the Hub is one wide table: one column per language. Column and id names are detected, not assumed."""
    from datasets import load_dataset
    ds = load_dataset(repo)
    split = list(ds.keys())[0]
    t = ds[split]
    cols = t.column_names

    def col(code):
        for c in (code, f"sentence_{code}"):
            if c in cols:
                return c
        raise KeyError(f"{repo}: no column for {code}; columns are {cols}")

    en, ta = col("eng_Latn"), col("tam_Taml")
    rows = []
    for i, r in enumerate(t):
        if "doc_id" in cols and "sent_id" in cols:
            rid = f"{prefix}_{r['doc_id']}_{r['sent_id']}"
        elif "id" in cols:
            rid = f"{prefix}_{r['id']}"
        else:
            rid = f"{prefix}_{i}"
        rows.append({"id": rid, "eng_Latn": r[en], "tam_Taml": r[ta]})
    print(f"{repo}: split '{split}', {len(rows)} rows, columns {en}/{ta}")
    return rows


def from_notebook(nb_data: Path) -> dict[str, list[dict]]:
    """The translation notebook saved flores_eng_tam.json ({dev, devtest}) and in22conv_eng_tam.json (list)."""
    flores = json.load(open(nb_data / "flores_eng_tam.json", encoding="utf-8"))
    conv = json.load(open(nb_data / "in22conv_eng_tam.json", encoding="utf-8"))
    return {"flores_dev.jsonl": flores["dev"], "flores_devtest.jsonl": flores["devtest"], "in22conv_test.jsonl": conv}


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download FLORES-200 and load IN22-Conv / IN22-Gen from the Hub")
    ap.add_argument("--flores-tarball", type=Path, help="use an already-downloaded flores200_dataset.tar.gz")
    ap.add_argument("--from-notebook", type=Path, help="the agaram_repro/data folder from the translation notebook")
    ap.add_argument("--in22-gen", action="store_true", help="also load IN22-Gen from the Hub (with --from-notebook)")
    ap.add_argument("--out", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)
    if not (args.download or args.from_notebook or args.flores_tarball):
        ap.error("choose --download, --flores-tarball or --from-notebook")

    args.out.mkdir(parents=True, exist_ok=True)
    files: dict[str, tuple[list[dict], str]] = {}

    if args.from_notebook:
        for name, rows in from_notebook(args.from_notebook).items():
            files[name] = (rows, f"Agaram translation notebook export ({args.from_notebook})")
    if args.download or args.flores_tarball:
        tarball = args.flores_tarball or (args.out / "flores200_dataset.tar.gz")
        if not tarball.exists():
            print(f"downloading {FLORES_URL}")
            urllib.request.urlretrieve(FLORES_URL, tarball)
        fl = flores_from_tarball(tarball, args.out / "_raw")
        files["flores_dev.jsonl"] = (fl["dev"], f"FLORES-200 original release ({FLORES_URL})")
        files["flores_devtest.jsonl"] = (fl["devtest"], f"FLORES-200 original release ({FLORES_URL})")
    if args.download:
        files["in22conv_test.jsonl"] = (in22_from_hub("ai4bharat/IN22-Conv", "in22conv"), "huggingface: ai4bharat/IN22-Conv")
    if args.download or args.in22_gen:
        files["in22gen_test.jsonl"] = (in22_from_hub("ai4bharat/IN22-Gen", "in22gen"), "huggingface: ai4bharat/IN22-Gen")

    manifest_path = args.out / "MANIFEST.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {"files": {}}
    for name, (rows, source) in files.items():
        want = EXPECTED[name]
        if len(rows) != want:
            raise SystemExit(f"{name}: expected {want} rows, got {len(rows)} — refusing to write a partial dataset")
        path = args.out / name
        write_jsonl(path, rows)
        manifest["files"][name] = {"rows": len(rows), "sha256": sha256_file(path), "source": source}
        print(f"wrote {path}  ({len(rows)} rows)")
    manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(manifest_path, manifest)

    missing = [n for n in EXPECTED if not (args.out / n).exists()]
    if missing:
        print(f"\nnot yet prepared: {missing} — tasks that need them will be recorded as errors until they are.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
