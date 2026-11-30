"""Data preparation refuses partial or malformed data, and records a manifest."""
import io
import json
import tarfile

import pytest

from rig.prepare_data import EXPECTED, main


def fake_notebook_export(folder, dev=997, devtest=1012, conv=1503):
    folder.mkdir(parents=True, exist_ok=True)
    pair = lambda p, i: {"id": f"{p}_{i}", "eng_Latn": f"sentence {i}", "tam_Taml": f"வாக்கியம் {i}"}
    json.dump({"dev": [pair("flores_dev", i) for i in range(dev)],
               "devtest": [pair("flores_devtest", i) for i in range(devtest)]},
              open(folder / "flores_eng_tam.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump([pair("in22conv", i) for i in range(conv)], open(folder / "in22conv_eng_tam.json", "w", encoding="utf-8"),
              ensure_ascii=False)


def test_from_notebook_writes_files_and_manifest(tmp_path):
    fake_notebook_export(tmp_path / "nb")
    main(["--from-notebook", str(tmp_path / "nb"), "--out", str(tmp_path / "data")])
    manifest = json.loads((tmp_path / "data" / "MANIFEST.json").read_text())
    for name in ["flores_dev.jsonl", "flores_devtest.jsonl", "in22conv_test.jsonl"]:
        assert manifest["files"][name]["rows"] == EXPECTED[name]
        assert len((tmp_path / "data" / name).read_text(encoding="utf-8").splitlines()) == EXPECTED[name]


def test_wrong_row_count_is_refused(tmp_path):
    fake_notebook_export(tmp_path / "nb", conv=1500)
    with pytest.raises(SystemExit):
        main(["--from-notebook", str(tmp_path / "nb"), "--out", str(tmp_path / "data")])


def test_flores_from_tarball(tmp_path):
    tar_path = tmp_path / "flores200_dataset.tar.gz"
    with tarfile.open(tar_path, "w:gz") as t:
        for split, n in [("dev", 997), ("devtest", 1012)]:
            for lang, text in [("eng_Latn", "line"), ("tam_Taml", "வரி")]:
                data = "".join(f"{text} {i}\n" for i in range(n)).encode()
                info = tarfile.TarInfo(f"flores200_dataset/{split}/{lang}.{split}")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    main(["--flores-tarball", str(tar_path), "--out", str(tmp_path / "data")])
    first = json.loads((tmp_path / "data" / "flores_devtest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first == {"id": "flores_devtest_1", "eng_Latn": "line 0", "tam_Taml": "வரி 0"}
