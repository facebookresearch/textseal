# Copyright (c) Meta Platforms, Inc. and affiliates.

"""TextSeal2 paper scripts: records store a fingerprint of their key, and runs made under another key are refused."""

import json

import pytest

from textseal.analysis.textseal2 import detect, generate
from textseal.analysis.textseal2.common import SECRET, key_hash


def _write_shard(out_dir, config, records):
    folder = out_dir / "eli5" / records[0]["kind"] / config
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "shard0000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def test_resume_refuses_records_made_under_another_secret(tmp_path):
    item = dict(dataset="eli5", kind="det", scheme="residj", rho=0.9, ndraft=8, row=0, ans=0, seed=0)
    dist = dict(item, kind="dist", row=3)
    _write_shard(tmp_path, "residj_rho0.9_n8", [dict(item, key_hash=key_hash(SECRET))])
    _write_shard(tmp_path, "residj_rho0.9_n8", [dict(dist, key_hash=key_hash(generate.answer_secret(3)))])
    assert generate.done_items(tmp_path, 0) == {generate.item_id(item), generate.item_id(dist)}

    # Records written before they stored a key_hash were generated under the old default key 42.
    _write_shard(tmp_path, "residj_rho0.9_n8", [item])
    with pytest.raises(SystemExit, match="key_hash None"):
        generate.done_items(tmp_path, 0)
    _write_shard(tmp_path, "residj_rho0.9_n8", [dict(item, key_hash=key_hash(42))])
    with pytest.raises(SystemExit, match=f"key_hash {key_hash(42)}, expected {key_hash(SECRET)}"):
        generate.done_items(tmp_path, 0)

    # The key does not change unwatermarked text, so such runs resume without one.
    (tmp_path / "eli5" / "det" / "residj_rho0.9_n8" / "shard0000.jsonl").unlink()
    _write_shard(tmp_path, "noneb_n8", [dict(item, scheme="noneb", rho=0.0)])
    assert len(generate.done_items(tmp_path, 0)) == 2


def test_records_store_no_key_in_clear():
    assert key_hash(SECRET) != str(SECRET) and len(key_hash(SECRET)) == 16
    assert key_hash(SECRET) == key_hash(SECRET) != key_hash(42)


def test_detection_refuses_runs_made_under_another_secret():
    detect.check_secret("run", [{"key_hash": key_hash(SECRET)}, {"key_hash": key_hash(SECRET)}])
    with pytest.raises(SystemExit, match=f"key_hash {key_hash(42)}"):
        detect.check_secret("run", [{"key_hash": key_hash(SECRET)}, {"key_hash": key_hash(42)}])
    with pytest.raises(SystemExit, match="key_hash None"):
        detect.check_secret("run", [{"ids": [1, 2, 3]}])
