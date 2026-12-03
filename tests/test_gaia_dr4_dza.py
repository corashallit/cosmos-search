import io
import json
import shutil
import tarfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_gaia_dr4_bulk import bulk_file

from cosmos_search.gaia import dr4_dza

MANIFEST = {"EpochPhotometry": {"full": 0.3, "tile": {"000": 0.1, "0010": 0.2, "A1": 0.05}}}
RANGES = pd.DataFrame({"region": ["region=000", "region=0010", "region=A1", "region=Z9"],
                       "min_source_id": [100, 5_000, 2**62, 9 * 10**18],
                       "max_source_id": [4_000, 9_000, 2**62 + 10, 9 * 10**18 + 1]})


def tiles():
    return dr4_dza.tiles_from(MANIFEST, RANGES)


def test_tiles_from_manifest_and_ranges_sorted_with_urls_and_sizes():
    t = tiles()
    assert [x["tile"] for x in t] == ["000", "0010", "A1"]  # Z9 is not in the table's manifest
    assert t[1]["url"] == ("https://xrootd01.desrc.tudastro.de:1095/data-gaia/tiles/EpochPhotometry/"
                           "EpochPhotometry-0010.tar")
    assert t[1]["size"] == round(0.2 * 2**30) and t[1]["name"] == "dza-0010"  # GiB in the manifest
    assert t[2]["min_source_id"] == 2**62  # 19-digit ids stay exact


def test_tile_index_and_tiles_for():
    t = tiles()
    ids = np.array([100, 4_000, 4_001, 6_000, 2**62 + 3, 2**62 + 11, 7], np.int64)
    assert dr4_dza.tile_index(ids, t).tolist() == [0, 0, -1, 1, 2, -1, -1]
    got = dr4_dza.tiles_for(ids, t)
    assert [(x["tile"], x["n_selected"]) for x in got] == [("000", 2), ("0010", 1), ("A1", 1)]


def tile_tar(tmp_path, ids_per_file=((99, 7), (12345,))):
    """A DZA-shaped tile: a TAR holding Parquet files under a directory, plus a non-Parquet member and a member whose
    name tries to leave the extraction directory."""
    src = tmp_path / "src"
    src.mkdir()
    tar = tmp_path / "EpochPhotometry-0010.tar"
    with tarfile.open(tar, "w") as tf:
        for k, ids in enumerate(ids_per_file):
            p = bulk_file(src / f"part-{k}.parquet", ids=ids)
            tf.add(p, arcname=f"EpochPhotometry/region=0010/part-{k}.parquet")
        readme = b"not parquet"
        info = tarfile.TarInfo("EpochPhotometry/README.txt")
        info.size = len(readme)
        tf.addfile(info, io.BytesIO(readme))
        p = bulk_file(src / "evil.parquet", ids=(555,))
        tf.add(p, arcname="../evil.parquet")
    return tar


def test_parquet_members_extract_one_at_a_time_under_own_names(tmp_path):
    tar = tile_tar(tmp_path)
    work = tmp_path / "work"
    seen = []
    for name, path in dr4_dza.parquet_members(tar, work):
        assert path.parent == work and path.exists()
        assert len(list(work.iterdir())) == 1  # the previous member is gone
        seen.append((name, pq.read_metadata(path).num_rows))
    assert [n for n, _ in seen] == ["EpochPhotometry/region=0010/part-0.parquet",
                                    "EpochPhotometry/region=0010/part-1.parquet", "../evil.parquet"]
    assert not (tmp_path / "evil.parquet").exists() and list(work.iterdir()) == []


def fake_fetch(tar):
    def fetch(url, dest, rate=dr4_dza.RATE, client=None, **kw):
        shutil.copy(tar, dest)
        return dest.stat().st_size, 0.5
    return fetch


def test_process_tile_keeps_selected_stars_and_cleans_up(tmp_path, monkeypatch):
    tar = tile_tar(tmp_path)
    monkeypatch.setattr(dr4_dza, "fetch", fake_fetch(tar))
    sel = tmp_path / "sel.parquet"
    pq.write_table(pa.table({"source_id": pa.array([7, 12345, 8], pa.int64())}), sel)
    out = tmp_path / "out"
    info = tiles()[1]
    rec = dr4_dza.process_tile(info, out, select_path=str(sel))
    lc = pq.read_table(out / "lightcurves" / "dza-0010.parquet")
    assert sorted(set(lc["source_id"].to_pylist())) == [7, 12345]
    assert rec["stars_kept"] == 2 and rec["bytes"] == tar.stat().st_size
    assert json.loads((out / "done" / "dza-0010.json").read_text())["rows"] == lc.num_rows
    assert not (out / "tmp" / "dza-0010.tar").exists() and not (out / "tmp" / "dza-0010").exists()


def test_tile_is_deleted_when_reading_fails(tmp_path, monkeypatch):
    bad = tmp_path / "bad.tar"
    with tarfile.open(bad, "w") as tf:
        data = b"PAR1 not really"
        info = tarfile.TarInfo("x.parquet")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(dr4_dza, "fetch", fake_fetch(bad))
    out = tmp_path / "out"
    with pytest.raises(Exception):  # noqa: B017 - pyarrow's error type is not the point
        dr4_dza.process_tile(tiles()[0], out, random_share=1.0)
    assert not list((out / "tmp").glob("*.tar")) and not (out / "done").exists()


def test_download_slots_are_shared_through_lock_files(tmp_path):
    with dr4_dza.download_slot(tmp_path, slots=2) as a, dr4_dza.download_slot(tmp_path, slots=2) as b:
        assert {a, b} == {0, 1}
    with dr4_dza.download_slot(tmp_path, slots=2) as c:
        assert c == 0


class _Resp:
    def __init__(self, status, body, cut=None):
        self.status_code, self.body, self.cut = status, body, cut
        self.headers = {"Content-Length": str(len(body))}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(self.status_code)

    def iter_content(self, chunk):
        for i in range(0, len(self.body), 4):
            if self.cut is not None and i >= self.cut:
                raise ConnectionError("dropped")
            yield self.body[i:i + 4]

    def close(self):
        pass


class _Client:
    """Serves `data`; the first response drops after 8 bytes, later ones honour Range."""

    def __init__(self, data):
        self.data, self.calls = data, []

    def get(self, url, stream=True, headers=None):
        self.calls.append(dict(headers or {}))
        if len(self.calls) == 1:
            return _Resp(200, self.data, cut=8)
        start = int(headers["Range"].split("=")[1].rstrip("-")) if headers else 0
        return _Resp(206 if start else 200, self.data[start:])


def test_fetch_resumes_with_a_byte_range_after_a_drop(tmp_path, monkeypatch):
    monkeypatch.setattr(dr4_dza.time, "sleep", lambda s: None)
    data = bytes(range(50))
    c = _Client(data)
    n, _ = dr4_dza.fetch("https://x/t.tar", tmp_path / "t.tar", rate=1e12, client=c)
    assert n == 50 and (tmp_path / "t.tar").read_bytes() == data
    assert [h.get("Range") for h in c.calls] == [None, "bytes=8-"]
    assert all("mailto" not in h["User-Agent"] and "cosmos" not in h["User-Agent"] for h in c.calls)


def test_fetch_keeps_to_the_rate(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(dr4_dza.time, "sleep", slept.append)

    class C(_Client):
        def get(self, url, stream=True, headers=None):
            return _Resp(200, self.data)

    dr4_dza.fetch("https://x/t.tar", tmp_path / "t.tar", rate=10.0, client=C(bytes(40)))
    assert sum(slept) > 3.0  # 40 bytes at 10 bytes/s: about 4 s of waiting in all


def test_slow_search_reads_a_dza_tile_like_the_same_files_on_disk(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "slow_search", Path(__file__).resolve().parents[1] / "scripts" / "slow_search.py")
    ss = importlib.util.module_from_spec(spec)
    sys.modules["slow_search"] = ss
    spec.loader.exec_module(ss)

    tar = tile_tar(tmp_path)
    monkeypatch.setattr(dr4_dza, "fetch", fake_fetch(tar))
    a = {"out": str(tmp_path / "run"), "dza_rate": 25e6, "dza_downloads": 2, "chunk_stars": 20_000, "streams": 1}
    via_tile = pa.concat_tables(list(ss._chunks({**tiles()[1], "kind": "dza"}, a)))
    files = [tmp_path / "src" / f for f in ("part-0.parquet", "part-1.parquet", "evil.parquet")]
    via_files = pa.concat_tables([t for f in files for t in ss._chunks({"kind": "dr4", "name": f.stem, "local": str(f)}, a)])
    assert via_tile.equals(via_files) and sorted(set(via_tile["source_id"].to_pylist())) == [7, 99, 555, 12345]
    assert not list((tmp_path / "run" / "tmp").glob("*.tar"))
