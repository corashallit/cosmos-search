"""run_selection resumes from per-slice files (release day 2026-12-02: a whole-sky Abbe run outlived its task)."""
import pandas as pd

from cosmos_search.slow import select


class _Table:
    def __init__(self, df):
        self.df = df

    def to_pandas(self):
        return self.df


class _Tap:
    def __init__(self):
        self.calls = []

    def query(self, q, cache=False):
        self.calls.append(q)
        lo = int(q.split(":")[1])
        return _Table(pd.DataFrame({"SOURCE_ID": [lo + 1, lo + 2]}, dtype="int64"))


def test_run_selection_writes_each_slice_and_skips_slices_already_written(tmp_path):
    ranges = [(5523079113735745920, 5523079113735745920 + 9), (2 ** 62, 2 ** 62 + 9)]
    query = lambda cuts, r: f"slice:{r[0]}"  # noqa: E731
    tap = _Tap()
    sel, failed = select.run_selection(tap, None, ranges, workers=1, log=lambda s: None, query=query,
                                       parts_dir=tmp_path / "parts")
    assert not failed and len(tap.calls) == 2
    assert sorted((tmp_path / "parts").glob("*.parquet")) == sorted(
        tmp_path / "parts" / f"{r[0]}.parquet" for r in ranges)
    tap2 = _Tap()
    sel2, _ = select.run_selection(tap2, None, ranges, workers=1, log=lambda s: None, query=query,
                                   parts_dir=tmp_path / "parts")
    assert tap2.calls == []
    assert sel2["source_id"].dtype == "int64"
    assert sorted(sel2["source_id"]) == sorted(sel["source_id"]) == sorted(
        [5523079113735745921, 5523079113735745922, 2 ** 62 + 1, 2 ** 62 + 2])
