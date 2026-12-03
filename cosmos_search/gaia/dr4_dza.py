"""Gaia DR4 epoch photometry from the DZA mirror (Deutsches Zentrum für Astrophysik): HEALPix tiles, each a TAR
archive of Parquet files, read with the same code as ESA's bulk files (`gaia.dr4_bulk`).

    python -m cosmos_search.gaia.dr4_dza tiles [--ids ids.parquet]                # how many tiles and GB
    python -m cosmos_search.gaia.dr4_dza inspect --out DIR [--tile T | --ids ids.parquet]
    python -m cosmos_search.gaia.dr4_dza pull --out DIR --select ids.parquet [--tiles-for-select] \\
        [--random-share S] [--workers 2] [--shard i/n] [--limit N] [--durable DIR]
    python scripts/slow_search.py pass --dza ...                                   # every star, tile by tile

DZA serves every DR4 table except the performance-verification ones as bulk downloads only: no ADQL and no single
stars (checked 2026-12-03, while ESA's DataLink was down). EpochPhotometry is 6,589 GiB (7.07 TB) in 1,788 tiles
of varying HEALPix level (median 3.4 GB, largest 17 GB). `manifest.json` gives each tile's size in GiB (the
portal labels it GB; tile 5211, "2.811", is 3,018,280,960 bytes) and `healpix-tiles-min-max-source-id.csv` its
source_id range, both on the portal; the files themselves are served on port 1095, which the cloud sessions' proxy
does not carry, so downloads run on kore or another machine with direct access.

Measured from kore on 2026-12-03 (tile 5211, 14 Parquet files, one row per transit with exactly the draft's
columns, `dr4_check.file_report` without problems): one stream gave 1.2 to 1.4 MB/s, so a 3 GB tile took 35 to 44
minutes and reading it 5 s. The 35 stars of that tile also fetched from ESA's DataLink matched in every band:
the same number of epochs, the same first and last times, medians equal to float32 rounding. At that rate the
whole table is about two months on one stream; how the rate scales with streams is not measured.

`inspect` downloads one tile, reports the download speed, the archive's members and `dr4_check.file_report` on its
first Parquet file (columns, star order, times, zero point, the reader on the first rows), then deletes it. Run it
before any long pull. `pull` keeps the transits of chosen stars like `dr4_bulk pull`: one light-curve Parquet per
tile plus a done-marker, so a stopped run resumes. With --tiles-for-select only the tiles holding selected stars
are fetched (for a list spread over the sky that is nearly all of them).

Manners: DZA asks users to keep requests reasonable; its own download scripts cap curl at 25 MB/s per file with 5
retries. Here each tile is one stream at no more than --rate bytes/s (default 25 MB/s), a dropped connection
resumes with a byte range, at most --workers tiles (default 2) download at once, and each tile is deleted as soon
as it is read, so disk use stays near --workers tiles plus one extracted file each.
"""

import argparse
import io
import json
import shutil
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import requests

from cosmos_search.net import get_client
from cosmos_search.net.blind import check_blind

from . import dr3_pass, dr4_bulk

PORTAL = "https://gaia.dzastro.de/"
BASE = "https://xrootd01.desrc.tudastro.de:1095/data-gaia/"
TABLE = "EpochPhotometry"
RATE = 25e6
WORKERS = 2
# DZA asks for no contact details, so requests to it carry a plain User-Agent rather than the project client's
# (which names the project and its contact address).
HEADERS = {"User-Agent": f"python-requests/{requests.__version__}"}


def tile_url(tile, table=TABLE, base=BASE):
    return f"{base.rstrip('/')}/tiles/{table}/{table}-{tile}.tar"


def tiles_from(manifest, ranges, table=TABLE, base=BASE):
    """Tile records sorted by first source_id, from the portal's manifest (dict) and source_id ranges (DataFrame with
    region, min_source_id, max_source_id). `size` is the manifest's figure (GiB, to three decimals) in bytes."""
    sizes = manifest[table]["tile"]
    r = ranges.assign(tile=ranges["region"].astype(str).str.replace("region=", "", regex=False))
    r = r[r["tile"].isin(sizes)].sort_values("min_source_id")
    return [{"kind": "dza", "name": f"dza-{t}", "tile": t, "url": tile_url(t, table, base),
             "size": round(float(sizes[t]) * 2**30), "min_source_id": int(lo), "max_source_id": int(hi)}
            for t, lo, hi in zip(r["tile"], r["min_source_id"].astype("int64"), r["max_source_id"].astype("int64"))]


def load_tiles(table=TABLE, client=None, portal=PORTAL, base=BASE):
    """The table's tiles as listed on the portal (two small files over ordinary HTTPS)."""
    client = client or get_client()
    manifest = client.get(portal + "manifest.json", headers=HEADERS).json()
    text = client.get(portal + "healpix-tiles-min-max-source-id.csv", headers=HEADERS).text
    ranges = pd.read_csv(io.StringIO(text), dtype={"region": str, "min_source_id": "int64", "max_source_id": "int64"})
    return tiles_from(manifest, ranges, table, base)


def tile_index(source_ids, tiles):
    """Index into `tiles` (sorted by min_source_id) of each source_id, -1 where no tile's range holds it."""
    lo = np.array([t["min_source_id"] for t in tiles], np.int64)
    hi = np.array([t["max_source_id"] for t in tiles], np.int64)
    ids = np.asarray(source_ids, np.int64)
    k = np.searchsorted(lo, ids, side="right") - 1
    ok = (k >= 0) & (ids <= hi[np.clip(k, 0, None)])
    return np.where(ok, k, -1)


def tiles_for(source_ids, tiles):
    """The tiles holding any of the source_ids, with `n_selected` added, in tile order."""
    k = tile_index(source_ids, tiles)
    counts = np.bincount(k[k >= 0], minlength=len(tiles))
    return [{**t, "n_selected": int(c)} for t, c in zip(tiles, counts) if c]


def fetch(url, dest, rate=RATE, client=None, attempts=6, chunk=1 << 20, log=None):
    """Download url to dest in one stream at no more than `rate` bytes/s. A dropped connection resumes with a byte
    range (or starts over if the server ignores ranges). Returns (bytes, seconds)."""
    check_blind()
    client = client or get_client()
    dest = Path(dest)
    dest.unlink(missing_ok=True)
    t_start, err = time.monotonic(), None
    for attempt in range(attempts):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {**HEADERS, "Range": f"bytes={have}-"} if have else dict(HEADERS)
        try:
            resp = client.get(url, stream=True, headers=headers)
            try:
                if have and resp.status_code == 416:  # nothing left to send
                    return have, time.monotonic() - t_start
                resp.raise_for_status()
                if have and resp.status_code != 206:
                    have = 0
                expected = int(resp.headers.get("Content-Length", -1))
                n, t0 = 0, time.monotonic()
                with open(dest, "ab" if have else "wb") as fh:
                    for block in resp.iter_content(chunk):
                        fh.write(block)
                        n += len(block)
                        ahead = n / rate - (time.monotonic() - t0)
                        if ahead > 0:
                            time.sleep(ahead)
            finally:
                resp.close()
            if expected >= 0 and n != expected:
                raise OSError(f"{url}: got {n} of {expected} bytes")
            return dest.stat().st_size, time.monotonic() - t_start
        except Exception as exc:  # noqa: BLE001 - retried; the last error is raised below
            err = exc
            if log:
                log(f"{url}: attempt {attempt + 1} failed: {exc!r}"[:300])
            time.sleep(min(10 * 2 ** attempt, 300))
    dest.unlink(missing_ok=True)
    raise OSError(f"{url}: {attempts} attempts failed") from err


def parquet_members(tar_path, workdir):
    """(member name, local Path) for each Parquet file in the TAR, extracted one at a time under our own name (the
    archive's paths are never used on disk) and deleted once the caller moves on."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        k = 0
        for m in tf:
            if not (m.isfile() and m.name.endswith(".parquet")):
                continue
            dest = workdir / f"{Path(tar_path).stem}-{k:05d}.parquet"
            k += 1
            with tf.extractfile(m) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 24)
            try:
                yield m.name, dest
            finally:
                dest.unlink(missing_ok=True)


def tar_listing(tar_path):
    """Name and size of every member (the TAR's index only)."""
    with tarfile.open(tar_path, "r:*") as tf:
        return [{"name": m.name, "bytes": m.size, "type": "file" if m.isfile() else "other"} for m in tf]


def iter_tile_lightcurves(tar_path, workdir, select=None, random_share=0.0, keep_all=False, stars=30_000):
    """Light curves (epoch.SCHEMA) of the kept stars of one downloaded tile, member by member (see
    `dr4_bulk.iter_rows` for memory)."""
    for _, path in parquet_members(tar_path, workdir):
        yield from dr4_bulk.iter_lightcurves(path, select, random_share, keep_all, stars)


@contextmanager
def download_slot(lock_dir, slots=WORKERS, poll=5.0):
    """Hold one of `slots` download slots shared through file locks in lock_dir by every process on the machine, so
    many workers can score while only a few download."""
    import fcntl

    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    while True:
        for k in range(slots):
            fh = open(lock_dir / f"download-{k}.lock", "w")  # noqa: SIM115 - held across the yield
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                continue
            try:
                yield k
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            return
        time.sleep(poll)


@contextmanager
def downloaded(info, tmp, rate=RATE, slots=WORKERS, log=None):
    """(TAR path, (bytes, seconds)) of one tile in tmp while the caller reads it; the TAR and anything extracted
    under tmp/<name> are deleted afterwards, also on errors."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tar = tmp / f"{info['name']}.tar"
    try:
        with download_slot(tmp / "slots", slots):
            dr4_bulk.check_space(tmp, info.get("size"))
            stats = fetch(info["url"], tar, rate, log=log)
        yield tar, stats
    finally:
        tar.unlink(missing_ok=True)
        shutil.rmtree(tmp / info["name"], ignore_errors=True)


def process_tile(info, out, select_path=None, random_share=0.0, keep_all=False, durable=None, rate=RATE,
                 slots=WORKERS, stars=30_000):
    """Download one tile, keep the chosen stars, write their light curves (epoch.SCHEMA) and a done-marker."""
    out = Path(out)
    t0 = time.time()
    dest = out / "lightcurves" / f"{info['name']}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    select = dr4_bulk._load_select(select_path)
    meta = {b"source_file": info["url"].encode(), b"select": (str(select_path) if select_path else "").encode(),
            b"random_share": str(random_share).encode(), b"keep_all": str(bool(keep_all)).encode()}
    with downloaded(info, tmp, rate, slots) as (tar, (n_bytes, t_dl)):
        pieces = iter_tile_lightcurves(tar, tmp / info["name"], select, random_share, keep_all, stars)
        n_stars, n_rows = dr4_bulk._write_lightcurves(pieces, dest, meta)
    rec = {"name": info["name"], "url": info["url"], "bytes": n_bytes, "stars_kept": n_stars, "rows": n_rows,
           "download_s": round(t_dl, 1), "mb_per_s": round(n_bytes / 1e6 / t_dl, 1) if t_dl else None,
           "seconds": round(time.time() - t0, 1), "worker_peak_rss_gb": dr4_bulk.peak_rss_gb()}
    if durable:
        dr3_pass._publish({"lightcurves": dest}, Path(durable), info["name"], rec)
    else:
        done = out / "done" / f"{info['name']}.json"
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps(rec) + "\n")
    return rec


def pull(out, tiles, select=None, random_share=0.0, durable=None, workers=WORKERS, shard=(0, 1), limit=None,
         rate=RATE, log=print):
    """Every tile in this shard that is not done yet. Returns the number of failures."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if not (select or random_share > 0):
        raise ValueError("choose stars: select or random_share")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mine = [t for t in tiles if dr3_pass.in_shard(t["name"], shard)]
    todo = [t for t in mine if not dr4_bulk.is_done(t["name"], out, durable)][:limit]
    log(f"{len(tiles)} tiles, {len(mine)} in shard {shard[0]}/{shard[1]}, {len(todo)} to do "
        f"({sum(t['size'] for t in todo) / 1e9:.1f} GB)")
    failures, done_bytes, t0 = 0, 0, time.time()
    with ProcessPoolExecutor(workers) as pool, (out / "manifest.jsonl").open("a") as fh:
        futures = {pool.submit(process_tile, t, out, select, random_share, False, durable, rate, workers): t
                   for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                rec = fut.result()
                done_bytes += rec["bytes"]
            except Exception as exc:  # noqa: BLE001 - retried on the next run
                failures += 1
                rec = {"name": t["name"], "error": repr(exc)}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            log(f"[{i}/{len(todo)}] {done_bytes / 1e6 / max(time.time() - t0, 1e-9):.1f} MB/s {rec}")
    return failures


def inspect(out, tile=None, ids=None, rate=RATE, keep=False, client=None, log=print):
    """Download one tile (the named one, else the smallest holding any of `ids`, else the median-size tile), then
    report speed, members and `dr4_check.file_report` of its first Parquet file. Writes out/inspect-<tile>.json."""
    from . import dr4_check

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = load_tiles(client=client)
    if tile is not None:
        pick = next(t for t in tiles if t["tile"] == str(tile))
    elif ids is not None:
        pick = min(tiles_for(ids, tiles), key=lambda t: t["size"])
    else:
        pick = sorted(tiles, key=lambda t: t["size"])[len(tiles) // 2]
    tar = out / f"{pick['name']}.tar"
    log(f"tile {pick['tile']}: {pick['size'] / 1e9:.2f} GB from {pick['url']}")
    dr4_bulk.check_space(out, pick["size"])
    rep = {"tile": pick}
    try:
        n, secs = fetch(pick["url"], tar, rate, client, log=log)
        rep.update(bytes=n, download_s=round(secs, 1), mb_per_s=round(n / 1e6 / secs, 1) if secs else None)
        log(f"downloaded {n / 1e9:.2f} GB in {secs:.0f} s")
        members = tar_listing(tar)
        rep["members"] = {"n": len(members), "parquet": sum(m["name"].endswith(".parquet") for m in members),
                          "first": members[:5], "bytes": sum(m["bytes"] for m in members)}
        for name, path in parquet_members(tar, out / "extract"):
            rep["first_parquet"] = name
            rep["file_report"] = dr4_check.file_report(path)
            if ids is not None:
                lc = dr4_bulk.read_kept(path, select=pa.array(np.asarray(ids, np.int64)))
                rep["selected_rows_in_first_file"] = lc.num_rows
            break
    finally:
        if not keep:
            tar.unlink(missing_ok=True)
        shutil.rmtree(out / "extract", ignore_errors=True)
    (out / f"inspect-{pick['tile']}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return rep


def _ids(path):
    return pd.read_parquet(path, columns=["source_id"])["source_id"].astype("int64").to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cosmos_search.gaia.dr4_dza", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiles", help="tiles of the table, or of the stars in --ids, with sizes")
    t.add_argument("--ids", help="Parquet with source_id")
    t.add_argument("--table", default=TABLE)
    i = sub.add_parser("inspect", help="download one tile, report speed and format, delete it")
    i.add_argument("--out", required=True)
    i.add_argument("--tile")
    i.add_argument("--ids", help="pick the smallest tile holding any of these stars")
    i.add_argument("--keep", action="store_true", help="keep the TAR afterwards")
    p = sub.add_parser("pull", help="stream tiles into a light-curve cache")
    p.add_argument("--out", required=True)
    p.add_argument("--select", help="Parquet with source_id: stars to keep")
    p.add_argument("--tiles-for-select", action="store_true", help="fetch only tiles holding selected stars")
    p.add_argument("--random-share", type=float, default=0.0)
    p.add_argument("--durable")
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--shard", type=dr3_pass._shard, default=(0, 1))
    p.add_argument("--limit", type=int)
    for q in (i, p):
        q.add_argument("--rate", type=float, default=RATE, help="bytes/s per tile (DZA's scripts use 25 MB/s)")
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)
    if a.cmd == "tiles":
        tiles = load_tiles(a.table)
        rep = {"table": a.table, "tiles": len(tiles), "gb": round(sum(x["size"] for x in tiles) / 1e9, 1)}
        if a.ids:
            ids = _ids(a.ids)
            sel = tiles_for(ids, tiles)
            rep.update(stars=len(ids), stars_in_tiles=int((tile_index(ids, tiles) >= 0).sum()),
                       tiles_needed=len(sel), gb_needed=round(sum(x["size"] for x in sel) / 1e9, 1))
        print(json.dumps(rep, indent=1))
        return 0
    if a.cmd == "inspect":
        rep = inspect(a.out, a.tile, _ids(a.ids) if a.ids else None, a.rate, a.keep, log=log)
        print(json.dumps({k: rep.get(k) for k in ("tile", "bytes", "download_s", "mb_per_s", "members")},
                         indent=1, default=str))
        return 1 if rep.get("file_report", {}).get("problems") else 0
    tiles = load_tiles()
    if a.tiles_for_select:
        if not a.select:
            ap.error("--tiles-for-select needs --select")
        tiles = tiles_for(_ids(a.select), tiles)
    return 1 if pull(a.out, tiles, a.select, a.random_share, a.durable, a.workers, a.shard, a.limit, a.rate,
                     log) else 0


if __name__ == "__main__":
    sys.exit(main())
