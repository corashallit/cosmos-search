# Release day: order of work

Gaia DR4 becomes public on **2026-12-02 at about 12:00 CET** (11:00 UTC, 06:00 in Ontario). ESA's archive is
closed from 2026-11-25 12:00 CET until then. This page is the order of work for that day: what must be in place
before, the checks of the first hour, the run, and what to do when DR4 differs from what the code expects. Steps
are in dependency order; the only dates are ESA's. Nothing starts by itself: the day's work begins when Cora
writes in a thread (last section).

The search itself is described in [arms/slow-changes.md](arms/slow-changes.md); the routes to the light curves in
[infra/dr4-downloads.md](infra/dr4-downloads.md).

## What is known and what is not

| | Known | Not known until release |
|---|---|---|
| Tables and columns | Draft data model of 2026-06-26 (`configs/dr4/draft-data-model-2026-06-26.json`); every release-day query is held to it by `tests/test_releases.py` | Schema name (`gaiadr4` assumed), last-minute renames |
| Epoch photometry layout | One row per transit, float32 fluxes, flag words (`gaia/dr4.py`) | Whether bulk files exist, their partitioning, file sizes, row order |
| Routes | DataLink is confirmed by ESA (DR4 content page, 2026-09-14) | Bulk files on the CDN (approved plan, not announced); a mirror's table |
| Rejected epochs | The draft `epoch_photometry` has no column for epochs rejected by variability processing; `vari_epoch_flags` (DataLink) covers only sources that went through it | Whether DPAC adds one |

## Before the archive closes (2026-11-25)

| Item | State |
|---|---|
| DR3 light curves of the 2,849 watch-list stars (fading at DR3's end, G < 17), to compare with DR4's continuation | Saved 2026-11-10: `/mnt/project-files/release-day/dr3-reference/watchlist/` |
| DR3 light curves of 2,360 ordinary stars over G 6.7 to 20.9 from 60 sky regions, for the DR4-against-DR3 check | Saved 2026-11-10: `/mnt/project-files/release-day/dr3-reference/random/` |
| Known answers matched to Gaia (Boyajian's star, fading alerts, R CrB / UX Ori / DY Per stars) | Built 2026-11-11 on the AIP copy of the DR3 source table (`python -m cosmos_search.slow known --out known.parquet --mirror aip`; ESA's synchronous queries were refused for an hour): 985 stars, 967 matched. `/mnt/project-files/release-day/known.parquet`; the same table is in the fallback fetch list `/mnt/project-files/score-every-star/fallback/fallback_dr3.parquet` |
| DR3 per-star table (G, BP-RP, classes) for the 11.6 M DR3 stars with light curves | `/mnt/project-files/data/gaia-dr3-epoch/aux/` |
| All DR3 epoch photometry files | On kore (`~/cosmos-data`, 72.8 GB) |

## The day before

1. `main` is green and `python scripts/dr4_practice.py` passes in a fresh container (below).
2. `GAIA_USER` and `GAIA_PASSWORD` are set in the environment; the first archive call on release day logs in.
3. kore is on, awake and on mains power, with `~/cosmos-data/cosmos-search` at `main` and its environment
   reinstalled from it (`uv pip install -e '.[dev,plots]'`; on 2026-11-11 it lacked `healpy`, which only the
   population code imports).

## First hour

Each step gates the ones below it. A step that reports `problems` stops the run until fixed; `notes` are read and
the run goes on.

| # | Check | Command | If it fails |
|---|---|---|---|
| 1 | Is DR4 out, and by which routes | `python -m cosmos_search.gaia.dr4_routes --out routes.json` (exit code 3: no route answers yet) | Run it again later; nothing is scheduled |
| 2 | Tables and columns the queries name | `columns_missing` in `routes.json`, or `python -m cosmos_search.targets check --release dr4` | Edit `RELEASES["dr4"]` in `targets/releases.py` (one map for every query), re-run |
| 3 | One bulk file, smallest then largest | `python -m cosmos_search.gaia.dr4_bulk list`, then `python -m cosmos_search.gaia.dr4_check file KEY` | Column names: `ALIASES` / `COLUMNS` in `gaia/dr4.py`. Times outside DR4's span: `gaia_time_to_btjd`. Stars not contiguous: the reader sorts each file in memory, so lower `--workers` |
| 4 | First light curves through DataLink: Boyajian's star, the known answers, the DR3 reference stars | `python -m cosmos_search.gaia.dr4_datalink --ids LIST --out DL` | The response layout is new: `read_response` in `gaia/dr4_datalink.py` names the columns it found |
| 5 | DR4 against DR3 for the same stars | `python -m cosmos_search.gaia.dr4_check compare --dr4 DL/lightcurves --dr3 /mnt/project-files/release-day/dr3-reference/random/lightcurves.parquet` | No star in both: map ids through `dr3_neighbourhood` (`--id-map`). Flux scale or time offset: units or zero points differ from DR3's; fix the reader before anything is scored |
| 6 | Rejected epochs | Does `routes.json` list a `vari_epoch_flags` folder among the bulk files? Does step 3 report a rejection column? | Neither is expected. The scoring uses its own rule for bad epochs (below) |
| 7 | Class names | `SELECT phot_variable_best_class, COUNT(*) FROM gaiadr4.all_source_flags GROUP BY 1` | Update the eclipsing-binary class given to `slow_checks.py --skip-class` |
| 8 | Trend zero point | After the threshold sample is scored: `trend_offset_by_G`, `trend_offset_by_BP_RP` and `trend_offset_by_flux_excess` in `L/summary.json` (median trend in units of its error, by G magnitude, by colour, and by how much more BP and RP light a star has than its G light predicts, which is light from a neighbour), and the same by sky region | Measured against neighbouring stars (`median_trend_z_against_neighbours`) the median was 0.003 to 0.007 errors in every magnitude bin over all of DR3, and on DR3's Andromeda field within 0.013 errors in every colour range and within 0.006 in every range of flux excess; expect within about 0.02 in every range with a few hundred stars. Before that comparison an offset at G < 14 was +0.85 errors in DR3 and would be about +2.3 at DR4's precision, and stars with a flux excess above 0.02 sat at −0.1 to −0.25 errors (a false fade; `median_trend_z` says whether DR4 has it too); a bin or a range off zero has to be removed before thresholds are set |

Steps 1 to 3 need no science decision and take what the archive's load allows. Step 4 is the first data anyone
on the project sees: Boyajian's star has no light curve in DR3 and gets one in DR4.

## The run

By route, fastest first (`routes.json` says which exist):

1. **Bulk files.** Thresholds from a random share of the files, then every star scored as the files pass, split
   over machines with `--shard i/n`; each raw file is deleted once read:

   ```
   python scripts/slow_search.py pass --out S --dr4-bulk --files-share 0.002 --keep-lightcurves all
   python scripts/slow_release_thresholds.py --lightcurves S/lightcurves --out RULE --check-against prereg/rules/slow-v3
   python scripts/slow_search.py pass --out R --rule RULE --dr4-bulk [--shard i/n] [--durable DIR]
   python scripts/slow_search.py flag --run R --rule RULE --out L
   python scripts/slow_search.py cuts --run L
   ```

   Before the scoring pass, read `RULE/release.json`: the sample has to hold at least `stars_needed_for_20pct`
   quiet stars (25,000). With fewer, the thresholds' intervals are wide; raise `--files-share` and repeat the
   first two commands.

2. **A mirror's table, no bulk files**, or **DataLink only**: `scripts/slow_fallback.py` gives the order in which
   to pull light curves (the watch-list, the known answers, then the archive's own statistics), at 0.1 to 2.0
   light curves a second through DataLink (2,849 DR3 watch-list stars took 24 min on 2026-11-10, no failed call);
   check the other routes daily.

Then the reading of the lists, the checks per candidate, figures and the blind review:

```
python scripts/slow_checks.py --fading L/fading.parquet --lightcurves R/lightcurves --out L/checks --skip-still --skip-band --skip-class ECL --n 1000 --atlas-n 24     # go on when it prints that the files are written; it stays running for ATLAS
python scripts/slow_review.py files --checks L/checks --fading L/fading.parquet --lightcurves R/lightcurves --rule RULE --hosts S/lightcurves --out D
python scripts/slow_review.py launch --dir D          # arguments for scripts/stage_a_reviews.js (Workflow tool)
python scripts/stage_a_audit.py --transcripts <session>/subagents --prompts D/prompts --replies D/replies --out D/audit.json --reviewer prereg/reviewers/slow-cal-1.json
python -m cosmos_search.vetting commit --packets D/products.json --replies D/replies --vetter slow-cal-1 --batch D/batch --archive prereg/verdicts/<name> --audit D/audit.json --plan D/plan.json.age
git push
python scripts/slow_review.py table --dir D --checks L/checks        # D/reviewed.csv, the list to read; D/fakes.json
python scripts/slow_checks.py --fading L/fading.parquet --out L/checks --atlas-only --atlas-n 100 --ids D/reviewed.csv --ids-where shortlisted     # ATLAS for the shortlist, strongest first
```

**ATLAS answers about one star an hour.** Of the other surveys the checks read, ATLAS covers DR4's last 1.2 years
(it is read from 2018-10-26, before which its fluxes are unstable) and the years since over the whole sky, and
south of declination −30° the years since rest on it. Its service takes up to about 18.5 minutes of server time
per star in a queue shared by all its users, so one account gets through
about one star an hour, a few dozen a day (measured 2026-11-11, PR #99). ATLAS is therefore asked last, about the
strongest stars only, and no step waits for it:

- `--atlas-n 24` sends ATLAS the 24 strongest stars it covers (G 12.5 to 19), strongest first and two at a time,
  after `checks.csv` and every star's epochs from the other surveys are written. Build the review files as soon
  as the script prints that the files are written, and leave it running as a background job of a cloud session,
  which has the token (`ATLAS_TOKEN`). Never give `--atlas-n` on kore: ATLAS is run by the University of Hawaii,
  whose network blocked Cora's home address on 2026-11-10, and nothing on that address contacts it without her
  go-ahead. Without `--atlas-n` the script does not contact ATLAS at all.
- After each answer it rewrites `checks.csv` (`atlas_same`, `atlas_after`, and `same_years` and `after` with
  ATLAS among the surveys) and `surveys.parquet`. Stopping it (Ctrl-C or a TERM signal) loses nothing that is
  written and takes its unanswered requests off ATLAS's queue. If it ends early, the same line with
  `--atlas-only` in place of `--n 1000` carries on from the files in `L/checks` and fetches nothing else.
- The review files hold nothing from the other surveys, so the review does not use ATLAS. Once `D/reviewed.csv`
  exists, stop the first run and start the last command above: it sends the shortlisted stars ATLAS has not
  answered yet, strongest first, and their answers go into the same `checks.csv`. A star read before its answer
  arrives is read without one; south of −30° that leaves open whether its fade went on after Gaia's last visit.

The limit on how common steady fades are among FGK dwarfs, which is reported with or without a find
([arms/occurrence.md](arms/occurrence.md), "On DR4": first on the threshold sample, then on every star):

```
python scripts/slow_occurrence.py aux --sky 4 --schema gaiadr4 --out A        # the dwarfs' parallaxes and flux ratios, in sky slices
python scripts/slow_occurrence.py inject --lightcurves R/lightcurves --random-share 0.001 --aux A --rule RULE --out O
python scripts/slow_occurrence.py limit --stars R/summary --reference L/reference.parquet --aux A --injections O/injections --out O/limit
```

Each step is described in [arms/slow-changes.md](arms/slow-changes.md), "Release day, end to end". A pass
split over machines, each keeping its own `D`, runs the same steps per machine with `aux --within D/summary` and
three `part` rounds, then one `limit --parts` ([arms/occurrence.md](arms/occurrence.md), "A pass split over
machines").

**Planted fades.** `files` puts fakes of known answer among the stars' review files: 30, or 5% of the stars
where that is more, in quiet stars of the thresholds' sample (`--hosts S/lightcurves`, so keep S until the
review files are built). Which files are fakes is written only encrypted, and `table` opens it once the verdicts
are pushed. `D/fakes.json` then says how many the reviewer shortlisted. At least 20 of 30 (34 of 50) is
consistent with the calibration. With fewer, no star is set aside on that batch's verdicts: the list is read in
the checks' order with the verdict as a column ([vetting.md](vetting.md) §16). The review files hold nothing
from the other surveys the checks read, where a fake's host would be seen unchanged, and the eclipsing-binary
check stays beside each verdict in the table. A trial on DR3 (2026-11-11, one field) had 24 of 30 shortlisted.
Plan a batch at 15 thousand output tokens per review file, planted fades included: the trial's 31 reviews used
463 thousand and took 9 minutes, eight workflows at once.

**Launching the reviews.** The launcher hands every reviewer, before its task, the last message Cora typed in
the thread that launches them, when that thread's context holds one (found in the practice of 2026-11-10,
below; [vetting.md](vetting.md) §15, second amendment). A reviewer that has read a message about the release is
not the reviewer the calibration measured, and its review does not count. A message that reached the thread
through the coordinator is not handed on. So on release day:

1. Launch the reviews from a thread Cora has not typed in. The thread doing the day's work, which starts when
   Cora writes in it, asks the coordinator for a separate thread for the reviews. That thread needs D's
   `prompts/` and an empty `replies/` where it can reach them (D built under `/mnt/project-files/`, or those two
   copied there and the replies copied back). It also runs the audit, because the reviewers' transcripts are in
   the session that launched them, and hands back `audit.json` with the replies. It never needs the key.
   An answer of Cora's on a decision card counts as a message she typed, so that thread puts no card and no
   question to her until the last review has returned, and she writes nothing in it until then. The trial of
   2026-11-11 ran this way: the building thread's own launch was stopped by the check of step 2 after a card
   answer, and the separate thread's 31 reviews all counted. Its steps are in
   `/mnt/project-files/planted-trial/README.md`, which can be reused for the day's batch.
2. `scripts/stage_a_reviews.js` checks first: one small subagent reports whether anything precedes its task, and
   if something does the script stops with no review launched. Then launch from another thread, or from this
   one after its context has been summarized (in the practice, a launch after that was handed the task only).
3. The audit reads every transcript whatever the check said, and a review that was handed more than its task
   does not count. If the audit and the check disagree, launch one review, audit it, and launch the rest only
   when it counts. A wrong launch costs reviews, never a wrong verdict in the batch.
4. A session without the Workflow tool, whose agent loop runs outside the container (DR4's batch R300,
   2026-12-07, harness 2.1.337), writes no subagent transcript to disk. There the reviews were launched one per
   Agent call with the script's launch text verbatim, general-purpose, model `opus` (resolved to the adopted
   model) and the adopted effort: the route of the calibration slow-cal-1 itself. A small probe with the check's
   text went first. The transcripts were rebuilt from the session's event log (`list_events`, saved page by
   page) by `scripts/remote_transcripts.py` and audited as usual. The log has no per-turn effort (the launch's is
   recorded) and no final output count (`launches.json` estimates it from the hand-back request).

A review file longer than one Read returns (a token limit: DR4's files of 44 kB and more came back cut, DR3's of
at most 42 kB whole) is read by the reviewer in parts, with an offset. The audit counts a review whose Reads are
all of its own file and together show every line of it, then one Write; a review whose Reads miss lines does not
count, however many Reads it made (`scripts/stage_a_audit.py`).

Machines:

| Machine | What it has | Use |
|---|---|---|
| Cloud container (one per thread) | 4 cores, 15 GB memory, about 30 GB disk, 120 MB/s from ESA's CDN | The first pass, several containers each with its own `--shard i/n` |
| kore | 10 cores, 16 GB memory, 263 GiB free disk on 2026-11-11, after the practice files were deleted | One or more shards with 6 workers; where the kept light curves and summaries are stored. A session there starts when Cora says so in the thread that needs it |
| `/mnt/project-files/` | Shared by every thread, durable | Rules, thresholds, per-star summaries, lists, `routes.json`, first-hour reports |

Sizing from the practice runs (below): reading and converting takes 1.9 core-seconds per million transits in a
cloud container and 1.2 on kore, so DR4's 1.2 × 10¹¹ transits cost about 64 core-hours in the cloud, or 40 on
kore, before any scoring; the download is 7.2 TB, 17 h for one container's network. A worker needs about 1.2 GB
of memory per 1.4 million transits it holds (30,000 stars at DR3's sampling, about 15,000 at DR4's); six workers
on kore peaked at 1.33 GB each over all of DR3. Download, reading and scoring together cost 10 core-seconds per million
transits on kore (all of DR3 in 15.5 min with 6 workers), which is about 330 core-hours for DR4. That is an upper
figure: DR3's stars were selected as variable, and 14% of them got the full scoring against 4% of
the Andromeda field's ordinary stars.

## Practice run

`gaia/dr4_fake.py` builds files in DR4's expected layout from DR3 bulk files and serves them, a file listing and a
DataLink endpoint on localhost; `scripts/dr4_practice.py` points the release-day code at that and runs it
unchanged.

```
python -m cosmos_search.gaia.dr4_fake build --out FAKE --m31 --random 60 --keep-dr3     # or --dr3 DIR on kore
python scripts/dr4_practice.py --root FAKE --out OUT --flaky 0.02
```

On a machine that holds DR3's files (kore), all of DR3:

```
python -m cosmos_search.gaia.dr4_fake build --out FAKE --dr3 DIR --workers 6 [--resume]
python scripts/dr4_practice.py --root FAKE --out OUT --dr3 DIR --flaky 0.02 --workers 6
```

**All of DR3 on kore (2026-11-10).** Every DR3 light curve, through the release-day reader, compared with DR3
read directly:

| | |
|---|---|
| Fake DR4 files | 12,288 files (every order-5 pixel), 54.3 GB, 555,868,797 transits of 11,754,237 stars, from DR3's 3,386 files (72.8 GB); largest file 322 MB. Built in 19.7 min with 6 workers |
| Download and read | 189 s for everything with 6 workers, no failed file with 2% of requests answered 503 (254 refused, all retried); 837,000 transits per core-second |
| Against DR3 read directly | 1,554,036,289 light-curve points of 35,222,072 star-and-band pairs: all equal (times identical, fluxes to float32 rounding, 6 × 10⁻⁸). Reading DR3 itself took 704 s |
| DataLink reader | 200 stars through the stand-in endpoint, equal to the files |
| First-hour file check | no problems on the smallest and the largest file; one note (no rejected epochs marked) |
| Memory | a worker's peak 1.33 GB; the build's last step 2.7 GB in one process; no swapping |
| Disk | 52 GB of fake files and 34 GB of output under `~/cosmos-data/practice-dr4/`, with the scoring practice's 6 GB. All of it was deleted on 2026-11-11 once both practices were recorded (Cora's choice); the fake files can be built again in 20 min |

Nothing had to be changed for macOS. kore's checkout was on the branch `kore-mirror-verify-props`, not `main`;
the practice ran from a separate working copy.

**M31 field and 60 random DR3 files (2026-11-10, one cloud container, 4 cores):**

| | |
|---|---|
| Fake DR4 files | 233 files, 4.18 GB, 42,981,250 transits of 1,084,551 stars; largest file 258 MB |
| Listing | every file found with its checksum; the per-CCD folder and catalogue metadata left out |
| Download and read | 27 s for everything, no failed file with 2% of requests answered 503 (7 refused, all retried); 108 ranged requests for the large files |
| Against DR3 read directly | 119,179,938 light-curve points of 3,232,030 star-and-band pairs: same epochs, times, CCD rows, fields of view and photometry-rejection flags; fluxes equal to float32 rounding (6 × 10⁻⁸) |
| DataLink reader | 200 stars through the stand-in endpoint, equal to the files; the same reader against ESA's real DataLink for DR3: 2,849 stars, no failed call |
| First-hour file check | no problems; one note (no rejected epochs marked) |
| Memory | a worker's peak over the run 1.5 GB; on the largest file alone 1.2 GB (1.7 GB before the fix below) |

**Scoring, lists, checks and review files (2026-11-10, same container, same 233 fake files through the stand-in
server).** The commands of "The run" above, with DR3's catalogue for the lookups:

| Step | Result |
|---|---|
| Sample pass, every light curve kept | 1,084,551 stars in 0.8 to 1.0 min on 4 cores, no failed file (after the fix below) |
| Thresholds | G < 19: 5.41 (episode), 3.72 (trend), 6.68 (repeat), against 5.42, 3.68, 6.77 from the scoring work's own run on the M31 field |
| Scoring pass with the thresholds | 1.4 min; 1,017,063 stars with scores |
| Lists | 16,941 stars on the fading list |
| Cuts | catalogue rows of 30,680 of 30,682 stars in 19 s; 9,957 without measurable motion |
| Checks, 12 strongest | 312 s with 6 at once, no failed fetch |
| Review files | 12 files in 2.8 min (most of it the AllWISE and 2MASS cross-match), none refused by the leak scan. Two stars fainter than G 19 had no kept light curve and were pulled through DataLink first |

**Scoring at the size of all DR3 on kore (2026-11-11).** The 12,288 fake files of the practice above through the
stand-in server (2% of requests answered 503), 6 workers, the commands of "The run" as far as the lists:

| Step | Result |
|---|---|
| Sample pass, 5% of the files, every light curve kept | 615 files, 552,224 stars in 39 s, no failed file |
| Thresholds | 42 s, 1.6 GB of memory. Stopped on the first try with a fault that only macOS shows (below); passed once fixed |
| Scoring pass | 12,288 files, no failed file (247 requests refused, all retried). 11,754,237 stars read and 11,606,315 scored in 15.5 min: 12,700 stars a second. 1,593,355 stars got the full scoring and 414,761 a period search. A worker used 1.0 to 1.4 GB |
| Lists | 110 s, 2.8 GB of memory in one process. Fading: 407,925 stars brighter than G 19 (4.5%) and 92,166 fainter |
| Trend zero point (first-hour check 8) | Median trend in units of its error, by G magnitude: between -0.18 and +0.24 before the comparison with neighbouring stars (largest at G 13 to 14), 0.003 to 0.007 after it in every magnitude bin |
| Disk | sample 1.6 GB, thresholds 0.15 GB, scoring output 4.1 GB (624,396 kept light curves 2.1 GB, statistics 1.0 GB, per-star summaries 0.9 GB), lists 0.3 GB |

The thresholds of this run say nothing about DR4's. Outside the Andromeda field DR3 has light curves only for
stars DPAC selected as variable: 3.6% of the sample were quiet stars (19,702, under the 25,000 the rule asks
for), and the thresholds at G < 19 came out at 5.55 (episode), 6.76 (trend) and 6.45 (repeat), the trend's
interval 5.66 to 7.37. The same split shows on the 233-file set: its Andromeda-field stars alone (903,292 stars,
60% quiet) give 5.41, 3.72 and 6.69, and its other 201 files alone (181,259 stars, 1.2% quiet) give 4.88, 4.47
and 7.02. DR4 has a light curve for every star, so its sample is of the first kind. The selection also makes
this run's lists long.

**Review step on real candidates (2026-11-10).** From the checks of the DR3 trial's 60 strongest fades that DPAC
does not call eclipsing binaries: 60 review files in 10.6 min (cross-match of 60 stars scattered over the sky),
none refused, none left out. Six of them were reviewed through `scripts/stage_a_reviews.js` by the adopted
reviewer: six replies in 7 min, all in the reply format, about 180,000 tokens a review as the launcher counts them,
what the reviewer read included (what a reviewer writes is about 15 thousand, "Planted fades" above). **None counts**: the audit
found the last message Cora wrote in the launching thread in every reviewer's context (below). Committed as an
uncounted practice batch (not archived), the table step listed two of the six on the shortlist and read the two
R CrB stars and the two repeating dimmers as their known kinds. On 2026-11-11, after this thread's context had been
summarized, one of the six was reviewed again the same way: the reviewer was handed its task only, the audit
counted it, `vetting commit --audit` committed that one review, and the table step listed the other five as not
reviewed.

What the practice runs and the checks leading to them found:

| Finding | What was done |
|---|---|
| Several release-day queries named columns DR4's `gaia_source` and `vari_classifier_result` will not have (`astrometric_params_solved`, blend counts, `phot_bp_rp_excess_factor`, `has_epoch_photometry`, `best_class_name`) | One map per release, `targets/releases.py`, used by the cuts, the checks and the figures; held to the draft data model by a test (PR #84) |
| No reader for DR4's DataLink layout, the one route ESA has confirmed | `gaia/dr4_datalink.py`, any packaging the service may choose (PR #86) |
| The file reader held a whole file in memory when every star is kept | Reads whole stars a piece at a time; a file whose stars are scattered is detected and sorted (PR #86) |
| Converting 30,000 stars at once needed 1.7 GB | Converted a slice at a time: 1.2 GB, in 40% less time (PR #86) |
| The draft table does not mark the epochs DR3's variability processing rejected (5.2% of points in the M31 field; 42% of them have an error over twice the star's median, 38% are bright outliers) | Measured on 49,902 stars of one sky pixel with DR3's thresholds: without the marks the fading list grows from 177 to 256 and 9 of its top 20 are stars absent from the list made with the marks. The scoring gets its own rule for bad epochs (`slow/drift.py`, with R1 of [plan.md](plan.md)); the reader keeps every epoch |
| ESA's TAP answered 503 to runs of small queries for about an hour on 2026-11-10, with and without DataLink calls running, then answered normally (30,680 rows in 19 s) | Answers are cached, so a run that stops on a 503 goes on where it stopped when started again. The refusals came back on 2026-11-11 (logged-in queries too), and the known-answers table was matched on the AIP copy of the DR3 source table instead (`--mirror aip`, 985 cone queries in 19 min) |
| Worker processes started after the first archive call shared its open connection; two of them sending byte-range requests down one socket read each other's answers, so the first large file of every scoring pass failed its checksum (and would have been read wrongly from an archive that publishes no checksums) | A worker now opens connections of its own (`net/client.py`, with a test that hangs without the fix); three passes over the 233 files, no failed file (PR #88) |
| The launcher of the blind reviews now hands every reviewer the last message Cora wrote in the launching thread, before its task. The audit looked for the task in the first message only and reported every review as missing | The audit finds such reviews and refuses them as not blind (`scripts/stage_a_audit.py`, PR #88). "Launching the reviews" above says how to launch reviews that count |
| The scoring pass keeps light curves only for stars brighter than G 19, but the fading list also holds fainter stars; the checks' eclipsing-binary test and the review files need the light curve | `slow_checks.py` lists such stars in `no_lightcurve.csv` and prints a warning, `slow_review.py files` lists them in `left_out.csv`, and both take a second `--lightcurves` directory pulled through DataLink (PRs #88, #93); or check only stars brighter than G 19 (`slow_checks.py --max-g 19`) |
| On macOS a worker process starts as a new interpreter and does not see what the parent put in the script's module state; the thresholds step stopped on kore with `KeyError: 'drift_share'` (scoring practice, 2026-11-11) | The thresholds, injection-test, blind-test and period-check scripts hand the state to their workers; a test runs the thresholds step with macOS's start method (PR #92) |
| The comparison with DR3 held every star's sums in one process, too much for all of DR3 on a 16 GB machine; memory figures were 1000 times too high on macOS | Compared a 48th of the sky at a time; the build can resume (PR #88) |

Not covered by a practice run: DR4's real file sizes and row order, the archive under release-day load, the
cuts, checks and review files at the size of all of DR3 (they ran on the 233-file set), and a whole batch of
reviews that the audit counts (one review did).

## Start

No scheduled task starts anything (Cora's choice, 2026-11-10). The day's work begins when Cora writes in a
thread on or after 2026-12-02; DR4 is due at about 06:00 in Ontario.

| When | What is run, by hand |
|---|---|
| The day before (2026-12-01) | The day-before list above: tests on `main`, the practice run on a small fake set, archive login, kore on and at `main` |
| Release day | First-hour step 1. While no route answers, nothing else; run it again later. Once a route answers: steps 2 to 8, a message to Cora with the first light curve of Boyajian's star, then the run |

kore takes part once Cora says so in the thread that runs the day; the cloud containers do not wait for it.

## Release day, 2026-12-02: what DR4 was like

Started 13:37 UTC when Cora wrote in the day's thread. Files under `/mnt/project-files/release-day/dr4-2026-12-02/`.

| Check | Result |
|---|---|
| 1. Routes (13:38) | DataLink answers DR4. No `Gaia/gdr4/` folder on the CDN, so no bulk files. AIP's and ARI's TAP services timed out or refused connections (ARI back at 17:15 with no DR4 epoch table). ESA's anonymous synchronous TAP answered 429 (queue of 50 full); logged-in queries answered in 3 to 4 s |
| 2. Tables and columns | Schema `gaiadr4`; every column the queries name is there |
| 3. Bulk file | Not possible (no files) |
| 4. DataLink | One row per transit, csv; the columns are exactly the draft's and the reader needed no change. 5 stars per call took 200 to 300 s under release load; two pulls of 4 calls each gave 0.19 stars a second together |
| 5. DR4 against DR3 (192 stars) | 92% of DR3's epochs found in DR4 by transit id, times equal to 2 s. Flux DR4/DR3: G 0.926, BP 0.983, RP 1.021, flat in G. DR4's G errors are 0.61 of DR3's at G < 13 |
| Zero points | DR4 publishes `g_mag + 2.5 log10(g_flux)` = 25.6237 (BP 25.3313, RP 24.7747) on every transit, against DR3's 25.6874, 25.3385, 24.7479. `slow.summary` uses DR4's for light curves that run past DR3's end (PR #103) |
| 6. Rejected epochs | No mark in `epoch_photometry`; `EPOCH_FLAGS_VARI` through DataLink works per star (`g_ccd_used`, `bp_used`, `rp_used`). The scoring's own bad-epoch rule stands |
| 7. Class names | Unchanged in form; `ECL` 3.57 M stars, so `--skip-class ECL` stands (`step7_classes.csv`) |
| Flags | `transit_proc_flags` has bit 13 set on nearly every transit, so `dr4.FLAG_COSMETIC` marks almost every epoch. The scoring does not read it; the mapping is wrong for DR4 and is only reported |

What went wrong, so it does not happen again:

- **Source ids rounded twice.** The known answers saved on 2026-11-11 carried ids rounded to a multiple of 256 to 1024 (a join made the id column float; fixed in PR #103), and on the day two more joins of 19-digit ids through a column with gaps did the same. A DataLink call for a rounded id answers 200 with an empty body, or the light curve of a different star. Join ids with inner joins or nullable integers, and check `dtype == int64` after every merge.
- **DR4's per-star epoch counts and Abbe values are per CCD, not per transit** (found 2026-12-03). `phot_g_n_cal` is 8.7 times the number of transits, so the cut "20 epochs" let in stars with 2 transits, and `phot_g_abbe_value` mostly measures how far the variance between transits stands above the CCD noise, not how slowly a star changes: on 417 stars it did not correlate with the Abbe value of their DataLink light curves (r = -0.08). The 1% of each G bin with the lowest values (780,270 stars to G 16) were mostly few-transit stars, close pairs and DPAC periodic variables. The fallback now needs 260 CCD observations (about 30 transits) and keeps single stars with no periodic class (`slow_fallback.py annotate`, then `list --annot`; see `cosmos_search/slow/fallback.py`). The same holds for `select.slow_z`, which on DR4 measures how variable a star is.
- **The cloud container is reclaimed while the session is idle** with no task the harness tracks. Detached jobs (`nohup`, `setsid`) died twice without notice, and files appended through an open handle on `/mnt/project-files/` were lost (whole files written by rename were kept). Long jobs run as a tracked background task that exits before the two-hour limit and is started again.

With no bulk files the run fell back to DataLink: the 2,840 watch-list stars, the 983 known answers matched to DR4 by position, and 2,333 ordinary stars. Outcome of the whole watch-list (2,840 stars, raw trends): 33% kept fading at half their DR3 rate or more, 37% slowed, 29% stopped, 2% reversed. Of the 88 with no DR3 variability class, 58 stopped and 8 kept fading; all 8 are DR4 class SOLARLIKE, and with other surveys and NEOWISE they look like spotted stars: three turned around after 2019, and the steadiest (Gaia DR4 267375462370537728) stopped in 2019 and stays about 14% faint in ZTF to 2025, with drops of 19% in BP, 13% in RP and 5% in W1 and W2, the pattern of a surface about 100 K cooler (figures `watch_surveys_<id>-light.png`).

On 2026-12-03 from about 09:30 UTC ESA's DataLink answered 500 ("Unable to create connection to database") or
nothing at all, while its TAP kept working. Other sources of DR4 light curves that day: ARI's TAP has 58 DR4
tables but no epoch photometry, and its DataLink (`gaia.ari.uni-heidelberg.de/datalink/links?sourceid=ID&release=GaiaDR4`)
failed for every star; SSDC's portal is a web application without TAP or DataLink; AIP had no DR4 epoch table.
The DZA mirror (Deutsches Zentrum für Astrophysik, gaia.dzastro.de) serves all of DR4 as bulk TAR files of
Parquet, including `EpochPhotometry`: 7.07 TB in 1,788 tiles. Its files are on port 1095, which the cloud
sessions cannot reach, so it is a route for kore or another machine: `python -m cosmos_search.gaia.dr4_dza inspect`
for one tile first, then `scripts/slow_search.py pass --dza` (all tiles; at most two downloading at once at
DZA's own 25 MB/s per file). A star list spread over the sky needs nearly every tile (the 55,366 clean stars sit
in 1,786), so a DZA pull scores every star. See [infra/dr4-downloads.md](infra/dr4-downloads.md).
A test on kore the same afternoon (tile 5211) read the tile without problems, and its 35 stars that had also come
from DataLink matched in every band (epoch counts, first and last times, median fluxes). But DZA sent one stream at
only 1.2 to 1.4 MB/s, about two months for the whole table at that rate.

On 2026-12-04 the infrared check was found to hide lasting drops. `checks.wise_change` compared the NEOWISE
visits inside a drop with the median of all the visits outside it, and a drop that runs to the end of Gaia's light
curve is still faint in the visits after it, so W1 and W2 looked unchanged and the drop read as "dust in front".
It now compares with the visits before the drop (with all the visits outside only when fewer than three come
before). Of the fades checked from 2026-12-02 to 12-04, the 20 sun-like (`SOLARLIKE`) ones with a drop and
NEOWISE data dimmed in W1 by a median 0.37 of their G depth (half of them between 0.28 and 0.42): about the 0.34
a cooler surface predicts, far from the 0.07 of dust in front or the 1 of grey blocking.

**The bulk files were there all along** (found 2026-12-05). ESA put DR4 in a storage bucket of its own,
`gaia-dr4.eu-1.cdn77-storage.com`, and every check from 2026-12-02 listed only the bucket of DR1 to DR3, which has
no `Gaia/gdr4/` (the files are dated 2026-11-24 to 11-30). Transit-level epoch photometry: 33,470 Parquet files,
7.07 TB, under `Gaia/gdr4/Photometry/EpochPhotometry/`; the code read them unchanged once pointed at that bucket
(now `archive.DR4_CDN_LIST_URL`). The checks of the first hour should list a release's own storage from the CDN's
browse page (`cdn.gea.esac.esa.int/?prefix=...` names the bucket it reads) rather than assume the old one.

**A pass split over machines that cannot share disks** (2026-12-05). The whole-sky pass ran on four cloud
machines, four of the 16 shards each, and its per-star tables come to about 190 GB, while the project's shared
storage holds 10 GB. So nothing is gathered: each machine flags its own run, and the machines swap only what the
lists need from each other. DR4's bulk files each hold a run of consecutive source_ids (no overlaps among 3,265
files), so a level-6 pixel can hold two machines' stars only at the ends of a file; `slow_search.py events` writes
the stars there that the shared-date test counts (about 25 kB a file, 0.8 GB for the whole sky), `flag --events`
counts them with the machine's own, and `combine` joins the four flag outputs. The shared-date test is then the same
as over one table (tests/test_slow_summary.py). The neighbour reference of a pixel cut by a file edge is the median
of the machine's own stars of it, with the larger error that fewer stars give, which the trend's significance
carries; the joined reference.parquet weights each machine's medians by their stars.

The reading order needs the whole run too: `cuts` ranks each kind's fades against its brightenings (q_kind), and
on one machine it would count only that machine's quarter of the sky. So `cuts` also writes rank_input.parquet (six
numbers per listed star, about 0.5 GB for DR4's whole sky), every machine's goes to one shared folder, and `rerank`
ranks them all at once and puts the whole run's q_kind, counts and read_order on the machine's own lists. With
`--out K --keep N` it writes only the stars among the whole run's first N in reading order (rising: `rise_order`, brightenings past their threshold by kind, then strongest first), so
the four K folders are small enough to gather for `combine`, which then reads in the order one run would have
(tests/test_slow_summary.py). The full lists stay on each machine (about 600 MB per shard of 16). DR4's class SOLARLIKE
explains no fade (`kinds.explained`, 2026-12-06): a run whose cuts counted it rewrites its rank input with
`slow_search.py rank-input --run L` before `rerank`.
