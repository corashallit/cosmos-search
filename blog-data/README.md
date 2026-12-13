# Data for the blog post "gaia DR4 and null results"

Small, self-contained files behind the post's figures: the shortlist funnel and infrared test, a 3-D map of about
2 million Gaia DR4 stars that includes every standout star, and the DR4 light curves of the stars the post names
(plus ZTF for 475267474518966528 and 395460423754833792), and the DR4 RVS epoch spectra of 6840450861648293504,
the star of the 865 nm claim. Built 2026-12-13 from the project's DR4 whole-sky search
(docs/release-day.md) and the ESA Gaia archive.

Fetch any file at `https://raw.githubusercontent.com/corashallit/cosmos-search/main/blog-data/<file>`.

## Files

| File | What it holds | Rows |
| --- | --- | --- |
| `funnel.csv` | The search's funnel, from light curves scored to the stars that hold up best | 9 |
| `planted_fakes_dr4.csv` | Planted fakes shortlisted by the blind reviews, by kind | 4 |
| `infrared_ratio.csv` | The infrared test: predicted and measured W1 dimming / G dimming | 5 |
| `shortlist_168.csv` | The 168 shortlisted stars with their infrared and survey checks (for a per-star version of the infrared plot) | 168 |
| `occurrence_limit.csv` | The occurrence limit on steady fades, DR4 whole sky and the DR3 trial field | 9 |
| `standouts.csv` | The 15 stars with light curves here: ids, positions, labels, the one-line reading, index in the map | 15 |
| `lightcurves_dr4.csv` | Gaia DR4 epoch photometry (G, BP, RP) of those 15 stars | 4,570 |
| `ztf_g_475267474518966528_differential.csv` | ZTF g of star 475 relative to 5 comparison stars on the same CCD quadrant (the series used to show the recovery) | 353 |
| `ztf_g_475267474518966528_raw.csv` | The same ZTF g points as IRSA serves them (catflags = 0) | 353 |
| `ztf_395460423754833792_differential.csv` | ZTF g and r of 395460423754833792 relative to 22-25 comparison stars on the same CCD quadrant, with a column scaled to Gaia's G | 3,220 |
| `ztf_395460423754833792_raw.csv` | The same ZTF g and r points as IRSA serves them (catflags = 0) | 3,220 |
| `check_5967468449154291840_passes.csv` | Every DR4 pass of 5967468449154291840: relative G, BP, RP, on-board window truncation, scan angle | 59 |
| `check_5967468449154291840.png` (+ `_dark.png`) | Figure: that star's G, BP and RP per pass, and BP/RP dimming against G on the passes that have all three | – |
| `rvs_epoch_spectra_6840450861648293504.csv` | The 42 published Gaia DR4 RVS epoch spectra (846-870 nm) of TYC 5808-328-1, the 865 nm claim star, one row per wavelength sample, the two spike transits marked | 40,362 |
| `rvs_transits_6840450861648293504.csv` | One row per RVS transit of that star (50), with CCD validity, whether a spectrum was published, and each spectrum's highest peak | 50 |
| `stars_map_int16.bin` (+ `.json`) | 3-D star map: 2,006,085 random DR4 stars with good parallaxes, then the 15 standouts | 2,006,100 |
| `stars_map_sample_100k.csv` | 100,000 random rows of the map as text, for a quick look | 100,000 |

## Columns

**funnel.csv**: `key`, `stage` (label), `count`, `note`, `kept_from_previous` (count / previous count). The
106.5 million dwarfs are the occurrence limit's sample; the later stages come from the search's own list of fading
dwarfs, so the stages are nested in spirit but not strictly subsets of each other. Stage counts: 1.82 billion →
106,503,047 → 175,927 → 1,000 → 478 → 300 → 168 → 13 → 4.

**infrared_ratio.csv**: `what`, `kind` (prediction or measured), `w1_over_g_dimming` (WISE W1 at 3.4 µm dimming
divided by Gaia G dimming), `uncertainty`, `note`. Measured: 0.24 ± 0.015, weighted mean of the 124 shortlisted
stars with W1 data. Two effects push the measured value low: neighbours' light in WISE's wider beam, and WISE visits
that miss the bottom of a dip.

**shortlist_168.csv**: `source_id`, `G`, `bp_rp`, `distance_pc` (1/parallax), `dr4_class` (DR4 variability class),
`fade_kind`, `episode_depth` (fraction of light lost), `trend_pct_per_yr`, `BP_over_RP_dimming`, `W1_change` and
`W1_err` (fractional), `W1_pred_grey` and `W1_pred_dust_in_front` (what W1 would do for a grey screen and for
interstellar-type dust), `infrared_reading` (within 2σ: dust, spot, grey, none fits, unclear, no W1),
`reviewers_top_explanation`, `p_interesting`, `other_surveys_during_gaia`, `other_surveys_after_gaia`.
`other_surveys_during_gaia` (seen, undecided, not_seen, no_data: did ZTF or SkyMapper see Gaia's change over
Gaia's own dates) is from the re-run of 2026-12-13 with the corrected check (Gaia's own light curve as the shape of
the change): seen 82, undecided 48, no_data 38, none not_seen. The first run (2026-12-07) had seen 44, undecided
45, not_seen 2, no_data 77. `other_surveys_after_gaia` is from the first run.

**occurrence_limit.csv**: `rate_pct_per_yr` (steady fade rate), `dr4_one_in` (fewer than 1 in N FGK dwarfs fade
this fast, 95 % upper limit), `dr4_limit_fraction`, `dr4_stars_in_region`, `dr4_recall`, `dr4_fading_past_cut`,
`dr3_one_in` (DR3 trial field near Andromeda, 188,485 dwarfs).

**standouts.csv**: `source_id` (Gaia DR4; Boyajian's star keeps its DR3 id), `label`, `role` (known answer,
highlight, spotted star, unexplained, artefact, other standout), `named_in_post`, `reading` (the project's one-line explanation),
`ra`, `dec` (deg, epoch 2016.0), `l`, `b` (Galactic, deg), `parallax`, `parallax_error` (mas),
`parallax_over_error`, `phot_g_mean_mag`, `bp_rp`, `ruwe`, `teff` (K, Gaia's estimate), `phot_variable_best_class`,
`distance_pc` (1000 / parallax), `x_pc`, `y_pc`, `z_pc` (same frame as the map), `n_dr4_epochs_G`, `map_index`
(record number in `stars_map_int16.bin`, counting from 0). Two standouts have parallax_over_error under 6
(5967468449154291840 and 1981089266289531264), so their distances are rough.

**lightcurves_dr4.csv**: one row per Gaia transit and band.

- `source_id`, `band` (G, BP or RP)
- `btjd` (BJD_TDB − 2457000, days) and `year` (decimal year)
- `flux`, `flux_err` (e⁻/s as published), `mag`, `mag_err` (from DR4's zero points: G 25.6237, BP 25.3313,
  RP 24.7747)
- `rel_flux`, `rel_flux_err`: flux divided by the star's median flux in that band (1.0 = typical; 0.8 = 20 % fainter)
- `flags`: bit 1 rejected by variability processing (or negative flux), 2 BP/RP rejected by photometry, 4 G
  scatter across CCDs larger than expected, 8 saturation, 16 satellite event, 32 cosmetic (set on nearly every DR4
  transit; ignore it), 64 more than one source in the window, 128 attitude problem
- `transit_id`, `fov` (1 or 2: which of Gaia's two telescopes), `n_obs` (CCDs averaged into the G point)

Values are as published by ESA, with no drift correction. DR4 carries no marks for measurements rejected by the
variability processing, so a few bad points remain. Two stars were first listed as likely processing artefacts and
both turned out real: 395460423754833792 (ZTF saw its fade, see below) and 5967468449154291840 (its BP and RP are
missing on its deepest passes, see `check_5967468449154291840_passes.csv`). Passes whose BP or RP window was
truncated on board have no BP or RP row in this file, because DR4 gives them no flux.

**ztf_g_475267474518966528_differential.csv**: `expid` (ZTF exposure), `yr`, `dmag_target` (star 475's g minus its
own median, minus the median shift of 5 comparison stars on the same exposure; magnitudes, positive = fainter),
`dmag_target_vs_nearest_twin` (against the closest comparison star alone), `dmag_check_star` (a comparison star
treated the same way, to show the method's scatter), `n_comparison_stars`, `season`, `rel_flux_target`
(10^(−0.4 × dmag_target)). Star 475 (G 11.9) is near ZTF's bright limit; r saturates, g works this way. Its g
light reaches a minimum in early 2020 and has risen about 5 % since.

**ztf_g_475267474518966528_raw.csv**: `expid`, `mjd`, `year`, `mag`, `mag_err`, `field`, `ccdid`, `qid` (ZTF object
810106100003076).

**ztf_395460423754833792_differential.csv**: `expid` (ZTF exposure), `year`, `filter` (g or r), `field` (ZTF field;
773 and 805 are the main ones, 1774 a sparser secondary grid), `oid` (ZTF object), `dmag_target` (the star's
magnitude minus its own median in that field and filter, minus the median shift of 22-25 comparison stars of similar
brightness on the same exposure and CCD quadrant; positive = fainter), `dmag_check_star` (one comparison star treated
the same way, to show the method's scatter), `n_comparison_stars`, `rel_flux_target` (10^(−0.4 × dmag_target)),
`rel_flux_gaia_scale` (rel_flux_target scaled so that its median over the months ZTF shares with Gaia DR4,
2018.15-2020.06, equals Gaia G's median `rel_flux` then, 0.8413; plot it on the same axis as the Gaia G curve in
`lightcurves_dr4.csv`). Each field and filter has its own zero, so compare g with g and r with r.

What it shows: between the first half of 2018 and 2019-20 the star faded 0.128 mag in g and 0.118 mag in r, while
the check stars moved less than 0.001 mag (Gaia G over the same months: 0.156 mag). After 2021 it is 0.08 mag (g)
and 0.07 mag (r) brighter than in 2019-20, so about half of the 2018 fading came back; over Gaia's whole span
(2014.6-2016.5 to 2019-20) G fell 0.32 mag, 26 % in flux. ZTF began in March 2018, so it saw only the end of the
fade. The project's survey check had marked the star "not seen": it compared ZTF with a step-shaped model of the
fade that starts in August 2018, 1.5 years after the real fading began, and expected the whole 25 % drop inside
ZTF's first months. The corrected check (2026-12-13) reads it as seen. The likeliest cause is starspots on a
fast-spinning, magnetically active star (a 1.63-day period in ZTF; rough odds 60 %), not settled without a spectrum.

**ztf_395460423754833792_raw.csv**: `expid`, `mjd`, `year`, `filter`, `mag`, `mag_err`, `field`, `ccdid`, `qid`,
`oid`, as IRSA serves them (catflags = 0).

**check_5967468449154291840_passes.csv**: one row per Gaia DR4 pass of 5967468449154291840, read from the DR4 bulk
file `Gaia/gdr4/Photometry/EpochPhotometry/data/region=A11220/sector_001/EpochPhotometry_A11220_001_005.parquet`.
`transit_id`, `year`, `g_rel`, `bp_rel`, `rp_rel` (flux over the star's median in that band; empty where DR4 has no
flux), `g_n_ccd` (CCDs in the G point), `bp_window_truncated`, `rp_window_truncated` (`transit_acq_flags` bits 1
and 0: the window was cut short on board, which happens to the fainter of two close sources), `scan_angle_deg`
(from ESA's Gaia Observation Forecast Tool), `fov` (FoVP/FoVF: preceding or following telescope),
`transit_acq_flags`, `transit_proc_flags` (as published). Both windows are truncated on the 9 passes where G is
at 7-25 % of normal and on no other pass: the star was then fainter than its neighbour 5967468453453500160
(1.35 arcsec away, G 18.79). On the 8 dimmed passes with all three bands, BP lost the most light on 6. The
check's notes are in the project folder blog-checks/5967468449154291840/.

**rvs_epoch_spectra_6840450861648293504.csv**: Gaia DR4 6840450861648293504 = TYC 5808-328-1 (G 11.0), the star of
the viral claim of two 865 nm flashes in 2016. One row per wavelength sample of each published RVS epoch spectrum:
42 spectra × 961 samples, 846.000 to 870.000 nm in 0.025 nm steps. Columns: `transit_id`, `year` (decimal, from the
barycentric time `obs_time_rv`), `wavelength_nm`, `flux` and `flux_error` (as ESA publishes them: normalised by the
spectrum's median, so the continuum is near 1), `median_flux` (the median of the 42 spectra at that wavelength, the
star's typical spectrum), `residual_sigma` ((flux − median_flux) / flux_error), `n_ccds` (CCD spectra averaged into
that sample, 1-3), `spike` ("spike 1 (2016-11-14)", "spike 2 (2016-12-31)" or empty). The dips are the star's own
absorption lines (the calcium triplet, here near 850.0, 854.4 and 866.4 nm, plus weaker ones). Each published spectrum is
already the average of the transit's CCDs; DR4 publishes no single-CCD spectra, so a one-CCD event cannot be told
apart from a real flash with these data.

What it shows: both spike spectra peak at 865.575 nm, 0.25 and 0.36 above the median (3.8 and 4.1 times the error
in that sample, raised over 3-5 neighbouring samples). They are the two largest single-sample peaks of the 42 spectra, and no
other spectrum rises above 2.3 times its error at that wavelength. For scale, 11 of the 42 spectra have a peak of 3
times the error or more somewhere in the band, at scattered wavelengths. Whether two peaks falling at the same
wavelength is surprising is the claim's real question; independent community reviews on Skydex
(https://skydex.org/tyc-5808-328-1-gaia-dr4-865nm-transient) put the chance of such a pair at 3 to 10 %.

**rvs_transits_6840450861648293504.csv**: one row per RVS transit of the star in `gaiadr4.rvs_transit_description`
(50); 42 have a published epoch spectrum (`has_epoch_spectrum`). Columns: `transit_id`, `date_utc` (to the minute),
`year`, `spike`, `has_epoch_spectrum`, `combined_ccds`, `deblended_ccds` (CCDs whose spectrum was separated from a
neighbour's), `is_contaminated`, and three per-CCD triples from ESA's table: `is_ccd_valid`, `ccd_invalid_reason`
(ESA's code; 0 = valid), `ccd_used_in_combine`; then for each spectrum its highest sample: `peak_wavelength_nm`,
`peak_sigma`, `peak_excess` (above the median spectrum), `rank_of_peak` (1 = largest of the 42),
`sigma_at_865_575nm`, `median_flux_error`. The 8 transits without a spectrum have all three CCDs invalid (codes 29
and 1) and no date here. Both spike transits used all three CCDs, none deblended or contaminated.

Source: ESA's RVS epoch-spectrum "Golden Sample" bulk file that holds the star,
https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/RvsEpochSpectrumGoldenSample/data/region=B313/sector_001/RvsEpochSpectrumGoldenSample_B313_001_005.parquet
(MD5 1aefef876de5261a11628e08a0c96023, matching ESA's `_MD5SUM.txt`; the Skydex page pointed to it while ESA's
DataLink service was failing on 2026-12-13), and ESA TAP for the transit table.

**stars_map_int16.bin**: little-endian int16, 5 values per star (10 bytes), 2,006,100 records:

| Position | Value | Decode |
| --- | --- | --- |
| 0 | x | parsecs, toward the Galactic centre (l = 0°, b = 0°) |
| 1 | y | parsecs, toward l = 90° (direction of Galactic rotation) |
| 2 | z | parsecs, toward the north Galactic pole |
| 3 | G magnitude | value / 1000 |
| 4 | BP − RP colour | value / 1000; −32768 = no colour (107,631 stars) |

The Sun is at (0, 0, 0). Records 0 to 2,006,084 are a random sample; records 2,006,085 to 2,006,099 are the 15
standouts in the order of `standouts.csv` (`map_index`). In JavaScript:
`const a = new Int16Array(await (await fetch(url)).arrayBuffer());` then star i is `a[5*i] … a[5*i+4]`.

Selection (ESA Gaia archive, 2026-12-13):
`SELECT l, b, parallax, phot_g_mean_mag, bp_rp FROM gaiadr4.gaia_source WHERE random_index < 15600000 AND
parallax_over_error > 5`, distance = 1000 / parallax, two stars beyond 30 kpc dropped. The parallax cut keeps
distance errors under about 20 %; it favours nearby and bright stars (median distance 1.55 kpc, 90 % within 3.6
kpc). `stars_map_int16.json` repeats this layout in machine-readable form.

## Sources and credits

- Gaia DR4: European Space Agency mission Gaia, data processed by the Gaia Data Processing and Analysis Consortium
  (DPAC). Credit "ESA/Gaia/DPAC". Funding for the DPAC has been provided by national institutions, in particular
  the institutions participating in the Gaia Multilateral Agreement. Terms: https://www.cosmos.esa.int/web/gaia-users/license
- ZTF: Zwicky Transient Facility (Palomar Observatory, Caltech/IPAC), retrieved from the NASA/IPAC Infrared Science
  Archive light-curve service. Full acknowledgement text: https://www.ztf.caltech.edu/ztf-public-releases.html
- NEOWISE / AllWISE (the W1 changes in `shortlist_168.csv`): NASA/JPL-Caltech, via IRSA.
- Funnel, infrared test, readings and occurrence limit: this repository (docs/vetting.md, docs/arms/occurrence.md,
  prereg/verdicts/dr4-r300-1), CC BY 4.0 like the rest of the repository's results.

## Rebuilding

`build/` holds the scripts that made these files (they read the project's shared folder and the ESA archive with
`GAIA_USER`/`GAIA_PASSWORD`): `build_small.py` (standouts, light curves, ZTF of star 475), `build_ztf395.py` (ZTF of 395460423754833792), `build_numbers.py` (funnel,
infrared, shortlist, occurrence limit), `build_map.py` (the map), `tap.py` (ESA TAP client), `build_rvs684.py` (the RVS
spectra of 6840450861648293504: `python build_rvs684.py gold.parquet tdesc.csv`), `check_5967.py`
(the figure of 5967468449154291840, from that star's rows of the DR4 bulk file named above:
`python check_5967.py star.parquet OUT_PREFIX`, run with the repository on the path).
