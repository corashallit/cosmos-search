import pandas as pd, numpy as np, shutil
OUT = "/home/user/cosmos-search/blog-data"
R = "/mnt/project-files/release-day/dr4-2026-12-02"
funnel = pd.DataFrame([
 ("scored", "Light curves scored", 1820000000, "Every light curve in Gaia DR4's public bulk epoch-photometry files (33,470 files, 7.07 TB), scored 2026-12-05/06"),
 ("dwarfs", "FGK dwarfs searched", 106503047, "Sun-like (FGK) dwarfs brighter than G 19 in the occurrence-limit sample; 13.5 million blended with a neighbour left out"),
 ("kept", "Fading dwarfs kept", 175927, "Fading FGK dwarfs kept on the search's whole-sky list"),
 ("checked", "Strongest, given automated checks", 1000, "Strongest fades, checked against other surveys and WISE infrared"),
 ("single", "Single stars (close pairs set aside)", 478, "522 close pairs (two stars Gaia partly blends) set aside: other surveys saw 0 of 64 testable ones change"),
 ("reviewed", "Blind-reviewed (+30 planted fakes)", 300, "300 strongest single-star fades, mixed with 30 planted fakes, each reviewed blind by a Claude agent on 2026-12-07"),
 ("shortlisted", "Shortlisted by reviewers", 168, "Probability of an interesting explanation >= 0.35; planted fakes shortlisted 22 of 30"),
 ("standouts", "Standouts on reading", 13, "Deepest dips, fades continuing after Gaia, infrared at odds with spots"),
 ("highlights", "Hold up best", 4, "475267474518966528, 2187270236465786112, 548136615515059456, 5847248264412229760"),
], columns=["key", "stage", "count", "note"])
funnel["kept_from_previous"] = funnel["count"] / funnel["count"].shift(1)
funnel.to_csv(f"{OUT}/funnel.csv", index=False, float_format="%.6g")

planted = pd.DataFrame([("dust-like", 9, 9), ("grey", 15, 10), ("dust with infrared re-emission", 6, 3), ("all", 30, 22)],
                       columns=["planted_kind", "planted", "shortlisted"])
planted.to_csv(f"{OUT}/planted_fakes_dr4.csv", index=False)

ir = pd.DataFrame([
 ("Interstellar-type dust in front", "prediction", 0.07, None, ""),
 ("Shortlisted stars, weighted mean (124 with W1 data)", "measured", 0.24, 0.015, "median 0.29; same in every G range from 11 to 19"),
 ("Cooler surface on a sun-like star (5,800 K blackbody, small change)", "prediction", 0.34, None, ""),
 ("Cold starspots", "prediction", 0.5, None, ""),
 ("Anything grey: opaque body, large-grain dust, an artificial structure", "prediction", 1.0, None, ""),
], columns=["what", "kind", "w1_over_g_dimming", "uncertainty", "note"])
ir.to_csv(f"{OUT}/infrared_ratio.csv", index=False)

rv = pd.read_csv(f"{R}/results/dr4_r300_reviewed_stars.csv")
s = rv[rv.shortlisted == True]
# Over Gaia's dates, the other-survey labels of the re-run of 2026-12-13 (PR #132: Gaia's own light curve as the
# shape of the change, and no colour scaling when BP and RP moved in opposite directions).
recheck = pd.read_csv(f"{R}/results/survey_recheck_2026-12-13.csv").set_index("source_id")["during_gaia_now"]
s = s.assign(other_surveys_during_gaia=s.source_id.map(recheck))
keep = ["source_id", "G", "bp_rp", "distance_pc", "dr4_class", "fade_kind", "episode_depth", "trend_pct_per_yr",
        "BP_over_RP_dimming", "W1_change", "W1_err", "W1_pred_grey", "W1_pred_dust_in_front", "infrared_reading",
        "reviewers_top_explanation", "p_interesting", "other_surveys_during_gaia", "other_surveys_after_gaia"]
s[keep].to_csv(f"{OUT}/shortlist_168.csv", index=False, float_format="%.6g")
print(s.infrared_reading.value_counts().to_dict(), s.reviewers_top_explanation.value_counts().to_dict())
print(s.other_surveys_during_gaia.value_counts().to_dict(), s.other_surveys_after_gaia.value_counts().to_dict())

oc = pd.read_csv(f"{R}/occurrence/curve.csv")
dr3 = {0.001: 12, 0.002: 107, 0.003: 452, 0.005: 3318, 0.01: 7883, 0.02: 31886, 0.03: 47264, 0.05: 57843, 0.1: 61797}
o = pd.DataFrame({"rate_pct_per_yr": oc.rate * 100, "dr4_one_in": oc.one_in.round(0).astype(int), "dr4_limit_fraction": oc.limit,
                  "dr4_stars_in_region": oc.stars, "dr4_recall": oc.recall, "dr4_fading_past_cut": oc.fading,
                  "dr3_one_in": oc.rate.map(dr3)})
o.to_csv(f"{OUT}/occurrence_limit.csv", index=False, float_format="%.6g")
print(o)
