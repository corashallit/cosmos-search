"""Figure: Gaia DR4 G, BP, RP of 5967468449154291840 per pass, and dimming in BP/RP vs G on passes that have all three."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cosmos_search.viz import style

star = pd.read_parquet(sys.argv[1]).sort_values("g_obs_time")
out = sys.argv[2]
star["year"] = 2010 + star.g_obs_time / 365.25   # g_obs_time: days since J2010.0 (BJD_TCB - 2455197.5)
for b in ("g", "bp", "rp"):
    star[b] = star[b + "_flux"] / np.nanmedian(star[b + "_flux"])
g_only = star.bp.isna() & star.rp.isna()
YMAX = 1.45
noise = {}
normal = star[star.g > 0.95]
for b in ("g", "bp", "rp"):
    x = normal[b].dropna()
    noise[b] = 1.4826 * np.median(np.abs(x - np.median(x)))
shared = star[(star.g < 0.9) & star.bp.notna() & star.rp.notna()].copy()

def make(theme):
    with style.theme(theme):
        fig = style.figure(width=720, height=640)
        gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.42, left=0.10, right=0.97, top=0.81, bottom=0.08)
        style.title(fig, "Gaia DR4 5967468449154291840: G, BP and RP on each pass",
                    sub="Flux relative to the star's usual level. G, BP and RP of one pass are taken within a minute.")
        ax = fig.add_subplot(gs[0])
        for b, tok, lab, z in (("bp", "blue", "BP (blue)", 3), ("rp", "red", "RP (red)", 3)):
            m = star[b].notna() & (star[b] <= YMAX)
            ax.scatter(star.year[m], star[b][m], s=style.px(6) ** 2, c=style.c(tok), edgecolors=style.c("box"),
                       linewidths=style.px(1), zorder=z, label=lab)
        m = ~g_only
        ax.scatter(star.year[m], star.g[m], s=style.px(6) ** 2, c=style.c("fg"), edgecolors=style.c("box"),
                   linewidths=style.px(1), zorder=4, label="G (white light)")
        ax.scatter(star.year[g_only], star.g[g_only], s=style.px(8) ** 2, c=style.c("orange"), edgecolors=style.c("box"),
                   linewidths=style.px(1.5), zorder=5, label="G, no BP or RP that pass")
        n_off = int(((star.bp > YMAX) | (star.rp > YMAX)).sum())
        ax.set_ylim(0, YMAX); ax.set_xlim(2014.5, 2020.15)
        ax.axhline(1, color=style.c("rule"), lw=style.px(1), zorder=0)
        ax.set_ylabel("relative flux")
        h, l = ax.get_legend_handles_labels()
        order = [2, 0, 1, 3]
        fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", bbox_to_anchor=(0.085, 0.90),
                   ncol=4, handletextpad=0.2, columnspacing=1.2, fontsize=style.px(10))
        style.note(ax, 0.995, 1.04, f"{n_off} single-band BP/RP spikes above {YMAX} not shown", ha="right", va="bottom",
                   fontsize=style.px(10))
        style.panel_label(ax, "a  every pass, 2014-2020")
        style.note(ax, 2015.93, 0.12, "On the 9 orange passes (some\nsit on top of each other) the\nBP and RP windows were truncated\non board: the star was then\nfainter than a neighbour 1.35\narcsec away. Those passes have\nno BP or RP flux at all.",
                   transform=ax.transData, ha="left", va="bottom", fontsize=style.px(10), color=style.c("fg"))

        bx = fig.add_subplot(gs[1])
        lim = 0.8
        bx.plot([0, lim], [0, lim], color=style.c("muted"), lw=style.px(1), ls=(0, (4, 3)), zorder=1)
        style.note(bx, 0.02, 0.045, "same as G", transform=bx.transData, rotation=13.5, rotation_mode="anchor",
                   ha="left", va="bottom", fontsize=style.px(10))
        for b, tok, lab, dx in (("bp", "blue", "BP", -0.004), ("rp", "red", "RP", 0.004)):
            bx.errorbar(1 - shared.g + dx, 1 - shared[b], xerr=noise["g"], yerr=noise[b], fmt="o", ms=style.px(6),
                        color=style.c(tok), mec=style.c("box"), mew=style.px(1), elinewidth=style.px(1), capsize=0,
                        zorder=3, label=f"{lab} light lost")
        bx.set_xlim(0, 0.5); bx.set_ylim(0, lim)
        bx.set_xlabel("fraction of light lost in G")
        bx.set_ylabel("lost in BP or RP")
        bx.legend(loc="upper left", fontsize=style.px(10), handletextpad=0.3)
        style.panel_label(bx, f"b  the {len(shared)} dimmed passes that have all three bands")
        style.note(bx, 0.99, 0.03, "Above the dashed line:\nthat band lost more light than G.\n"
                   "Bars: scatter at the usual level.", ha="right", va="bottom",
                   fontsize=style.px(10))
        for ext in ("png",):
            fig.savefig(f"{out}-{theme}.{ext}", dpi=style.DPI * style.PNG_SCALE, facecolor=style.c("box"))
        plt.close(fig)

for t in ("light", "dark"):
    make(t)
shared.assign(lost_g=1 - shared.g, lost_bp=1 - shared.bp, lost_rp=1 - shared.rp)[
    ["source_id", "transit_id", "year", "g", "bp", "rp", "lost_g", "lost_bp", "lost_rp"]].to_csv(out + "-shared.csv", index=False)
print(noise)
