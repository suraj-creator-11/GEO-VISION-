"""Maps and charts (matplotlib, headless)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from .constants import CLASS_NAMES, CLASS_COLORS

LC_CMAP = ListedColormap(CLASS_COLORS)


def _save(fig, ctx, name):
    d = os.path.join(ctx.out_dir, "figures")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def _lc(m):
    return np.ma.masked_where(m >= 4, m)


def make_all(ctx):
    c1, c2, a = ctx.c1, ctx.c2, ctx.arrays
    figs = {}
    y1, y2 = c1.year or "before", c2.year or "after"

    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for x, c, t in zip(ax, (c1, c2), (y1, y2)):
        x.imshow(c.rgb()); x.set_title(f"True colour composite - {t}"); x.axis("off")
    figs["rgb"] = _save(fig, ctx, "01_true_colour")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for x, arr, t, cm, lim in ((ax[0], a["idx1"]["ndvi"], f"NDVI {y1}", "RdYlGn", (-0.2, 0.9)),
                               (ax[1], a["idx2"]["ndvi"], f"NDVI {y2}", "RdYlGn", (-0.2, 0.9)),
                               (ax[2], a.get("d_ndvi", a["idx2"]["ndvi"] - a["idx1"]["ndvi"]), "NDVI change", "RdBu", (-0.5, 0.5))):
        im = x.imshow(arr, cmap=cm, vmin=lim[0], vmax=lim[1]); x.set_title(t); x.axis("off")
        fig.colorbar(im, ax=x, fraction=0.046)
    figs["ndvi"] = _save(fig, ctx, "02_ndvi")

    if "map1" in a:
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
        for x, m, t in zip(ax, (a["map1"], a["map2"]), (y1, y2)):
            x.imshow(_lc(m), cmap=LC_CMAP, vmin=0, vmax=3, interpolation="nearest")
            x.set_title(f"Random Forest land cover - {t}"); x.axis("off")
        fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES)],
                   loc="lower center", ncol=4, frameon=False)
        figs["landcover"] = _save(fig, ctx, "03_landcover")

    if "rf_built" in a:
        base = c2.rgb(2.6) * 0.75
        ov = base.copy()
        bl, vl, both = a["rf_built"] & ~a["rf_vloss"], a["rf_vloss"] & ~a["rf_built"], a["both"]
        ov[bl] = [0.85, 0.15, 0.15]; ov[vl] = [1.0, 0.85, 0.1]; ov[both] = [0.8, 0.1, 0.8]
        fig, ax = plt.subplots(figsize=(7.5, 7))
        ax.imshow(ov); ax.axis("off")
        ax.set_title(f"Change {y1} -> {y2}")
        ax.legend(handles=[Patch(color=(0.85, 0.15, 0.15), label="Built-up gain"),
                           Patch(color=(1.0, 0.85, 0.1), label="Vegetation loss (not built-up)"),
                           Patch(color=(0.8, 0.1, 0.8), label="Vegetation -> built-up (both signals)")],
                  loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=8)
        figs["change_map"] = _save(fig, ctx, "04_change_map")

    ev = ctx.evidence
    if "land_cover" in ev:
        lc = ev["land_cover"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        xs = np.arange(4)
        ax[0].bar(xs - 0.2, [lc["before_ha"][k] for k in CLASS_NAMES], 0.4, label=str(y1), color="#7f8fa6")
        ax[0].bar(xs + 0.2, [lc["after_ha"][k] for k in CLASS_NAMES], 0.4, label=str(y2), color="#273c75")
        ax[0].set_xticks(xs); ax[0].set_xticklabels(CLASS_NAMES); ax[0].set_ylabel("hectares")
        ax[0].set_title("Land-cover area by date"); ax[0].legend()
        tr = ev.get("transitions_ha", {})
        if tr:
            names, vals = list(tr)[::-1], list(tr.values())[::-1]
            ax[1].barh(names, vals, color="#c0392b"); ax[1].set_xlabel("hectares"); ax[1].set_title("Class transitions")
        figs["areas"] = _save(fig, ctx, "05_areas_transitions")

    cl = ev.get("classifier", {}).get("date_before")
    if cl:
        cm = np.array(cl["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5, 4.4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right"); ax.set_yticklabels(CLASS_NAMES)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("reference"); ax.set_title("Held-out confusion matrix")
        figs["confusion"] = _save(fig, ctx, "06_confusion_matrix")
    return figs
