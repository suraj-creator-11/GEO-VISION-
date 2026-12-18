"""GeoVision agent: natural-language question -> analysis plan -> tool execution -> evidence -> explanation."""
import re
from dataclasses import dataclass, field
from .tools import TOOLS

THEMES = {
    "urban": r"urban|built[- ]?up|construction|city|cities|expan|develop|building|sprawl|concrete|layout|tech park",
    "vegetation": r"vegetat|green|tree|forest|ndvi|canopy|deforest|plant|park|crop",
    "burn": r"\bburn|\bfire|scar|nbr|wildfire",
    "water": r"water|lake|tank|reservoir|river",
}
SPATIAL = r"\bwhere\b|which (area|zone|part|region)|location|hotspot|map|areas? where"
QUANT = r"how (much|many)|area|hectare|\bha\b|percent|%|amount|extent|quantif"
TREND = r"trend|over time|each year|yearly|annual|time[- ]series"
OUT_OF_SCOPE = r"predict|forecast|future|will be|real[- ]time|live video|individual (house|worker|person)"


@dataclass
class Step:
    tool: str
    why: str


@dataclass
class Plan:
    question: str
    intent: str
    themes: list
    years: list
    steps: list
    notes: list = field(default_factory=list)
    in_scope: bool = True

    def describe(self):
        lines = [f"Intent: {self.intent}", f"Themes: {', '.join(self.themes) or 'general change'}"]
        lines += [f"{i}. {s.tool} - {s.why}" for i, s in enumerate(self.steps, 1)]
        lines += [f"Note: {n}" for n in self.notes]
        return "\n".join(lines)


def make_plan(question, available_years=()):
    q = question.lower()
    notes = []
    if re.search(OUT_OF_SCOPE, q):
        return Plan(question, "out_of_scope", [], [], [], [
            "GeoVision measures past change between two satellite dates; it does not forecast or analyse live video "
            "or individual objects (see Project Scope)."], in_scope=False)
    themes = [t for t, rx in THEMES.items() if re.search(rx, q)]
    years = sorted({int(y) for y in re.findall(r"\b(20[0-3]\d|19\d\d)\b", q)})
    if years and available_years:
        bad = [y for y in years if y not in available_years]
        if bad:
            notes.append(f"Requested year(s) {bad} not in loaded data; using {sorted(available_years)}.")
    if re.search(TREND, q):
        notes.append("Only two dates are loaded, so a full multi-date trend cannot be computed; reporting the change between the two dates.")
    if "burn" in themes:
        notes.append("NBR measures burn/disturbance; applicability depends on a real fire event in the area.")
    if not themes:
        themes = ["urban", "vegetation"]
        notes.append("No specific theme recognised; analysing built-up and vegetation change.")
    intent = "+".join(themes) + "_change"

    S = [Step("data_quality", "check valid-pixel share and band ranges before trusting results"),
         Step("compute_indices", "compute NDVI / NDBI / NBR for both dates")]
    if "vegetation" in themes:
        S.append(Step("vegetation_analysis", "NDVI differencing for vegetation gain/loss"))
    if "urban" in themes:
        S.append(Step("builtup_analysis", "NDBI differencing for built-up signal"))
    if "burn" in themes:
        S.append(Step("burn_analysis", "dNBR to detect burn / disturbance"))
    if {"urban", "vegetation", "water"} & set(themes):
        S.append(Step("classify_landcover", "Random Forest land-cover maps for both dates"))
        S.append(Step("area_statistics", "convert pixels to hectares and percent change"))
    if "urban" in themes or "vegetation" in themes:
        S.append(Step("change_detection", "locate built-up gain and vegetation loss"))
        S.append(Step("evaluate_change", "score change maps on the held-out area"))
    if re.search(SPATIAL, q) or "urban" in themes:
        S.append(Step("spatial_analysis", "rank zones by change to answer 'where'"))
    S.append(Step("visualize", "produce maps and charts as visual evidence"))
    return Plan(question, intent, themes, years, S, notes)


def _resolve(steps):
    """Add missing prerequisites and order by dependency (stable)."""
    done, order = set(), []

    def add(name):
        if name in done:
            return
        for r in TOOLS[name]["requires"]:
            add(r)
        done.add(name); order.append(name)
    for s in steps:
        add(s.tool)
    return order


def execute(plan, ctx):
    ctx.log.clear()
    for name in _resolve(plan.steps):
        try:
            TOOLS[name]["fn"](ctx)
            ctx.log.append((name, "ok"))
        except Exception as e:  # keep going: report the failure honestly
            ctx.log.append((name, f"failed: {e}"))
    return ctx


def run(question, ctx, explain_fn=None):
    plan = make_plan(question, [ctx.c1.year, ctx.c2.year])
    if not plan.in_scope:
        return plan, ctx, plan.notes[0]
    execute(plan, ctx)
    from .explain import explain
    return plan, ctx, (explain_fn or explain)(ctx, plan)
