"""Evidence-grounded explanation: template (always works) or LLM (optional) with a number-grounding check."""
import os
import re


def _pct(x):
    return "n/a" if x is None else f"{x:+.1f}%"


def template_summary(ctx, plan):
    e, m = ctx.evidence, ctx.evidence.get("meta", {})
    y1, y2 = m.get("year_before"), m.get("year_after")
    out = [f"**Question:** {plan.question}"]
    out.append(f"Compared dry-season composites from {y1} and {y2} over {m.get('area_analysed_ha')} ha "
               f"({m.get('pixel_size_m'):.0f} m pixels).")
    lc = e.get("land_cover")
    if lc:
        b, c = lc["change_ha"]["built-up"], lc["change_ha"]["vegetation"]
        out.append(f"Built-up land changed by {b:+.1f} ha ({_pct(lc['change_pct']['built-up'])}), from "
                   f"{lc['before_ha']['built-up']:.1f} ha to {lc['after_ha']['built-up']:.1f} ha. "
                   f"Vegetation changed by {c:+.1f} ha ({_pct(lc['change_pct']['vegetation'])}), from "
                   f"{lc['before_ha']['vegetation']:.1f} ha to {lc['after_ha']['vegetation']:.1f} ha.")
    cm = e.get("change_maps")
    if cm:
        out.append(f"{cm['built_up_gain_ha_rf']:.1f} ha became built-up, of which "
                   f"{cm['vegetation_to_builtup_ha_rf']:.1f} ha was previously vegetation. "
                   f"{cm['vegetation_loss_ha_rf']:.1f} ha of vegetation was lost in total (all causes).")
    tr = e.get("transitions_ha")
    if tr:
        k, v = next(iter(tr.items()))
        out.append(f"The largest single transition was {k} ({v:.1f} ha).")
    hs = e.get("hotspots")
    if hs:
        t = hs[0]
        out.append(f"The biggest built-up gain is in the {t['zone']} zone ({t['built_up_gain_ha']:.1f} ha), "
                   f"alongside {t['vegetation_loss_ha']:.1f} ha of vegetation loss there.")
    nd = e.get("ndvi")
    if nd:
        out.append(f"Mean NDVI moved from {nd['mean_before']:.3f} to {nd['mean_after']:.3f}; "
                   f"{nd['decrease_pct']:.1f}% of pixels fell by more than {nd['threshold']} and "
                   f"{nd['increase_pct']:.1f}% rose by more than {nd['threshold']}.")
    nb = e.get("nbr")
    if nb:
        out.append(f"dNBR flags {nb['disturbed_ha']:.1f} ha ({nb['disturbed_pct']:.1f}%) as disturbed (threshold {nb['dnbr_threshold']}). "
                   "This is only a burn indicator if a fire actually occurred.")
    sc = e.get("change_detection_scores")
    if sc:
        r, bl = sc["built_up_gain"]["random_forest"], sc["built_up_gain"]["index_baseline"]
        out.append(f"On the held-out area, built-up-gain F1 was {r['f1']:.2f} for the Random Forest versus "
                   f"{bl['f1']:.2f} for the index-differencing baseline.")
    out.append("Limits: spectral change shows *that* land changed, not *why*; 10 m pixels miss individual houses; "
               "reference labels are " + ("synthetic ground truth (demo data)." if m.get("data_source") == "synthetic"
                                           else "Dynamic World labels, which are themselves model output."))
    out += [f"Note: {n}" for n in plan.notes]
    failed = [f"{n} ({s})" for n, s in ctx.log if s != "ok"]
    if failed:
        out.append("Steps that failed: " + "; ".join(failed))
    return "\n\n".join(out)


def _numbers(obj, acc=None):
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for v in obj.values(): _numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj: _numbers(v, acc)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        acc.add(abs(float(obj)))
        acc.add(abs(float(obj)) * 100)      # fractions quoted as percentages
    return acc


def ungrounded_numbers(text, evidence):
    """Numbers in `text` that cannot be traced to a value in `evidence` (within rounding)."""
    allowed = _numbers(evidence)
    bad = []
    for tok in re.findall(r"\d+(?:\.\d+)?", text):
        x = float(tok)
        dec = len(tok.split(".")[1]) if "." in tok else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
        if not any(abs(v - x) <= tol for v in allowed):
            bad.append(tok)
    return bad


def llm_summary(ctx, plan):
    """Optional: Anthropic API. Receives ONLY the evidence JSON. Returns None if unavailable or ungrounded."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import json, anthropic
        client = anthropic.Anthropic(api_key=key)
        ev = json.dumps(ctx.evidence, default=str)
        msg = client.messages.create(
            model=os.environ.get("GEOVISION_LLM_MODEL", "claude-sonnet-4-6"), max_tokens=700,
            system="You explain satellite change-analysis results. Use ONLY numbers present in the evidence JSON; "
                   "never invent or compute new numbers. Say what changed, where, how much, and the limits. "
                   "Spectral change does not prove cause. Max 180 words, plain language.",
            messages=[{"role": "user", "content": f"Question: {plan.question}\n\nEvidence JSON:\n{ev}"}])
        text = "".join(b.text for b in msg.content if getattr(b, "text", None))
        years = {str(ctx.c1.year), str(ctx.c2.year)}
        bad = [b for b in ungrounded_numbers(text, ctx.evidence) if b not in years]
        return text if not bad else None
    except Exception:
        return None


def explain(ctx, plan, use_llm=True):
    base = template_summary(ctx, plan)
    if use_llm:
        t = llm_summary(ctx, plan)
        if t:
            return t + "\n\n---\n*Auto-checked: every number above appears in the computed evidence.*"
    return base
