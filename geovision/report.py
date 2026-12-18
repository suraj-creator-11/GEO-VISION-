"""Self-contained HTML + JSON report."""
import base64, html, json, os


def _img(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def _md(text):
    t = html.escape(text)
    import re
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return "".join(f"<p>{p}</p>" for p in t.split("\n\n") if p.strip())


def write_report(ctx, plan, summary, out_dir=None):
    out_dir = out_dir or ctx.out_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "evidence.json"), "w") as f:
        json.dump(ctx.evidence, f, indent=2, default=str)
    figs = "".join(f"<h3>{n.replace('_', ' ').title()}</h3><img src='{_img(p)}' style='max-width:100%'>"
                   for n, p in ctx.figures.items())
    log = "".join(f"<li>{html.escape(n)}: {html.escape(s)}</li>" for n, s in ctx.log)
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>GeoVision report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
pre{{background:#f4f4f4;padding:.8rem;overflow:auto}}</style></head><body>
<h1>GeoVision report</h1><h2>Explanation</h2>{_md(summary)}
<h2>Analysis plan</h2><pre>{html.escape(plan.describe())}</pre>
<h2>Execution log</h2><ul>{log}</ul><h2>Visual evidence</h2>{figs}
<h2>Evidence (JSON)</h2><pre>{html.escape(json.dumps(ctx.evidence, indent=2, default=str))}</pre></body></html>"""
    p = os.path.join(out_dir, "report.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(page)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    return p
