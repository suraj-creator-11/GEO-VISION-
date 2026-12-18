"""Command line: python -m geovision.cli --question "..." """
import argparse
from . import agent
from .pipeline import demo_context, real_context
from .report import write_report

DEFAULT_Q = "Where has urban expansion occurred while vegetation decreased between 2019 and 2025?"


def main(argv=None):
    ap = argparse.ArgumentParser(description="GeoVision: AI-powered Earth intelligence")
    ap.add_argument("--question", "-q", default=DEFAULT_Q)
    ap.add_argument("--mode", choices=["demo", "real"], default="demo", help="demo = synthetic scenes (offline)")
    ap.add_argument("--data-dir", default="data/real")
    ap.add_argument("--year-before", type=int, default=None)
    ap.add_argument("--year-after", type=int, default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-llm", action="store_true", help="skip optional LLM explanation")
    a = ap.parse_args(argv)

    ctx = demo_context(a.out) if a.mode == "demo" else real_context(a.data_dir, a.year_before, a.year_after, out_dir=a.out)
    from .explain import explain
    plan, ctx, summary = agent.run(a.question, ctx, explain_fn=lambda c, p: explain(c, p, use_llm=not a.no_llm))
    print("=== PLAN ===\n" + plan.describe())
    if plan.in_scope:
        print("\n=== EXECUTION ===")
        for n, s in ctx.log:
            print(f"  {n}: {s}")
        print("\n=== EXPLANATION ===\n" + summary)
        print("\nReport:", write_report(ctx, plan, summary))
    else:
        print("\n" + summary)


if __name__ == "__main__":
    main()
