from __future__ import annotations

import argparse
import json
import sys
from .core import analyze_text
from .baseline import analyze_baseline
from .indicators import analyze_indicators


def _print_human_report(result) -> None:
    print(f"Conclusion: {result.conclusion}")
    print(f"Score: {result.score}/100")
    print(f"Confidence: {result.confidence}")
    print(f"Verdict: {result.verdict}")
    print(f"Words analyzed: {result.word_count}")

    if result.signals:
        print("\nStrongest evidence signals:")
        for signal in result.strongest_signals():
            print(f"- {signal.name}: {signal.value:.2f} x {signal.weight:.2f} - {signal.note}")

    print("\nCaveats:")
    for caveat in result.caveats:
        print(f"- {caveat}")

    if result.next_steps:
        print("\nSuggested next steps:")
        for step in result.next_steps:
            print(f"- {step}")


def _print_baseline_report(result) -> None:
    print(f"Conclusion: {result.conclusion}")
    print(f"Score: {result.score}/100 (model: {result.model})")
    print(f"Verdict: {result.verdict}")
    print(f"Words analyzed: {result.word_count}")
    print("\nCaveats:")
    for caveat in result.caveats:
        print(f"- {caveat}")


def _print_indicator_report(result) -> None:
    print(f"Conclusion: {result.conclusion}")
    print(f"Score: {result.score}/100 (model: {result.model})")
    print(f"Verdict: {result.verdict}")
    print(f"Words analyzed: {result.word_count}")
    if result.categories:
        print("\nCategory breakdown (learned weights):")
        for cat, info in result.categories.items():
            if info["scored"]:
                print(f"- {cat:12s} {info['contribution']:+.2f}  {info['direction']}")
    for title, sign in (("Pushing toward AI", 1), ("Pushing toward human (given everything else in the text)", -1)):
        rows = [i for i in result.top_indicators if i["contribution"] * sign > 0]
        if rows:
            print(f"\n{title}:")
            for ind in rows:
                ev = f" e.g. {', '.join(map(str, ind['evidence'][:3]))}" if ind["evidence"] else ""
                print(f"- [{ind['id']}] {ind['name']}: {ind['value']:g} {ind['unit']}{ev}")
    if result.observed_unscored:
        print("\nFormatting / paragraph indicators (shown for review, not scored):")
        for ind in result.observed_unscored:
            ev = f" e.g. {', '.join(map(str, ind['evidence'][:3]))}" if ind["evidence"] else ""
            print(f"- [{ind['id']}] {ind['name']}: {ind['value']:g} {ind['unit']}{ev}")
    print("\nCaveats:")
    for caveat in result.caveats:
        print(f"- {caveat}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evidence-based AI-like text risk analyzer.")
    parser.add_argument("path", nargs="?", help="Text file to analyze. Reads stdin when omitted.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument(
        "--model",
        choices=("heuristic", "baseline", "indicators"),
        default="heuristic",
        help="heuristic: explainable rule signals (default). baseline: trained classifier (HC3 + HAP-E), the most accurate option. "
             "indicators: human-visible writing indicators with learned weights and evidence; best for explaining, "
             "weaker as a detector.",
    )
    args = parser.parse_args(argv)

    if args.path:
        with open(args.path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()

    if args.model == "indicators":
        result = analyze_indicators(text)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            _print_indicator_report(result)
        return 0

    if args.model == "baseline":
        result = analyze_baseline(text)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            _print_baseline_report(result)
        return 0

    result = analyze_text(text)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    _print_human_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
