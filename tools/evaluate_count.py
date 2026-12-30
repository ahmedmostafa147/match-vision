"""Compare the model's count with a manual count of the same video and the same line.

    python tools/evaluate_count.py --truth data/processed/street_truth.csv \
        --pred runs/count/events.csv
Both files need the columns time_s, class, direction.
"""
import argparse
import json
import sys
from pathlib import Path

from match_vision.counting.evaluate import Crossing, by_chance, load, match, scores
from record import add_json, save


def row(name: str, truth: int, pred: int) -> str:
    error = f"{(pred - truth) / truth:+.1%}" if truth else "n/a"
    return f"{name:<18}{truth:>8}{pred:>8}{pred - truth:>+8}{error:>10}"


def compare(truth: list[Crossing], pred: list[Crossing], pairs: list[tuple[int, int]], tolerance: float,
            length: float) -> dict:
    """Print and return precision, recall and F1: of all crossings, and of each class with the class right."""
    every = scores(truth, pred, pairs)
    classes = {c: scores(truth, pred, pairs, c) for c in sorted({c.cls for c in truth + pred})}
    print(f"\n{'':<18}{'precision':>10}{'recall':>8}{'F1':>8}{'manual':>8}")
    for name, s, n in (("any vehicle", every, len(truth)),
                       *((c, s, sum(t.cls == c for t in truth)) for c, s in classes.items())):
        cells = ("n/a" if v is None else f"{v:.1%}" for v in s.values())
        print(f"{name:<18}{next(cells):>10}{next(cells):>8}{next(cells):>8}{n:>8}")
    chance = by_chance(truth, pred, tolerance, length)
    print(f"any vehicle, F1 of the same count at wrong times: {chance:.1%}")
    return every | {"classes": classes, "f1_by_chance": chance}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--truth", required=True, help="CSV from tools/label_count.py")
    p.add_argument("--pred", default="runs/count/events.csv")
    p.add_argument("--tolerance", type=float, default=1.0, help="seconds between a pair")
    p.add_argument("--until", type=float, default=float("inf"),
                   help="ignore everything after this second (if only part was labelled)")
    add_json(p)
    args = p.parse_args()

    truth, pred = ([c for c in load(f) if c.time_s <= args.until]
                   for f in (args.truth, args.pred))
    if not truth:
        sys.exit("The manual count is empty")
    pairs = match(truth, pred, args.tolerance)

    print(f"{'':<18}{'manual':>8}{'model':>8}{'diff':>8}{'error':>10}")
    for d in ("in", "out"):
        for cls in sorted({c.cls for c in truth + pred if c.direction == d}):
            print(row(f"{d} {cls}", *(sum(c.cls == cls and c.direction == d for c in s)
                                      for s in (truth, pred))))
    for d in ("in", "out"):
        print(row(f"{d} total", *(sum(c.direction == d for c in s) for s in (truth, pred))))
    print(row("TOTAL", len(truth), len(pred)))

    # Totals can hide mistakes: one missed car plus one false count gives 0% error.
    hit_t, hit_p = {i for i, _ in pairs}, {j for _, j in pairs}
    missed = [t for i, t in enumerate(truth) if i not in hit_t]
    extra = [c for j, c in enumerate(pred) if j not in hit_p]
    wrong = [(truth[i], pred[j]) for i, j in pairs if truth[i].cls != pred[j].cls]
    print(f"\nmatched {len(pairs)}/{len(truth)}  missed {len(missed)}  extra {len(extra)}"
          f"  wrong class {len(wrong)}  (tolerance {args.tolerance}s)")
    for t in missed:
        print(f"  {t.time_s:7.2f}s  missed  {t.direction} {t.cls}")
    for c in extra:
        near = any(abs(pred[j].time_s - c.time_s) <= args.tolerance
                   and pred[j].direction == c.direction for j in hit_p)
        print(f"  {c.time_s:7.2f}s  extra   {c.direction} {c.cls}"
              + ("  <- maybe counted twice" if near else ""))
    for t, c in wrong:
        print(f"  {t.time_s:7.2f}s  class   {t.direction} {t.cls} -> {c.cls}")
    found = compare(truth, pred, pairs, args.tolerance, min(args.until, max(c.time_s for c in truth + pred) + 1e-6))
    summary = Path(args.pred).with_name("summary.json")  # how count_vehicles.py made the count
    save(args, {"manual": len(truth), "model": len(pred), "matched": len(pairs), "missed": len(missed),
                "extra": len(extra), "wrong_class": len(wrong), **found,
                "count_made_with": json.loads(summary.read_text(encoding="utf8")).get("made_with")
                if summary.exists() else None}, args.truth, args.pred)


if __name__ == "__main__":
    main()
