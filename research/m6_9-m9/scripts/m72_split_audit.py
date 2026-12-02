"""Audit inventory separation without instantiating or emitting any private case."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training import m72_data as d


EXTRA_EXPOSURES = (
    "малина", "профитроли", "зелёный чай", "липа", "тополь", "берёза", "янтарь",
    "ромашка", "кофе", "цифра семь", "север", "София", "красный", "Рязань",
)


def audit():
    inventory = json.loads(d.INVENTORY.read_bytes())
    norm = d._norm
    private_words = {norm(q) for ops in inventory["questions"].values() for group in ops.values() for q in group}
    private_ordinary = {norm(q) for q in inventory["ordinary"]}
    public_q = {norm(q) for q,_,_ in (*d.training_questions(),*d.development_questions())}
    public_values = {norm(v) for pool in (d.TRAIN_VALUES,d.DEV_VALUES) for vals in pool.values() for v in vals}
    # Public canonical A/B appearances (including stable records) are known development exposure.
    public_values.update(norm(e.value) for s in d.scenarios("canonical",d.SEEDS[0]) for batch in s.versions for e in batch)
    extra = {norm(v) for v in EXTRA_EXPOSURES}
    private_values = {norm(v) for vs in inventory["values"].values() for v in vs}
    counts = {
        "distinct_private_recall_wordings":len(private_words),
        "distinct_private_ordinary_wordings":len(private_ordinary),
        "distinct_private_atomic_values":len(private_values),
        "public_fixture_values":len(public_values),
        "additional_public_codec_exposures_checked":len(extra),
        "private_question_duplicate_count":sum(len(g) for ops in inventory["questions"].values() for g in ops.values())-len(private_words),
        "train_dev_question_overlap_with_private_count":len((private_words|private_ordinary)&public_q),
        "train_dev_canonical_value_overlap_with_private_count":len(private_values&public_values),
        "codec_pilot_value_overlap_with_private_count":len(private_values&extra),
    }
    return {"audit":"exact normalized whole question or whole atomic value; independent RNG never materialized",
            "additional_public_codec_exposures":EXTRA_EXPOSURES,
            "source_sha256":d.sha(d.INVENTORY), "counts":counts,
            "pass":all(counts[k]==0 for k in counts if "overlap" in k or "duplicate_count" in k)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=audit()
    if args.output:
        d._create_once(args.output,d._json_bytes(result))
    print(json.dumps(result,ensure_ascii=False))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
