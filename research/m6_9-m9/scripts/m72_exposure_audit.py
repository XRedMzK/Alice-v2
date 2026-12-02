"""Count private-inventory overlaps without enumerating held-out sequences.

The default stage reads only the unsampled inventory. The optional post stage
requires the completed, locked evaluation and reports sampled overlap counts.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from training import m72_data as data
from training.m72_reader_augmentation import supplementary_training
from training.m72_reader_challenge import CHALLENGE
from training.m72_reader_contrasts import contrastive_training
from training.m72_reader_conditions import conditional_pairs
from training.m72_reader_ellipsis import elliptical_training
from training.m72_write import WRITE_CONTEXTS
from scripts.m72_codec_stress import GROUPS, PROMPTS


def read(path):
    return json.loads(Path(path).read_bytes())


def norm(s):
    return " ".join(data._norm(s).split())


def punctuation_folded(s):
    return " ".join(re.findall(r"\w+",norm(s)))


def question_audit(strings, private_questions, private_values):
    strings={norm(s) for s in strings}
    seen_values={v for v in private_values if any(re.search(r"(?<!\w)"+re.escape(v)+r"(?!\w)",s) for s in strings)}
    return {"unique_inputs":len(strings),
            "exact_private_wordings":len(strings&private_questions),
            "matching_private_wordings_ignoring_punctuation":len({punctuation_folded(s) for s in strings}
                                &{punctuation_folded(q) for q in private_questions}),
            "private_atomic_values_mentioned_as_spans_in_inputs":len(seen_values)}


@lru_cache(maxsize=None)
def training(augmented,contrasts,ellipsis,conditions):
    rows=list(data.training_questions())
    if augmented:
        rows.extend(supplementary_training())
    if contrasts:
        rows.extend(contrastive_training())
    if ellipsis:
        rows.extend(elliptical_training())
    if conditions:
        rows.extend(conditional_pairs())
    return rows


def heads(directory, seed):
    """Verify selected weights and each actual component's hashed, labelled training rows."""
    receipt_path=directory/"reader_fit.json"
    fit=read(receipt_path)
    weight=directory/"reader.safetensors"
    if fit["seed"]!=seed or data.sha(weight)!=fit["weights_sha256"]:
        raise ValueError("Reader fit receipt differs from stored weights")
    if "views" in fit:
        results=[]
        for view in fit["views"]:
            folder=ROOT/view["directory"]
            if (data.sha(folder/"reader_fit.json")!=view["receipt_sha256"] or
                    data.sha(folder/"reader.safetensors")!=view["weights_sha256"]):
                raise ValueError("A selected reader component is not the pinned one")
            results.extend(heads(folder,seed))
        return results
    flags=tuple(bool(fit.get(flag,False)) for flag in ("augmented","contrasts","ellipsis","conditions"))
    rows=training(*flags)
    sha=hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()
    if sha!=fit["train_set_sha256"] or fit["training"]["count"]!=len(rows):
        raise ValueError("Reconstructed label/text calibration differs from the actual training receipt")
    return [(rows,{"directory":str(directory.relative_to(ROOT)), "receipt_sha256":data.sha(receipt_path),
                   "weights_sha256":fit["weights_sha256"],"train_set_sha256":sha,"rows":len(rows),
                   "feature_style":fit.get("features","baseline"),"augmented":flags[0],
                   "contrasts":flags[1],"ellipsis":flags[2],"conditions":flags[3]})]


def source_loop_literals(path, variable):
    tree=ast.parse(path.read_text())
    clauses=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name)
             and n.target.id==variable and isinstance(n.iter,ast.Tuple)]
    if len(clauses)!=1:
        raise ValueError(f"Unexpected {variable} calibration loop in {path}")
    return tuple(ast.literal_eval(clauses[0].iter))


def value_sets():
    pilot=source_loop_literals(ROOT/"scripts/m72_codec.py","value")
    boundaries=source_loop_literals(ROOT/"training/m72_write.py","text")
    stress={v for domain,kind,values in GROUPS for v in values}
    # The checked stress manifests record the actually requested sets. Runs may
    # finish at different times, so the source inventory takes their full union.
    receipts=sorted(data.RUN.glob("*stress/seed-*/protocol.json"))
    if not receipts:
        raise ValueError("Expected saved codec diagnostic inputs")
    for path in receipts:
        actual=read(path)["groups"]
        if actual!=json.loads(json.dumps(GROUPS,ensure_ascii=False)):
            raise ValueError("Unexpected extra diagnostic input group")
    groups={
        "shared_bridge_boundary_gradient_contexts":set(boundaries),
        "generic_context_values_used_in_personal_writes":{v for _,prefix in WRITE_CONTEXTS for v in prefix.splitlines() if v},
        "pilot_diagnostic_personal_writes":set(pilot),
        "stress_diagnostic_personal_writes":stress,
        "open_development_value_inventory":{v for values in data.DEV_VALUES.values() for v in values},
        "open_calibration_value_inventory":{v for values in data.TRAIN_VALUES.values() for v in values},
        "public_fundamental_value_inventory":{e.value for s in data.scenarios("canonical",data.SEEDS[0])
                                               for batch in s.versions for e in batch},
    }
    return {k:{norm(x) for x in vs} for k,vs in groups.items()}


def question_groups(bridges):
    route=data.RUN/"route_validation/questions.json"
    by_group={
        "reader_development":{r[0] for r in data.development_questions()},
        "reader_development_challenge":{r[0] for r in CHALLENGE},
        "route_validation":{r[0] for r in read(route)},
        "generic_codec_inputs":{q for q,_ in WRITE_CONTEXTS}|set(PROMPTS.values())|
            {"Что ты любишь сейчас?","Восстанови все предпочтения с начала.","Перечисли записи по порядку.","Дай краткий ответ."},
    }
    selected=[]
    union=set()
    for seed in data.SEEDS:
        head_dir=bridges/f"seed-{seed}"
        manifests=[]
        for rows,meta in heads(head_dir,seed):
            union.update(r[0] for r in rows)
            manifests.append(meta)
        selected.append({"seed":seed,"selected_weights_sha256":data.sha(head_dir/"reader.safetensors"),
                         "selected_fit_sha256":data.sha(head_dir/"reader_fit.json"),"heads":manifests})
    by_group["selected_reader_gradient_training"]=union
    trials=set()
    for path in sorted((data.RUN/"reader_trials").glob("*/seed-*/reader_fit.json")):
        seed=int(path.parent.name.removeprefix("seed-"))
        for rows,_ in heads(path.parent,seed):
            trials.update(r[0] for r in rows)
    by_group["reader_gradient_training_all_development_trials"]=trials
    return by_group,selected


def sampled(groups):
    final=data.RUN/"final"
    summary=read(final/"evaluation/summary.json")
    if not summary["complete"] or summary["split"]!="holdout" or summary["candidate_sha256"]!=data.sha(data.CANDIDATE):
        raise ValueError("Sampled counts require a completed, committed independent evaluation")
    output={}
    gradient=groups["shared_bridge_boundary_gradient_contexts"]
    diag=groups["pilot_diagnostic_personal_writes"] | groups["stress_diagnostic_personal_writes"]
    for entry in summary["seeds"]:
        seed=entry["seed"]
        scores_path=final/f"evaluation/seed-{seed}/scores.json"
        if data.sha(scores_path)!=entry["scores_sha256"]:
            raise ValueError("Final raw scoring bindings changed")
        events=[norm(e.value) for s in data.scenarios("holdout",seed,commitment=data.CANDIDATE) if s.value_split=="new"
                for batch in s.versions for e in batch]
        counts={k:sum(v in vals for v in events) for k,vals in groups.items()}
        metrics=defaultdict(Counter)
        rows=read(scores_path)["panels"]["holdout"]["outcomes"]
        for r in rows:
            if r["value_split"]!="new" or r["metric"] not in ("cold","current","retention","history","timeline"):
                continue
            expected={norm(s) for s in r["expected"]}
            key="shared_gradient_context" if expected&gradient else "prior_diagnostic" if expected&diag else "other"
            metrics[key]["rows"]+=1
            metrics[key]["correct"]+=r["passed"]
        output[str(seed)]={"sampled_new_value_events":len(events), "sampled_distinct_new_values":len(set(events)),
                           "events_with_prior_whole_value_exposure":counts,
                           "primary_new_value_responses_by_exposure":dict(metrics)}
    return output


def audit(bridges,stage):
    inventory=read(data.INVENTORY)
    private_values={norm(v) for values in inventory["values"].values() for v in values}
    private_questions={norm(q) for groups in inventory["questions"].values() for qs in groups.values() for q in qs}
    private_questions.update(norm(q) for q in inventory["ordinary"])
    private_hash=data.sha(data.INVENTORY)
    if read(data.REGISTRATION)["source_sha256"][str(data.INVENTORY.relative_to(ROOT))]!=private_hash:
        raise ValueError("Unregistered private inventory")
    groups,selected=question_groups(bridges)
    vals=value_sets()
    result={
        "stage":stage,"private_inventory_sha256":private_hash,
        "private_values":len(private_values),"private_wordings":len(private_questions),
        "selected_reader_receipts":selected,
        "wording_overlap":{k:question_audit(qs,private_questions,private_values) for k,qs in groups.items()},
        "whole_value_overlap":{k:{"unique_public_values":len(v),"distinct_private_values_in_common":len(v&private_values)}
                               for k,v in vals.items()},
        "exposure_meaning":"Boundary training sees calibration values in contexts while optimizing shared transitions. Personal write probes/stress update separate development-owner weights. Reader gradients use question-level domain/operation labels; lexical spans inside questions are reported separately.",
        "public_inputs_sha256":{
            str(path.relative_to(ROOT)):data.sha(path) for path in (
                *sorted((ROOT/"training").glob("m72_reader*.py")),ROOT/"training/m72_questions.py",
                ROOT/"scripts/m72_codec_stress.py",ROOT/"scripts/m72_codec.py",ROOT/"training/m72_write.py",
                data.RUN/"route_validation/questions.json")},
    }
    if stage=="post":
        result["sampled_new_value_stratum"]=sampled(vals)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bridges",type=Path,default=data.RUN/"candidates")
    p.add_argument("--stage",choices=("pre","post"),default="pre")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=audit(args.bridges.resolve(),args.stage)
    if args.output:
        data._create_once(args.output,data._json_bytes(result))
    print(json.dumps({k:v for k,v in result.items() if k in (
        "stage","private_values","private_wordings","wording_overlap","whole_value_overlap","sampled_new_value_stratum")},
        ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
