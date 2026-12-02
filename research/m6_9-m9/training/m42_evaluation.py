"""Independent M4.2 fact oracle and unmodified Native autoregressive scoring.

Facts/labels are consulted only after a generated response. They never select
tokens, restrict the vocabulary to bits, repair length or insert EOS.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch

from alice.native.generation import generate
from training.text_task import encode_prompt

MANIFEST_KIND = "alice_explicit_recall_online"


def _bits(value, name, *, length=None):
    if not isinstance(value, str) or not value or set(value)-{"0", "1"} or (length is not None and len(value)!=length):
        raise ValueError(f"{name} must be a nonempty binary string" + (f" of length{length}" if length else ""))
    return value


def oracle_bits(record):
    """Compute targets independently of generator helpers and stored answer."""
    task = str(record.get("task", "")).lower()
    if task == "recall":
        query = _bits(record.get("query_key"), "query_key")
        facts = record.get("facts")
        if not isinstance(facts, list) or not 1 <= len(facts) <= 4:
            raise ValueError("RECALL requires1..4 visible facts")
        table = {}
        for fact in facts:
            if not isinstance(fact, dict) or not {"key", "value"} <= fact.keys():
                raise ValueError("Every fact requires a key and value")
            key = _bits(fact["key"], "fact key", length=len(query))
            value = _bits(fact["value"], "fact value", length=4)
            if key in table:
                raise ValueError("Fact keys must be unique; ambiguous recall rejected")
            table[key] = value
        if query not in table:
            raise ValueError("Query key is absent from visible facts")
        return table[query]
    bits = _bits(record.get("input_bits"), "replay input_bits")
    if task == "copy": return "".join(bit for bit in bits)
    if task == "not": return "".join("1" if bit == "0" else "0" for bit in bits)
    if task == "reverse": return "".join(bits[index] for index in range(len(bits)-1, -1, -1))
    raise ValueError("Expected RECALL or COPY/NOT/REVERSE replay")


def score_output(record, prediction):
    gold_bits = oracle_bits(record)
    gold_text = " ".join(gold_bits)
    if "answer" in record and record["answer"] != gold_text:
        raise ValueError("Saved answer differs from independent M4.2 oracle")
    if str(record.get("task", "")).lower() == "recall" and "value" in record and record["value"] != gold_bits:
        raise ValueError("Saved value differs from independent M4.2 oracle")
    text = prediction.get("text")
    if not isinstance(text, str): raise ValueError("Prediction text must be a string")
    tokens = text.split(); normalized = " ".join(tokens); symbols = "".join(tokens)
    binary = bool(symbols) and not set(symbols)-{"0", "1"}
    exact = normalized == gold_text
    length = binary and len(symbols) == len(gold_bits)
    eos = prediction.get("stop_reason") == "eos"
    chars = sum(a == b for a,b in zip(symbols, gold_bits)); denominator = max(len(symbols),len(gold_bits))
    task = str(record["task"]).lower()
    result = {"id":record["id"],"split":record.get("split","evaluation"),"task":task,
              "gold":gold_text,"gold_bits":gold_bits,**prediction,"normalized_answer":normalized,
              "exact_answer":exact,"correct_length":length,
              "correct_first_four_bits":bool(len(symbols)>=4 and symbols[:4]==gold_bits[:4]),
              "eos_generated":eos,"correct_eos":bool(eos and length),
              "exact_with_eos":bool(exact and eos),
              "valid_spaced_format":bool(tokens) and all(token in ("0","1") for token in tokens),
              "predicted_length":len(symbols),"character_correct":chars,"character_total":denominator,
              "character_accuracy":chars/denominator,"empty_answer":not symbols,
              "generated_tokens":len(prediction.get("token_ids",[]))}
    for key in ("prompt","stage","facts","query_key","input_bits","length_regime","language",
                "counterfactual_pair_id","counterfactual_variant","purpose","distribution"):
        if key in record: result[key] = record[key]
    if task == "recall":
        result["fact_count"] = len(record["facts"])
        result["target_position"] = next(i for i,f in enumerate(record["facts"]) if f["key"]==record["query_key"])
        result["value"] = gold_bits
        if "fact_count" in record and record["fact_count"]!=result["fact_count"]:
            raise ValueError("Saved fact count differs from independent oracle")
        if "target_position" in record and record["target_position"]!=result["target_position"]:
            raise ValueError("Saved target position differs from independent oracle")
    return result


def summarize(rows):
    if not rows: raise ValueError("Cannot summarize an empty M4.2 evaluation")
    n=len(rows)
    return {"count":n,"exact_correct":sum(r["exact_answer"] for r in rows),
            "exact_accuracy":sum(r["exact_answer"] for r in rows)/n,
            "length_correct":sum(r["correct_length"] for r in rows),
            "length_accuracy":sum(r["correct_length"] for r in rows)/n,
            "character_accuracy":sum(r["character_correct"] for r in rows)/sum(r["character_total"] for r in rows),
            "first_four_bits_correct":sum(r["correct_first_four_bits"] for r in rows),
            "first_four_bits_accuracy":sum(r["correct_first_four_bits"] for r in rows)/n,
            "eos_generated":sum(r["eos_generated"] for r in rows),
            "eos_rate":sum(r["eos_generated"] for r in rows)/n,
            "correct_eos":sum(r["correct_eos"] for r in rows),
            "correct_eos_accuracy":sum(r["correct_eos"] for r in rows)/n,
            "exact_with_eos":sum(r["exact_with_eos"] for r in rows),
            "exact_with_eos_accuracy":sum(r["exact_with_eos"] for r in rows)/n,
            "format_accuracy":sum(r["valid_spaced_format"] for r in rows)/n,
            "empty_fraction":sum(r["empty_answer"] for r in rows)/n,
            "token_limit_fraction":sum(r.get("stop_reason")=="max_new_tokens" for r in rows)/n}


def counterfactual_metrics(rows):
    groups=defaultdict(list)
    for row in rows:
        if row.get("counterfactual_pair_id") is not None: groups[row["counterfactual_pair_id"]].append(row)
    pairs=[]; incomplete=[]
    for identifier, pair in sorted(groups.items()):
        if len(pair)!=2:
            incomplete.append(identifier); continue
        if {r.get("counterfactual_variant") for r in pair}!={0,1}:
            raise ValueError("Counterfactual pair requires variants0/1")
        a,b=sorted(pair,key=lambda r:r.get("counterfactual_variant",0))
        if a.get("query_key")!=b.get("query_key") or a["gold_bits"]==b["gold_bits"]:
            raise ValueError("Counterfactual pair must preserve key and change target value")
        # The intended intervention replaces only the target value, not order,
        # distractors or the query. Reject a mislabeled multi-variable contrast.
        af,bf=a.get("facts"),b.get("facts")
        if not af or not bf or len(af)!=len(bf): raise ValueError("Counterfactual fact sets differ")
        for x,y in zip(af,bf):
            if x["key"]!=y["key"] or (x["key"]!=a["query_key"] and x["value"]!=y["value"]):
                raise ValueError("Counterfactual changed keys, order or distractor value")
        changed=a["normalized_answer"]!=b["normalized_answer"]
        pairs.append({"pair_id":identifier,"ids":[a["id"],b["id"]],"answer_changed":changed,
                      "both_exact":bool(a["exact_answer"] and b["exact_answer"]),
                      "both_exact_with_eos":bool(a["exact_with_eos"] and b["exact_with_eos"]),
                      "both_first_four_correct":bool(a["correct_first_four_bits"] and b["correct_first_four_bits"])})
    n=len(pairs)
    return {"complete_pair_count":n,"incomplete_pair_ids":incomplete,
            "answer_changed_count":sum(p["answer_changed"] for p in pairs),
            "answer_changed_rate":sum(p["answer_changed"] for p in pairs)/n if n else None,
            "both_exact_count":sum(p["both_exact"] for p in pairs),
            "both_exact_accuracy":sum(p["both_exact"] for p in pairs)/n if n else None,
            "both_exact_with_eos_count":sum(p["both_exact_with_eos"] for p in pairs),
            "both_first_four_correct_count":sum(p["both_first_four_correct"] for p in pairs),
            "pairs":pairs}


def grouped_metrics(rows):
    if not rows: raise ValueError("Cannot summarize empty predictions")
    recall=[r for r in rows if r["task"]=="recall"]
    # Checkpoint decisions use fact reading, never replay scores to hide it.
    result=summarize(recall or rows)
    result["decision_scope"]="recall_only" if recall else "replay_only"
    result["all_record_count"]=len(rows)
    result["all_records"]=summarize(rows)
    for key in ("task","split","stage","fact_count","target_position","value","length_regime"):
        values=sorted({str(r[key]) for r in rows if key in r})
        if values: result["by_"+key]={v:summarize([r for r in rows if str(r.get(key))==v]) for v in values}
    if recall:
        result["one_fact"]=summarize([r for r in recall if r["fact_count"]==1]) if any(r["fact_count"]==1 for r in recall) else None
        result["multiple_facts"]=summarize([r for r in recall if r["fact_count"]>1]) if any(r["fact_count"]>1 for r in recall) else None
    result["counterfactual"]=counterfactual_metrics(recall)
    return result


def prediction_hash(rows):
    return hashlib.sha256(json.dumps([(r["id"],r["token_ids"],r["stop_reason"]) for r in rows],separators=(",",":")).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def load_evaluation_records(manifest_path,splits=("validation",)):
    path=Path(manifest_path).resolve();manifest=json.loads(path.read_text())
    if not isinstance(manifest,dict) or manifest.get("schema_version")!=1 or manifest.get("kind")!=MANIFEST_KIND:
        raise ValueError("M4.2 evaluation requires an explicit-fact manifest")
    if not splits or len(splits)!=len(set(splits)) or any(s not in ("validation","test") for s in splits):
        raise ValueError("Select unique validation/test splits, never training")
    records=[];seen=set()
    for split in splits:
        entry=manifest["splits"][split]; source=(path.parent/entry["path"]).resolve()
        if not source.is_relative_to(path.parent) or not source.is_file() or file_hash(source)!=entry["sha256"]:
            raise ValueError("Frozen M4.2 split digest/path mismatch")
        rows=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        if len(rows)!=entry["count"]: raise ValueError("Frozen M4.2 split count differs")
        for row in rows:
            if row.get("split")!=split or not isinstance(row.get("id"),str) or row["id"] in seen:
                raise ValueError("Split labels or IDs are inconsistent")
            seen.add(row["id"]); records.append(row)
    if not records: raise ValueError("M4.2 evaluation split is empty")
    return manifest,records


def evaluate_records(model,tokenizer,records,*,max_new_tokens=8,check_budget=None,on_prediction=None,time_limit_s=60):
    if not records or len({r["id"] for r in records})!=len(records): raise ValueError("Require nonempty unique evaluation IDs")
    if type(max_new_tokens) is not int or not 1<=max_new_tokens<=256: raise ValueError("Generation bound must be1..256")
    if getattr(model,"bridge_reader",None) is not None: raise ValueError("M4.2 must run with Bridge and Memory disabled")
    device=next(model.parameters()).device; rows=[]
    for record in records:
        prefix=encode_prompt(tokenizer,record["prompt"]); started=time.perf_counter()
        result=generate(model,torch.tensor([prefix],dtype=torch.long,device=device),max_new_tokens,
                        valid_token_ids=[tokenizer.eos_token_id,tokenizer.stop_token_id,*range(7,tokenizer.vocab_size)],
                        eos_token_ids=(tokenizer.eos_token_id,),stop_token_ids=(tokenizer.stop_token_id,),
                        cancelled=check_budget,time_limit_s=time_limit_s)
        prediction={"text":tokenizer.decode([t for t in result.token_ids if t>=7]),"token_ids":result.token_ids,
                    "stop_reason":result.stop_reason,"generation_wall_s":time.perf_counter()-started}
        row=score_output(record,prediction); rows.append(row)
        if on_prediction is not None: on_prediction(row)
    return {"metrics":grouped_metrics(rows),"predictions":rows,"prediction_sha256":prediction_hash(rows)}
