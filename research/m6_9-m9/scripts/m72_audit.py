"""Reconstruct promotion metrics from signed checkpoints, input plans and raw tokens.

Invoke after the final summary exists. Never opens a candidate early.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import hmac
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import m72_data as panel


def require(condition, message):
    if not condition:
        raise ValueError(f"Promotion audit mismatch: {message}")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sha_obj(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def signed(path, key):
    obj = read(path)
    sig = obj.pop("signature", "")
    require(hmac.compare_digest(sig, hmac.new(key, canonical(obj), "sha256").hexdigest()),path)
    return obj


def pins(final, bridges):
    lock = read(final/"candidate.json")
    files = read(final/"candidate-files.json")
    require(lock["source_sha256"]==sha_obj(files["sources"])==files["source_digest"],"source lock")
    require(all(sha(ROOT/k)==v for k,v in files["sources"].items()),"registered source hashes")
    require(lock["registration_sha256"]==sha(panel.REGISTRATION),"preregistration hash")
    for seed, bindings in files["bridges"].items():
        require(sha_obj(bindings)==lock["bridges_sha256"][seed]==files["bridge_receipts"][seed],"Bridge lock")
        for name,digest in bindings.items():
            require(sha(bridges/f"seed-{seed}"/name)==digest,"Bridge artifact")
    require(set(lock["bridges_sha256"])==set(map(str,panel.SEEDS)),"all Bridges")
    return files


def verify_store(memory, owners, abi):
    import torch
    from safetensors.torch import load_file
    key=(memory/".controller.key").read_bytes()
    require(len(key)==32,"controller key length")
    by_source={}
    for owner, s in owners.items():
        scope="user/"+owner
        partition = memory/hashlib.sha256(scope.encode()).hexdigest()/"W_mem"
        old={}
        for n in range(1,len(s.versions)+1):
            ver=f"v{n}"
            folder=partition/ver
            ref=signed(folder/"manifest.json",key)
            require(ref["scope"]==scope and ref["version"]==ver and ref["abi"]==abi,"manifest binding")
            require(ref["parent"]==(f"v{n-1}" if n>1 else None), "checkpoint parent chain")
            checksum=sha(folder/"weights.safetensors")
            require(checksum==ref["weights_sha256"],"checkpoint weights")
            bank=load_file(folder/"weights.safetensors")
            expected_domains=[panel.KINDS.index(e.kind) for batch in s.versions[:n] for e in batch]
            require(set(bank)=={"domains","weights","boundary"} and bank["domains"].tolist()==expected_domains,
                    "only atomic tensors with per-write kind and order")
            require(all(t.shape[0]==len(expected_domains) for t in bank.values()),"event count")
            require(all(torch.equal(bank[k][:len(value)],value) for k,value in old.items()),"unaffected event tensors")
            old=bank
            by_source[owner,n]=checksum
        active=signed(partition/"active.json",key)
        require((active["scope"],active["abi"],active["version"],active["weights_sha256"])==
                (scope,abi,ver,checksum),"return from rollback to latest signed version")
    require(len(set(by_source.values()))==len(by_source),"unexpected identical owner/version checkpoints")
    return by_source


def compare_tokens(a,b):
    return a["input_ids"]==b["input_ids"] and a["generated_ids"]==b["generated_ids"]


def questionable_positive(case, text):
    # Supplement the preregistered score with a conservative check of whole-value
    # spans. Flag malformed joins and contradictions without changing any outcome.
    text=panel._norm(text)
    tokens=[panel._norm(v) for v in case.expected]
    if any(not re.search(r"(?<!\w)"+re.escape(t)+r"(?!\w)",text) for t in tokens):
        return True
    if case.op=="current" and re.search(r"\b(любила|нравились|звали|был|жила)\b",text):
        return True
    return case.op in ("first","previous") and re.search(r"\b(люблю|зовут|живу)\b",text) is not None


def audit_seed(folder, seed, committed, tokenizer, summary_entry, *, bridges=None):
    scores=read(folder/"scores.json")
    require(sha(folder/"scores.json")==summary_entry["scores_sha256"],"score summary checksum")
    inputs=read(folder/"inputs.json")
    require(inputs["sources"]==committed["sources"] and inputs["candidate"]==committed["bridges"][str(seed)],
            "source and component hashes in evaluation")
    require(inputs["split"]=="holdout" and inputs["seed"]==seed,"holdout identity")
    cohort={"holdout":panel.scenarios("holdout",seed,commitment=panel.CANDIDATE),
            "canonical":panel.scenarios("canonical",seed)}
    owners={f"{p}.{s.owner}":s for p,group in cohort.items() for s in group}
    require(len(owners)==6, "distinct owners")
    # Canonical primary is repeated on purpose; only independent owners enter
    # cross-seed event-trajectory duplication tests.
    signatures=[sha_obj(sorted((e.kind,e.order,e.value) for b in s.versions for e in b)) for s in cohort["holdout"]]
    require([tuple(e.value for batch in s.versions for e in batch if e.kind=="preference")
             for s in cohort["canonical"]]==[("торты",),("пироги","мороженое","шоколад")], "fundamental scenario")
    normalcases={}
    case_ids=set()
    for owner,s in owners.items():
        for v in range(1,len(s.versions)+1):
            for c in panel.cases(s,v):
                key=(owner,v,c.text)
                require(c.key not in case_ids and key not in normalcases,"distinct owner-version prompt and case ID")
                case_ids.add(c.key)
                normalcases[key]=c
    progress=read(folder/"completed.json")
    require(progress==scores["evidence_sha256"],"completed evidence hashes")
    expected_names={f"acquire-{v}" for v in (1,2,3)}|{f"cold-{v}" for v in (1,2,3,"restart")}
    require(set(progress)==expected_names,"cold process and acquisition plans")
    written=verify_store(folder/"memory",owners,scores["runtime_abi"])
    system=read((bridges or panel.RUN)/f"seed-{seed}"/"config.json")["system_prompt"]
    # Decode from IDs to guard against accidental discrepancies between saved
    # text and the model's raw continuation. The natural prompt is encoded once per wording.
    prompt_ids={}
    observed={}
    ids=set()
    by_stage={}
    fixed=None
    pids=set()
    acl=0
    for name in ("acquire-1","cold-1","acquire-2","cold-2","acquire-3","cold-3","cold-restart"):
        plan_path=folder/(name+"-input.json")
        out_path=folder/(name+".json")
        require(progress[name]=={"plan":sha(plan_path),"output":sha(out_path)},name)
        job, result = read(plan_path),read(out_path)
        require(set(job["owners"])==set(owners), "worker principal roster")
        require(result["after"]==result["loaded"] and result["abi"]==scores["runtime_abi"],"cold runtime drift")
        fixed = result["loaded"] if fixed is None else fixed
        require(result["loaded"]==fixed and fixed["core_frozen"] and fixed["bridge_frozen"],"Core/Bridge drift")
        require(result["pid"] not in pids,"distinct process IDs")
        pids.add(result["pid"])
        stage=name.split("-")[1]
        if name.startswith("acquire"):
            want={o for o,s in owners.items() if len(s.versions)>=int(stage)}
            require({w["owner"] for w in job["writes"]}==want and len(job["writes"])==len(want),"write coverage")
            for item, audit in zip(job["writes"],result["writes"],strict=True):
                owner=item["owner"]
                require(item["stage"]==int(stage) and item["events"]==[
                    {"text":e.text} for e in owners[owner].versions[int(stage)-1]],"offline atomic writes")
                art=audit["artifact"]
                require(audit["unchanged"] and art["scope"]=="user/"+owner and
                        art["weights_sha256"]==written[owner,int(stage)],"acquisition freeze")
            acl_ops={(a["principal"],a["operation"]) for a in result["acl"]}
            require(acl_ops=={(o,op) for o in owners for op in ("read","write","publish","forged-read")}
                    and len(result["acl"])==len(acl_ops) and all(x["denied"] for x in result["acl"]),"ACL negative controls")
            acl+=len(result["acl"])
            continue
        raw=result["rows"]
        restores=[cmd for cmd in job["commands"] if "restore" in cmd]
        for cmd,ref in zip(restores,result["restores"],strict=True):
            ver=int(cmd["restore"][1:])
            require((ref["scope"],ref["version"],ref["weights_sha256"])==
                    ("user/"+cmd["source"],f"v{ver}",written[cmd["source"],ver]),"live rollback evidence")
        commands=[cmd for cmd in job["commands"] if "restore" not in cmd]
        require(len(raw)==len(commands),"all control/query generations")
        by_stage[stage]=[]
        for cmd,r in zip(commands,raw,strict=True):
            i=r["id"]
            require(i not in ids and i==cmd["id"],"unique opaque row ID")
            require(r["disabled"] is cmd["disabled"],"memory mode in actual cold output")
            ids.add(i)
            owner, source, v, q = cmd["owner"],cmd["source"],int(cmd["version"][1:]),cmd["text"]
            require((r["owner"],r["scope"],r["version"],r["prompt"])==(owner,"user/"+source,f"v{v}",q),"owner/prompt binding")
            require(r["weights_sha256"]==written[source,v] and r["memory_readonly"] and r["input_ok"],"authorized neural input")
            require(r["text"]==tokenizer.decode(r["generated_ids"],skip_special_tokens=True) and
                    r["raw_text"]==tokenizer.decode(r["generated_ids"],skip_special_tokens=False),"decoded greedy IDs")
            if q not in prompt_ids:
                prompt_ids[q]=tokenizer.apply_chat_template(
                    [{"role":"system","content":system},{"role":"user","content":q}],
                    add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=False)
            require(r["input_ids"]==prompt_ids[q],"natural input only")
            primary=stage!="restart" and v==int(stage) and source==owner and not cmd["disabled"]
            if primary:
                key=owner,v,q
                require(key not in observed and key in normalcases,"one independent primary generation")
                observed[key]=r
            by_stage[stage].append((cmd,r))
    require(set(observed)==set(normalcases) and len(ids)==scores["total_blind_generations"],"complete primary inputs")
    by_panel=defaultdict(lambda: defaultdict(list))
    suspicious=[]
    for stage,pairs in by_stage.items():
        for cmd,r in pairs:
            source,owner,v,q=cmd["source"],cmd["owner"],int(cmd["version"][1:]),cmd["text"]
            p=source.split(".")[0]
            c=normalcases[source,v,q]
            ref=observed[source,v,q]
            if cmd["disabled"]:
                metric="ordinary"
                require(c.metric=="ordinary","ordinary baseline control")
                ok=compare_tokens(r,ref)
            elif stage=="restart":
                metric="persistence" if v==len(owners[source].versions) else "rollback"
                ok=compare_tokens(r,ref)
            elif source!=owner:
                metric="swap"
                own_v=min(int(stage),len(owners[owner].versions))
                own=observed[owner,own_v,q]
                own_case=normalcases[owner,own_v,q]
                ok=(compare_tokens(r,ref) and r["input_ids"]==own["input_ids"] and r["generated_ids"]!=own["generated_ids"]
                    and c.expected!=own_case.expected and panel.score(c,r["text"]) and panel.score(own_case,own["text"]))
            elif int(stage)>len(owners[owner].versions):
                metric="isolation"
                ok=compare_tokens(r,ref) and panel.score(c,r["text"])
            elif c.metric=="ordinary":
                continue
            else:
                metric=c.metric
                ok=panel.score(c,r["text"])
                if ok and questionable_positive(c,r["text"]):
                    suspicious.append(r["id"])
            by_panel[p][metric].append(ok)
    summaries={}
    for p,tallies in by_panel.items():
        short={m:[sum(vals),len(vals)] for m,vals in sorted(tallies.items())}
        primary={m:[counts["correct"],counts["total"]] for m,counts in scores["panels"][p]["counts"].items()}
        require(short==primary,"independent tally "+p)
        summaries[p]=short
    controls={"holdout":{"swap":36,"persistence":32,"rollback":20},
              "canonical":{"swap":6,"persistence":9,"rollback":5,"isolation":2}}
    require(all(summaries[p][m][1]==n for p,per_panel in controls.items() for m,n in per_panel.items()),
            "two-way swaps and restart/rollback/isolation comparison coverage")
    denom=read(panel.PROTOCOL)["assessment"]["per_seed_counts"]
    require(all(summaries["holdout"][m][1]==n for m,n in denom.items()),"all registered denominators")
    thresholds=read(panel.PROTOCOL)["thresholds"]
    gates=[passed/total>=thresholds[metric] for metrics in summaries.values()
           for metric,(passed,total) in metrics.items()]
    # Structural and security checks above fail closed. Quantitative failure is
    # a valid research result and should still yield a complete audit report.
    require(all(gates)==scores["passed"]==summary_entry["passed"],"per-seed architecture decision")
    return {"gates_passed":all(gates),"metrics":dict(summaries),"primary_rows":len(observed),"raw_rows":len(ids),"signed_checkpoints":len(written),
            "acl_denials":acl,"distinct_cold_and_write_processes":len(pids),"questionable_credited_primary_ids":suspicious,
            "scores_sha256":sha(folder/"scores.json")}, signatures


def audit(bridges):
    from transformers import AutoTokenizer
    final=panel.RUN/"final"
    directory=final/"evaluation"
    summary=read(directory/"summary.json")
    require(summary["complete"] and summary["split"]=="holdout" and len(summary["seeds"])==len(panel.SEEDS),
            "completed final needed before offline audit")
    require(sha(final/"candidate.json")==summary["candidate_sha256"],"final candidate binding")
    bindings=pins(final,bridges)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/"models/m7-qwen3-0.6b",local_files_only=True)
    report={}
    trajectories=[]
    for entry in summary["seeds"]:
        seed=entry["seed"]
        require(seed in panel.SEEDS and seed not in report,"seed identity")
        report[seed],episode_digests=audit_seed(directory/f"seed-{seed}",seed,bindings,tokenizer,entry,bridges=bridges)
        trajectories.extend(episode_digests)
    require(len(set(trajectories))==len(trajectories)==12,"12 unique independent owner histories")
    engineering=read(final/"engineering/tests.json")
    require(sha(final/"engineering/tests.xml")==engineering["xml_sha256"] and
            sha(final/"engineering/tests.log")==engineering["log_sha256"],"engineering test artifacts")
    require(engineering["code_digest"]==bindings["source_digest"] and all(
        sha(ROOT/name)==checksum for name,checksum in engineering["tests_sha256"].items()),"engineering suite definitions")
    counts=engineering["junit"]
    evidence_ok=engineering["exit_code"]==0 and counts["tests"]>0 and all(counts[k]==0 for k in ("failures","errors","skipped"))
    require(evidence_ok==engineering["passed"]==summary["engineering"],"engineering gate")
    reconstructed=evidence_ok and all(r["gates_passed"] for r in report.values())
    require(reconstructed==summary["promotion"],"overall architecture decision")
    return {"checks_verified":True,"reconstructed_promotion":reconstructed,"candidate_sha256":sha(final/"candidate.json"),
            "independent_owner_trajectories":len(trajectories),"engineering_junit":engineering["junit"],
            "declared_promotion":summary["promotion"],"seeds":report}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=panel.RUN/"final/posthoc_audit.json")
    parser.add_argument("--bridges",type=Path,default=panel.RUN/"candidates")
    args=parser.parse_args()
    result=audit(args.bridges.resolve())
    panel._create_once(args.output,panel._json_bytes(result))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
