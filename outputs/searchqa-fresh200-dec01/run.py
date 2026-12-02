"""Evaluate four pre-existing SearchQA skills once on an additional untouched ID panel."""
import hashlib
import json
import re
import shutil
import tempfile
import unicodedata
import zipfile
from copy import deepcopy
from pathlib import Path

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.model_identity import capture_model_identity
from repro.datasets.io import iter_records, load_split
from repro.datasets.manifests import freeze_splits, verify_manifest
from repro.datasets.searchqa import searchqa_example, _manifest_ids
from repro.experiments.baselines import run_baseline
from repro.serving.lifecycle import managed_transformers_server

root = Path(__file__).resolve().parent
prior = root.parent / "searchqa-seed-replication-1130"
seed = 20261201
n = 200


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    with (root / name).open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def panel():
    splits = _manifest_ids(Path("third_party/GraphSkillEvo/data/searchqa_id_split"))
    official = set(splits["test"])
    exclude = set(splits["train"] + splits["val"])
    prior_questions = set()
    for loc in map(Path, ("data/processed/searchqa", "data/pilot/searchqa")):
        for split in ("train", "val", "test"):
            for ex in load_split(loc, split, "searchqa"):
                exclude.add(ex.id)
                prior_questions.add(norm(ex.question))
    source = verify_manifest(Path("data/processed/searchqa"))["source"]
    raw = {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile("../data.zip") as archive:
        for name, info in source["raw_files"].items():
            member = "data/raw/lucadiliello--searchqa/" + source["revision"] + "/" + name
            path = Path(tmp) / Path(name).name
            with archive.open(member) as reader, path.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            assert file_sha256(path) == info["sha256"]
            for r in iter_records(path):
                key = r.get("key", r.get("id"))
                if key in exclude:
                    prior_questions.add(norm(r["question"]))
                elif key in official:
                    assert key not in raw
                    raw[key] = r
    assert set(raw) == official - exclude
    rank = lambda key: hashlib.sha256(f"{seed}\0searchqa\0test\0{key}".encode()).digest()
    chosen = []
    for key in sorted(raw, key=rank):
        q = norm(raw[key]["question"])
        if q and q not in prior_questions:
            chosen.append(searchqa_example(raw[key], "test"))
            prior_questions.add(q)
        if len(chosen) == n:
            break
    assert len(chosen) == n
    data = root / "panel"
    freeze_splits("searchqa", {"test": chosen}, data, {"test": n}, seed=seed, course_limits=False,
                  source={"revision": source["revision"], "raw_files": source["raw_files"],
                          "official_test_ids_sha256": file_sha256(Path("third_party/GraphSkillEvo/data/searchqa_id_split/test/items.json")),
                          "rule": "official test IDs only; exclude prior course/pilot IDs and normalized questions, including official train/val question matches; deterministic SHA-256 rank"})
    return data, verify_manifest(data)["splits"]["test"]["ids"]


def main():
    old = read(prior / "plan.json")
    frozen = read(prior / "freeze.json")["selected"]
    expected = {f"seed-{s}-{p}" for s in (1, 2) for p in ("original", "ablation")}
    assert set(frozen) == set(old["jobs"]) == expected
    for rec in frozen.values():
        assert file_sha256(Path(rec["skill"])) == rec["sha256"]
    save("design.json", dict(size=n, sampling_seed=seed, model=old["model"],
         skills={k:v["sha256"] for k,v in frozen.items()}, primary="coverage minus original EM averaged across fixed seeds 1,2",
         secondary="paired gains/losses and F1", test="two-sided exact sign flips by question on the sum of the two seed-specific EM differences",
         source_freeze=file_sha256(prior/"freeze.json"), runner_sha256=file_sha256(Path(__file__))))
    data, ids = panel()
    print("Frozen",len(ids),"new questions; verifying model",flush=True)
    model = next(iter(old["jobs"].values()))["model"]
    assert capture_model_identity(model,synthetic=False)["fingerprint_sha256"] == old["model"]
    results, scores = {}, {}
    with managed_transformers_server(model, root / "server"):
        for key,c in old["jobs"].items():
            cfg = deepcopy(c)
            cfg["experiment"].update(allow_test=True, profile="custom", output_root=str(root / key))
            cfg["data"].update(split_dir=str(data), manifest=str(data / "split_manifest.json"))
            print("Running",key,flush=True)
            path = run_baseline(cfg,split="test",saved_skill=Path(frozen[key]["skill"]))
            meta = read(path / "run_summary.json")
            if meta["status"] != "completed":
                raise RuntimeError(f"Incomplete inference: {path}")
            rows = [json.loads(line) for line in (path / "predictions.jsonl").read_text().splitlines()]
            assert [r["id"] for r in rows] == ids
            assert all(r["skill_id"] == frozen[key]["sha256"] and r["split"]=="test" for r in rows)
            scores[key] = rows
            results[key] = dict(path=str(path), em=meta["em"], f1=meta["f1"], n=n)
            save(key+"-result.json", results[key])
    by_question = [0]*n
    pairs = {}
    for s in (1,2):
        a,b = [scores[f"seed-{s}-{p}"] for p in ("original","ablation")]
        d=[int(y["em"])-int(x["em"]) for x,y in zip(a,b)]
        by_question=[x+y for x,y in zip(by_question,d)]
        pairs[s]=dict(gained=d.count(1),lost=d.count(-1),delta_em=sum(d)/n,
                      delta_f1=sum(y["f1"]-x["f1"] for x,y in zip(a,b))/n)
    dist={0:1}
    for d in filter(None,by_question):
        nxt={}
        for k,count in dist.items():
            for offset in (-d,d):
                nxt[k+offset]=nxt.get(k+offset,0)+count
        dist=nxt
    p=sum(v for k,v in dist.items() if abs(k)>=abs(sum(by_question)))/sum(dist.values())
    save("results.json", dict(results=results, paired=pairs, mean_delta_em=sum(by_question)/(2*n), p_em=p))
    print("All four conditions complete", flush=True)


if __name__ == "__main__":
    main()
