"""The "does more data help?" run.

  python kaggle/build_kaggle_big_run.py data          -> kaggle/big_run_data/  (private dataset: training rows, held-out pairs, old adapters)
  python kaggle/build_kaggle_big_run.py smoke|full    -> kaggle/run_big_<mode>/  (notebook + kernel-metadata.json)
then: kaggle kernels push -p kaggle/run_big_<mode> --accelerator NvidiaTeslaT4 -t <seconds>

The training code is grpo_tcr_training.ipynb itself; only the patches listed in PATCHES differ. The notebook on disk is not changed.
Light work only: this script reads and filters JSON lines, it never loads a model.
"""
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

OWNER = "adnaniqbalkantroo"
DATASET = f"{OWNER}/grpo-big-lexicon"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "big_run_data"
SEED, STEPS, N_EVAL = 42, 1600, 1000
MAX_PROMPT_CHARS, MAX_REPLY_CHARS = 600, 400                      # the mini dataset's own limits
OLD_ADAPTERS = {"lex100": "20261125-193231", "judge240": "20261126-232951"}


def read(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def root_key(prompt):                                             # same rule as mini_dataset.ipynb
    return re.sub(r"\s+", " ", prompt[0]["content"]).strip().casefold()


def split_of(prompt):
    b = int(hashlib.sha1(root_key(prompt).encode("utf-8")).hexdigest(), 16) % 100
    return "train" if b < 80 else "val" if b < 90 else "test"


def short(prompt):
    return sum(len(m["content"]) for m in prompt) <= MAX_PROMPT_CHARS


def key(*parts):
    return json.dumps(parts, ensure_ascii=False, sort_keys=True)


def build_data():
    DATA.mkdir(parents=True, exist_ok=True)
    # --- training rows: every short, distinct (prompt, reply) of the train bucket that has a lexicon reward ---
    found = {}
    for name in ("train", "val"):                                 # the two files that have reward rows (hh-rlhf's test split is left out)
        rewards = {w["prompt_id"]: w for w in read(ROOT / "data" / "grpo_rewards" / f"{name}.jsonl")}
        for r in read(ROOT / "data" / "grpo_prompts" / f"{name}.jsonl"):
            if r["source"] != "context" or not short(r["prompt"]) or len(r["reference"]) > MAX_REPLY_CHARS:
                continue
            if not r["reference"].strip() or split_of(r["prompt"]) != "train":
                continue
            w = rewards[r["prompt_id"]]
            assert w["reward_source"] == "lexicon" and int(w["prm_reward"]) == int(r["lexicon_reward"])
            k = key(r["prompt"], r["reference"])
            row = found.setdefault(k, {"row": r, "w": w, "labels": set()})
            row["labels"].add(int(w["prm_reward"]))
    kept = [v for v in found.values() if len(v["labels"]) == 1]   # same exchange labelled two ways -> dropped
    dropped = len(found) - len(kept)
    random.Random(SEED).shuffle(kept)
    write(DATA / "train.jsonl", [{"prompt_id": v["row"]["prompt_id"], "prompt": v["row"]["prompt"], "reference": v["row"]["reference"]} for v in kept])
    write(DATA / "rewards_train.jsonl", [{"prompt_id": v["row"]["prompt_id"], "prm_reward": int(v["w"]["prm_reward"]),
                                          "resp_tokens": v["w"]["resp_tokens"], "reward_source": "lexicon"} for v in kept])
    train_roots = {root_key(v["row"]["prompt"]) for v in kept}

    # --- validation / test rows and their pairs: the mini set with LEXICON rewards, unchanged ---
    mini_roots = set()
    for name in ("val", "test"):
        shutil.copy(ROOT / "data" / "mini" / f"{name}.jsonl", DATA / f"{name}.jsonl")
        shutil.copy(ROOT / "data" / "mini_rewards" / f"{name}.jsonl", DATA / f"rewards_{name}.jsonl")
        shutil.copy(ROOT / "data" / "mini" / f"pairs_{name}.jsonl", DATA / f"pairs_{name}.jsonl")
        for f in (f"{name}.jsonl", f"pairs_{name}.jsonl"):
            mini_roots |= {root_key(r["prompt"]) for r in read(DATA / f)}

    # --- new held-out pairs: test bucket, not already among the 91 mini test pairs ---
    old = {key(p["prompt"], p["chosen"], p["rejected"]) for p in read(DATA / "pairs_test.jsonl")}
    pool = {}
    for name in ("train", "val", "test"):
        for r in read(ROOT / "data" / "grpo_prompts" / f"{name}.jsonl"):
            if r["source"] != "final" or not short(r["prompt"]) or split_of(r["prompt"]) != "test":
                continue
            chosen, rejected = r["reference"], r["rejected"] or ""
            if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
                continue
            if max(len(chosen), len(rejected)) > MAX_REPLY_CHARS:
                continue
            pool[key(r["prompt"], chosen, rejected)] = {"prompt_id": r["prompt_id"], "subset": r["subset"], "prompt": r["prompt"],
                                                        "chosen": chosen, "rejected": rejected}
    contradicted = {k for k, p in pool.items() if key(p["prompt"], p["rejected"], p["chosen"]) in pool}
    usable = [p for k, p in sorted(pool.items()) if k not in contradicted and k not in old]
    evals = random.Random(SEED).sample(usable, N_EVAL)
    write(DATA / "eval_pairs.jsonl", evals)
    eval_roots = {root_key(p["prompt"]) for p in evals}

    assert not train_roots & eval_roots, "a conversation opener is in training and in the new test pairs"
    assert not train_roots & mini_roots, "a conversation opener is in training and in validation/test"

    for short_name, run in OLD_ADAPTERS.items():
        src = ROOT / "data" / "grpo_runs" / run / "adapter_best"
        shutil.copy(src / "adapter_config.json", DATA / f"{short_name}__adapter_config.json")
        shutil.copy(src / "adapter_model.safetensors", DATA / f"{short_name}__adapter_model.safetensors")
    (DATA / "dataset-metadata.json").write_text(json.dumps({"title": "grpo-big-lexicon", "id": DATASET, "licenses": [{"name": "other"}]}, indent=2))

    counts = Counter(int(v["w"]["prm_reward"]) for v in kept)
    stats = {"train_rows": len(kept), "train_by_reward": {str(c): counts[c] for c in (1, 0, -1)}, "dropped_conflicting_labels": dropped,
             "usable_heldout_pairs": len(usable), "eval_pairs": len(evals), "no_repeat_steps": counts[-1] // 2}
    (HERE / "big_run_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


SETUP = '''# Kaggle setup (added by build_kaggle_big_run.py)
import glob, json, os, shutil, subprocess, sys
from pathlib import Path

# the Kaggle image has an old torchao that peft refuses to load; nothing here uses it, so remove it from this session
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

hit = sorted(glob.glob("/kaggle/input/**/eval_pairs.jsonl", recursive=True))
assert hit, "the dataset is not attached"
SRC = Path(hit[0]).parent
base = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("/tmp")
mini, rew, ada = base / "mini", base / "rewards", base / "adapters"
for d in (mini, rew):
    d.mkdir(parents=True, exist_ok=True)
for f in SRC.glob("*.jsonl"):
    if f.name.startswith("rewards_"):
        shutil.copy(f, rew / f.name[len("rewards_"):])
    else:
        shutil.copy(f, mini / f.name)
for f in SRC.glob("*__adapter_*"):
    name, fname = f.name.split("__")
    (ada / name).mkdir(parents=True, exist_ok=True)
    shutil.copy(f, ada / name / fname)
os.environ.update(MINI_DIR=str(mini), REWARD_DIR=str(rew), OLD_ADAPTER_DIR=str(ada), EVAL_PAIRS=str(mini / "eval_pairs.jsonl"),
                  DTYPE="float32", MICRO_BATCH="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **__ENV__)
print("data ready:", sorted(p.name for p in mini.iterdir()), "| old adapters:", sorted(p.name for p in ada.iterdir()))'''

PATCHES = [  # (old text, new text): each must occur exactly once in the training notebook
    ("DTYPE = torch.float32 if DEVICE == \"cpu\" else torch.bfloat16",
     "DTYPE = getattr(torch, os.environ[\"DTYPE\"]) if os.environ.get(\"DTYPE\") else (torch.float32 if DEVICE == \"cpu\" else torch.bfloat16)\n"
     "SNAPSHOT_STEPS = {int(x) for x in os.environ.get(\"SNAPSHOT_STEPS\", \"\").split(\",\") if x}"),
    ("assert all(len(train_pools[c]) >= need[c] for c in need), \"a training class is too small for this many steps: lower STEPS or MIX\"",
     "print(\"passes through each class (above 1 means rows repeat):\", {c: round(need[c] / len(train_pools[c]), 2) for c in need})"),
    ("queues = {c: rng.sample(train_pools[c], len(train_pools[c])) for c in (1, -1, 0)}",
     "# whole shuffled passes, one after another: no row of a class repeats until that class has been used up\n"
     "queues = {c: [r for _ in range(need[c] // len(train_pools[c]) + 1) for r in rng.sample(train_pools[c], len(train_pools[c]))] for c in (1, -1, 0)}"),
    ("    log.append(rec)\n",
     "    rec[\"gpu_peak_gb\"] = torch.cuda.max_memory_allocated() / 2**30\n"
     "    log.append(rec)\n"
     "    if step in SNAPSHOT_STEPS:\n"
     "        model.save_pretrained(RUN_DIR / f\"adapter_step{step}\")\n"),
]

RULE = """## Held-out comparison on new preference pairs

Fixed before the run: the long run **clearly improves** only if its validation-selected checkpoint has higher preference accuracy than the untrained
model on the new pairs **and** the whole 95% interval of that paired difference is above zero. Everything else in the table is for reading, not for the verdict."""

EVAL_CELL = '''new_pairs = [json.loads(l) for l in open(os.environ["EVAL_PAIRS"], encoding="utf-8")][: int(os.environ.get("EVAL_LIMIT", 10**9))]
eval_sets = {"new_pairs": new_pairs, "mini_test_pairs": pairs["test"]}
old = Path(os.environ["OLD_ADAPTER_DIR"])
snap = sorted(SNAPSHOT_STEPS)
models = {"untrained": None, "lexicon_100_steps_old": old / "lex100", "judge_240_steps_old": old / "judge240"}
models.update({f"long_run_step{s}": RUN_DIR / f"adapter_step{s}" for s in snap})
models.update({f"long_run_step{STEPS}_last": RUN_DIR / "adapter_last", "long_run_best_on_val": RUN_DIR / "adapter_best"})


def margins(pr: list[dict], adapter: bool) -> np.ndarray:
    chosen = mean_logp([{"prompt": p["prompt"], "reference": p["chosen"]} for p in pr], adapter, micro=8)
    rejected = mean_logp([{"prompt": p["prompt"], "reference": p["rejected"]} for p in pr], adapter, micro=8)
    return chosen - rejected


M = {}
for i, (name, path) in enumerate(models.items()):
    if path is not None:
        model.load_adapter(str(path), adapter_name=f"m{i}")
        model.set_adapter(f"m{i}")
    M[name] = {s: margins(pr, adapter=path is not None) for s, pr in eval_sets.items()}
    if path is not None and name != "long_run_best_on_val":      # the best-on-validation checkpoint may be step 0 = untrained
        assert np.abs(M[name]["new_pairs"] - M["untrained"]["new_pairs"]).max() > 0, f"{name}: adapter had no effect"
    print("scored", name, flush=True)


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a minus b on the same pairs: accuracy difference and margin difference, each with a 95% interval half-width."""
    d = (a > 0).astype(float) - (b > 0).astype(float)
    m = a - b
    half = lambda x: float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
    return {"accuracy_diff": float(d.mean()), "accuracy_diff_95": half(d), "margin_diff": float(m.mean()), "margin_diff_95": half(m)}


summary = {s: {n: {"pairs": len(pr), "accuracy": float((M[n][s] > 0).mean()), "vs_untrained": paired(M[n][s], M["untrained"][s])} for n in models}
           for s, pr in eval_sets.items()}
for s in eval_sets:
    rows = [{"model": n, "preference accuracy": f"{v['accuracy']:.1%}",
             "vs untrained (points, 95%)": f"{100 * v['vs_untrained']['accuracy_diff']:+.1f} ± {100 * v['vs_untrained']['accuracy_diff_95']:.1f}",
             "margin change (95%)": f"{v['vs_untrained']['margin_diff']:+.3f} ± {v['vs_untrained']['margin_diff_95']:.3f}"} for n, v in summary[s].items()]
    print(f"\\n=== {s} ({len(eval_sets[s])} pairs)")
    print(pd.DataFrame(rows).set_index("model").to_string())

v = summary["new_pairs"]["long_run_best_on_val"]["vs_untrained"]
verdict = "CLEARLY IMPROVES" if v["accuracy_diff"] - v["accuracy_diff_95"] > 0 else "NO CLEAR IMPROVEMENT"
print(f"\\nVERDICT (rule fixed before the run): {verdict} | {100 * v['accuracy_diff']:+.1f} ± {100 * v['accuracy_diff_95']:.1f} points")
vs_first = {s: paired(M["long_run_best_on_val"][s], M[f"long_run_step{snap[0]}"][s]) for s in eval_sets}
print(f"long run (best) minus its own step-{snap[0]} snapshot, new pairs: "
      f"{100 * vs_first['new_pairs']['accuracy_diff']:+.1f} ± {100 * vs_first['new_pairs']['accuracy_diff_95']:.1f} points")

(RUN_DIR / "eval_summary.json").write_text(json.dumps({"verdict": verdict, "best_val_step": best["step"], "sets": summary, "best_vs_first_snapshot": vs_first}, indent=2))
with (RUN_DIR / "eval_margins.jsonl").open("w") as f:
    for s, pr in eval_sets.items():
        for j, p in enumerate(pr):
            f.write(json.dumps({"set": s, "prompt_id": p["prompt_id"], **{n: float(M[n][s][j]) for n in models}}) + "\\n")
print("saved", RUN_DIR / "eval_summary.json")'''


def build_notebook(mode):
    stats = json.loads((HERE / "big_run_stats.json").read_text())
    no_repeat = stats["no_repeat_steps"]
    if mode == "full":
        env = {"STEPS": str(STEPS), "EVAL_EVERY": "80", "SNAPSHOT_STEPS": f"240,{no_repeat}"}
    else:
        env = {"STEPS": "6", "EVAL_EVERY": "3", "SNAPSHOT_STEPS": "2,4", "EVAL_LIMIT": "40"}

    nb = json.loads((ROOT / "grpo_tcr_training.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None
    for old_text, new_text in PATCHES:
        hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old_text in "".join(c["source"])]
        assert len(hits) == 1 and "".join(hits[0]["source"]).count(old_text) == 1, f"patch does not apply exactly once: {old_text[:60]!r}"
        hits[0]["source"] = "".join(hits[0]["source"]).replace(old_text, new_text).splitlines(keepends=True)

    code_cell = lambda src: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}
    first_code = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
    nb["cells"].insert(first_code, code_cell(SETUP.replace("__ENV__", repr(env))))
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": RULE.splitlines(keepends=True)})
    nb["cells"].append(code_cell(EVAL_CELL))
    for c in nb["cells"]:                                          # syntax check only, nothing is executed
        src = "".join(c["source"])
        if c["cell_type"] == "code" and not src.lstrip().startswith("%"):
            compile(src.replace("from __future__ import annotations", ""), "cell", "exec")

    slug = "grpo-big-lexicon-run" if mode == "full" else "grpo-big-lexicon-smoke"
    out = HERE / f"run_big_{mode}"
    out.mkdir(exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [DATASET], "kernel_sources": [],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=2))
    print(f"built {out} with {env}")


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in ("data", "smoke", "full"), __doc__
    build_data() if sys.argv[1] == "data" else build_notebook(sys.argv[1])
