"""Builds kaggle/run_judge/ (notebook + kernel-metadata.json) from ../judge_scoring.ipynb.

  python kaggle/build_kaggle_judge_run.py test    # 20 rows per split, to check validity and speed
  python kaggle/build_kaggle_judge_run.py full    # every row of data/mini
then: kaggle kernels push -p kaggle/run_judge --accelerator NvidiaTeslaT4 -t <seconds>
"""
import json
import sys
from pathlib import Path

OWNER = "adnaniqbalkantroo"
DATASET = f"{OWNER}/grpo-mini-context"
MODEL_KERNEL = f"{OWNER}/notebook04d7c815aa"          # the CPU notebook that downloaded Qwen3-8B
KERNEL = f"{OWNER}/grpo-judge-scoring"
HERE = Path(__file__).resolve().parent
mode = sys.argv[1]
assert mode in ("test", "full")

SETUP = '''# Kaggle setup (added by build_kaggle_judge_run.py): model onto local disk, notebook pointed at the uploaded data
import glob, json, os, shutil, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def find_dir(filename, check, root="/kaggle/input"):
    for p in sorted(glob.glob(f"{root}/**/{filename}", recursive=True)):
        if check(Path(p)):
            return Path(p).parent
    return None

def is_qwen3_8b(p):
    c = json.load(open(p))
    return c.get("model_type") == "qwen3" and c.get("num_hidden_layers") == 36

def read_speed(folder, limit=256 * 2**20):
    shard = max(folder.glob("*.safetensors"), key=lambda f: f.stat().st_size)
    t0, n = time.time(), 0
    with open(shard, "rb") as f:
        while n < limit:
            block = f.read(8 * 2**20)
            if not block:
                break
            n += len(block)
    return n / 2**20 / max(time.time() - t0, 1e-6)

data_dir = find_dir("train.jsonl", lambda p: (p.parent / "val.jsonl").exists() and (p.parent / "test.jsonl").exists())
assert data_dir, "the mini dataset is not attached"
attached = find_dir("config.json", is_qwen3_8b)
base = next(Path(d) for d in ("/kaggle/temp", "/kaggle/tmp", "/tmp") if Path(d).is_dir() and shutil.disk_usage(d).free > 25e9)
local = base / "qwen3-8b"

speed = read_speed(attached) if attached else 0.0
print(f"attached model: {attached} | sequential read {speed:.0f} MB/s", flush=True)
t0 = time.time()
if speed >= 50:
    local.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda f: shutil.copy(f, local / f.name), [f for f in attached.iterdir() if f.is_file()]))
    how = "copied from the attached input"
else:
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3-8B", local_dir=local, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    how = "downloaded from Hugging Face (attached input too slow or missing)"
gb = sum(f.stat().st_size for f in local.glob("*.safetensors")) / 1e9
print(f"model {how}: {gb:.1f} GB in {time.time() - t0:.0f}s -> {local}", flush=True)
print(f"data: {data_dir}", flush=True)

os.environ.update(DATA_DIR=str(data_dir), JUDGE_MODEL=str(local), JUDGE_DTYPE="float16", CHUNK_ROWS="256",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
__LIMIT__'''

nb = json.loads((HERE.parent / "judge_scoring.ipynb").read_text())
setup = SETUP.replace("__LIMIT__", 'os.environ["LIMIT"] = "20"          # test run: 20 rows per split' if mode == "test"
                      else 'os.environ.pop("LIMIT", None)        # full run')
first_code = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
nb["cells"].insert(first_code, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                "source": setup.splitlines(keepends=True)})
nb.setdefault("metadata", {})["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

out = HERE / "run_judge"
out.mkdir(exist_ok=True)
(out / "grpo-judge-scoring.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": KERNEL, "title": "grpo-judge-scoring", "code_file": "grpo-judge-scoring.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": [DATASET], "kernel_sources": [MODEL_KERNEL], "competition_sources": [], "model_sources": [],
    "machine_shape": "NvidiaTeslaT4"}, indent=2))
print(f"built {mode} run in {out}")
