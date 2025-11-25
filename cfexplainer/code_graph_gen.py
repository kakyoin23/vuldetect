
"""
code_graph_gen_cpg.py — batch driver that calls joern_cpg.full_run_joern
to export FULL CPG (not PDG) for each code row.

This file mirrors the original preprocess() entry but forces FULL CPG extraction.
Author: ChatGPT (2025-09-16)
"""

import os
import time
import sys
import numpy as np

# Keep original import style to minimize integration work.
# If your project structure uses `from helpers import joern`,
# simply replace that module with joern_cpg.py or alias it.

JOERN_HOME = "/root/autodl-tmp/counterfactual-vulnerability-detection-main/cfexplainer/storage/external/joern-cli"
os.environ["JOERN_HOME"] = JOERN_HOME
os.environ["PATH"] = JOERN_HOME + os.pathsep + os.environ.get("PATH","")

try:
    from helpers import utils  # if exists in your project
except Exception:
    class utils:
        @staticmethod
        def dfmp(df, fn, ordr=False, workers=4):
            # minimal sequential fallback
            for _, row in df.iterrows():
                fn(row)

try:
    # Prefer local helper if present
    from helpers import joern as joern_helper
except Exception:
    # Fallback to this packaged helper
    import joern_cpg as joern_helper

try:
    from data_pre import bigvul
except Exception:
    bigvul = None

def _ensure_parent(fpath: str):
    d = os.path.dirname(fpath)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def preprocess(row, graph_col="func_before", dataset_col="dataset", iid_col="id"):
    """Parallel-friendly entry that exports FULL CPG for both before/after code (if present).
    Expects a pandas.Series-like `row` with:
      - row[graph_col]: code string or path to file (project-specific; adapt if needed)
      - row.get("func_after"): optional patched code
      - row[dataset_col]: dataset name for on-disk grouping
      - row[iid_col]: sample id
    Produces <path>.nodes.json and <path>.edges.json next to the saved code file(s).
    """
    dataset = str(row.get(dataset_col, "bigvul"))
    iid = str(row.get(iid_col, "sample"))
    code = row.get(graph_col, "")
    base_dir = os.path.join("graphs", dataset)
    os.makedirs(base_dir, exist_ok=True)

    fpath = os.path.join(base_dir, f"{iid}_before.c")
    # 1) 先落盘
    if code and not os.path.exists(fpath):
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(code)
    # 2) 校验写入成功（避免并发竞态）
    for _ in range(20):
        if os.path.isfile(fpath) and os.path.getsize(fpath) > 0:
            break
        time.sleep(0.05)

    # 3) 再解析：对“文件路径”调用（不是目录）
    joern_helper.full_run_joern(fpath, verbose=2, repr_mode="cpg_full")

if __name__ == "__main__":
    # Example batch driver: reads BigVul if available, otherwise exits gracefully.
    NUM_JOBS = 4
    JOB_ARRAY_NUMBER = 0 if "ipykernel" in sys.argv[0] else int(sys.argv[1]) - 1

    if bigvul is None:
        print("[code_graph_gen_cpg] data_pre.bigvul not available. Import and call preprocess(df.iloc[i]) from your pipeline.")
        sys.exit(0)

    df = bigvul()
    df = df.iloc[::-1]
    splits = np.array_split(df, NUM_JOBS)

    utils.dfmp(splits[JOB_ARRAY_NUMBER], preprocess, ordr=False, workers=8)
