import json

import numpy as np

import baseline_sql
import gnn
from data import ROOT

SEEDS = [0, 1, 2, 3, 4]


def run_structure_only(seed):
    return gnn.run(seed, structure_only=True, regularize=True)


def run_gcn_no_reg(seed):
    return gnn.run(seed, regularize=False)


def run_gcn_reg(seed):
    return gnn.run(seed, regularize=True)


# order here is the order of the rows in the table
MODELS = [
    ("GCN, structure only (constant node features)", run_structure_only),
    ("SQL features + logistic regression", baseline_sql.run),
    ("GCN, no regularization", run_gcn_no_reg),
    ("GCN, dropout + weight decay", run_gcn_reg),
]


def mean_std(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def main():
    raw_results = {}
    table_rows = []

    for name, run_fn in MODELS:
        runs = []
        for seed in SEEDS:
            print(f"{name}  seed {seed}")
            runs.append(run_fn(seed))
        raw_results[name] = runs

        val_auc = [r["val"]["roc_auc"] for r in runs]
        test_auc = [r["test"]["roc_auc"] for r in runs]
        test_ap = [r["test"]["avg_precision"] for r in runs]
        table_rows.append(
            f"| {name} | {mean_std(val_auc)} | {mean_std(test_auc)} | {mean_std(test_ap)} |"
        )

    header = "| Model | Val ROC-AUC | Test ROC-AUC | Test avg. precision |\n|---|---|---|---|\n"
    table = header + "\n".join(table_rows)
    print("\n" + table)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "summary.md").write_text(f"Mean ± std over seeds {SEEDS}\n\n{table}\n")
    (out_dir / "summary.json").write_text(json.dumps(raw_results, indent=2))


if __name__ == "__main__":
    main()