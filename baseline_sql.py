import json
import sqlite3
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from data import ROOT, load_splits


def build_pairs_table(con, splits):
    # one row per candidate pair, tagged with which split it belongs to
    for split_name, data in splits.items():
        pairs = data.edge_label_index.t().tolist()
        labels = data.edge_label.tolist()
        rows = []
        for (u, v), label in zip(pairs, labels):
            rows.append((split_name, u, v, int(label)))
        con.executemany("INSERT INTO pairs VALUES (?, ?, ?, ?)", rows)

def get_features(train, val, test):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE edges(src INT, dst INT)")
    con.execute("CREATE TABLE pairs(split TEXT, u INT, v INT, label INT)")

    # only training edges go in, so val/test edges never leak into the features
    con.executemany("INSERT INTO edges VALUES (?, ?)", train.edge_index.t().tolist())
    con.execute("CREATE INDEX idx_src ON edges(src, dst)")
    con.execute("CREATE TABLE deg AS SELECT src AS node, COUNT(*) AS d FROM edges GROUP BY src")
    con.execute("CREATE INDEX idx_deg ON deg(node)")

    build_pairs_table(con, {"train": train, "val": val, "test": test})

    query = (ROOT / "sql" / "features.sql").read_text()
    df = pd.read_sql_query(query, con)
    con.close()

    # if the pair is itself a training edge, take it out of the degree counts
    # so the model can't just see the answer
    df["deg_u"] = df["deg_u"] - df["is_edge"]
    df["deg_v"] = df["deg_v"] - df["is_edge"]

    union = df["deg_u"] + df["deg_v"] - df["common_nbrs"]
    df["jaccard"] = df["common_nbrs"] / union.clip(lower=1)
    df["pref_attach"] = df["deg_u"] * df["deg_v"]

    for col in ["deg_u", "deg_v", "common_nbrs", "pref_attach"]:
        df[col] = np.log1p(df[col].clip(lower=0))

    return df



def run(seed=42):
    train, val, test = load_splits(seed)
    df = get_features(train, val, test)

    feature_cols = ["deg_u", "deg_v", "common_nbrs", "jaccard", "pref_attach"]
    train_df = df[df["split"] == "train"]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, train_df["label"])

    results = {}
    for split_name in ["val", "test"]:
        part = df[df["split"] == split_name]
        X = scaler.transform(part[feature_cols])
        probs = model.predict_proba(X)[:, 1]
        results[split_name] = {
            "roc_auc": float(roc_auc_score(part["label"], probs)),
            "avg_precision": float(average_precision_score(part["label"], probs)),
        }
    return results


if __name__ == "__main__":
    results = run()
    print(json.dumps(results, indent=2))
    
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "baseline.json").write_text(json.dumps(results, indent=2))