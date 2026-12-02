# Link Prediction on Cora: SQL Features vs. GCN

I predict missing citation links in the Cora graph (2,708 papers, 5,278 citation edges) and compare
two approaches: hand-built structural features computed in SQL, and a 2-layer GCN in PyTorch Geometric.
I also test the GCN with and without regularization, and with node features removed.

## Approach
Edges are split 85/5/10 into train, validation, and test, with an equal number of random non-edges
as negatives. For the SQL baseline I load the training graph into SQLite and compute degree, common
neighbors, Jaccard similarity, and preferential attachment for each candidate pair, then fit logistic
regression. These features only use training edges, and if a candidate pair is itself a training edge,
I subtract it from the degree counts so the model can't see its own answer.

The GCN is a 2-layer encoder with a dot-product decoder, trained with binary cross-entropy. I run it
three ways: no regularization, dropout (0.5) plus weight decay (5e-4), and "structure only," where every
node's word features are replaced with a constant (this run also uses dropout and weight decay). Test
scores come from the epoch with the best validation AUC, and everything is averaged over 5 random splits.

[![Architecture diagram of samarthh01/cora-link-prediction](https://gitdiagram.com/samarthh01/cora-link-prediction/diagram.png)](https://gitdiagram.com/samarthh01/cora-link-prediction?utm_source=readme&utm_medium=picture)

## Results
Mean ± std over seeds 0 to 4.

| Model | Val ROC-AUC | Test ROC-AUC | Test avg. precision |
|---|---|---|---|
| GCN, structure only (constant node features) | 0.684 ± 0.011 | 0.667 ± 0.018 | 0.694 ± 0.018 |
| SQL features + logistic regression | 0.798 ± 0.025 | 0.785 ± 0.020 | 0.844 ± 0.012 |
| GCN, no regularization | 0.866 ± 0.017 | 0.871 ± 0.006 | 0.867 ± 0.005 |
| GCN, dropout + weight decay | 0.899 ± 0.017 | 0.903 ± 0.013 | 0.905 ± 0.009 |

## Findings
The best GCN beats the SQL baseline by about 0.118 test AUC (0.903 vs 0.785), much more than the
split-to-split spread.

The GCN depends heavily on the word features. With constant features, the
GCN drops to 0.667, below the SQL baseline, while the same setup with word features gets 0.903.

Dropout and weight decay add 0.032 AUC over the unregularized GCN (0.871 to 0.903). That's larger than
the std of either row, so it looks like a real improvement, though with only 5 splits I wouldn't
call it settled.

## Limitations
The structure-only GCN is a weak test, since constant features give it very little to work with. It
losing to the SQL baseline doesn't mean GNNs can't learn from structure. Giving it degree features or
learned node embeddings would be fairer. I also didn't tune hyperparameters (dropout, weight decay,
hidden size) beyond the defaults.

## Running it
    pip install -r requirements.txt
    python baseline_sql.py            # SQL baseline
    python gnn.py                     # GCN, dropout + weight decay
    python gnn.py --no-reg            # GCN, no regularization
    python gnn.py --structure-only    # structure-only ablation
    python run_all.py                 # everything, 5 seeds -> results/summary.md

Cora downloads automatically on first run. Splits and model initialization are seeded, so
`python run_all.py` reproduces the table on the same setup.
