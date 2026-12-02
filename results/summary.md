Mean ± std over seeds [0, 1, 2, 3, 4]

| Model | Val ROC-AUC | Test ROC-AUC | Test avg. precision |
|---|---|---|---|
| GCN, structure only (constant node features) | 0.684 ± 0.011 | 0.667 ± 0.018 | 0.694 ± 0.018 |
| SQL features + logistic regression | 0.798 ± 0.025 | 0.785 ± 0.020 | 0.844 ± 0.012 |
| GCN, no regularization | 0.866 ± 0.017 | 0.871 ± 0.006 | 0.867 ± 0.005 |
| GCN, dropout + weight decay | 0.899 ± 0.017 | 0.903 ± 0.013 | 0.905 ± 0.009 |
