"""PyTorch Geometric
    python gnn.py                    # dropout + weight decay (default)
    python gnn.py --no-reg           # no regularization
    python gnn.py --structure-only   # constant node features
"""
import argparse
import json
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.nn import GCNConv
from data import ROOT, load_splits

class Net(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, out_dim=64, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
        self.dropout = dropout

    def encode(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

    def decode(self, z, pairs):
        return (z[pairs[0]] * z[pairs[1]]).sum(dim=-1)

    

@torch.no_grad()
def evaluate(model, data):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    p = model.decode(z, data.edge_label_index).sigmoid().cpu().numpy()
    y = data.edge_label.cpu().numpy()
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def run(seed=42, structure_only=False, regularize=True,
        epochs=200, eval_every=5, verbose=False) -> dict:
    train, val, test = load_splits(seed)
    if structure_only:  # ablation: every node gets the same feature
        for d in (train, val, test):
            d.x = torch.ones(d.num_nodes, 1)

    torch.manual_seed(seed)
    model = Net(train.num_features, dropout=0.5 if regularize else 0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.01,
                           weight_decay=5e-4 if regularize else 0.0)

    best_val, best = -1.0, {}
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        z = model.encode(train.x, train.edge_index)
        out = model.decode(z, train.edge_label_index)
        loss = F.binary_cross_entropy_with_logits(out, train.edge_label.float())
        loss.backward()
        opt.step()
        if epoch % eval_every == 0:
            v_auc, v_ap = evaluate(model, val)
            if verbose:
                print(f"epoch {epoch:3d}  loss {loss.item():.4f}  val AUC {v_auc:.4f}")
            if v_auc > best_val:  # report test at the best validation epoch
                t_auc, t_ap = evaluate(model, test)
                best_val = v_auc
                best = {"epoch": epoch,
                        "val": {"roc_auc": v_auc, "avg_precision": v_ap},
                        "test": {"roc_auc": t_auc, "avg_precision": t_ap}}
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--no-reg", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    res = run(a.seed, structure_only=a.structure_only,
              regularize=not a.no_reg, verbose=True)
    print(json.dumps(res, indent=2))
    name = "gcn" + ("_noreg" if a.no_reg else "") + ("_structure_only" if a.structure_only else "")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(res, indent=2))
