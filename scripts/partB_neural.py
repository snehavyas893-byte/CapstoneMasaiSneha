"""Part B Stage 3: PyTorch challenger to the Stage 2 cancellation model."""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# the same fitted preprocessing as Stage 2
stage2 = joblib.load("models/cancel_pipeline.joblib")


def transform(frame):
    x = stage2.named_steps["prep"].transform(stage2.named_steps["features"].transform(frame))
    x = x.toarray() if hasattr(x, "toarray") else x
    return torch.tensor(np.asarray(x), dtype=torch.float32)


x_all, x_test = transform(train), transform(test)
y_all = torch.tensor(train["cancelled"].to_numpy(), dtype=torch.float32)
y_test = test["cancelled"].to_numpy()
fit_idx, val_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=train["cancelled"],
                                    random_state=SEED)
x_fit, y_fit, x_val, y_val = x_all[fit_idx], y_all[fit_idx], x_all[val_idx], y_all[val_idx]


class CancelMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # He initialisation
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)


n_in = x_all.shape[1]
model = CancelMLP(n_in)

# parameter count, two ways
by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_library = sum(p.numel() for p in model.parameters())
assert by_formula == by_library
print(f"parameters by formula {by_formula} | by library {by_library}")

pos_weight = (y_fit == 0).sum() / (y_fit == 1).sum()
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=256, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))

best_auc, best_epoch, waited, history, stopped = -1.0, 0, 0, [], None
for epoch in range(1, 61):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()             # 1. zero the gradients
        logits = model(xb)                # 2. forward pass
        loss = loss_fn(logits, yb)        # 3. loss
        loss.backward()                   # 4. backward pass
        optimizer.step()                  # 5. optimiser step
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(x_val)).numpy()
    auc = average_precision_score(y_val.numpy(), val_prob)
    lr = optimizer.param_groups[0]["lr"]
    history.append((epoch, f"{total / len(x_fit):.4f}", f"{auc:.4f}", f"{lr:.6f}"))
    scheduler.step(auc)
    if auc > best_auc:
        best_auc, best_epoch, waited = auc, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
        with torch.no_grad():
            best_logits = model(x_val).clone()   # model is in eval mode here
    else:
        waited += 1
        if waited >= 8:
            stopped = epoch
            break

# reload into a freshly constructed model and compare with the logits from training time
best_model = CancelMLP(n_in)
best_model.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
best_model.eval()
with torch.no_grad():
    val_logits = best_model(x_val)
    assert torch.allclose(val_logits, best_logits, atol=1e-6, rtol=0)
    val_prob = torch.sigmoid(val_logits).numpy()
    test_prob = torch.sigmoid(best_model(x_test)).numpy()
print(f"best epoch {best_epoch}, val PR AUC {best_auc:.4f}; checkpoint reload matches")


def cost(actual, flag):
    tn, fp, fn, tp = confusion_matrix(actual, flag).ravel()
    return (120 * fn + 15 * fp) / len(actual) * 1000


grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
nn_threshold = float(grid[int(np.argmin([cost(y_val.numpy(), (val_prob >= t).astype(int)) for t in grid]))])
with open("models/cancel_threshold.json") as f:
    lr_threshold = json.load(f)["threshold"]

results = []
for name, prob, threshold in [("Stage 2 logistic regression", stage2.predict_proba(test)[:, 1], lr_threshold),
                              ("Neural network", test_prob, nn_threshold)]:
    flag = (prob >= threshold).astype(int)
    results.append({"name": name, "threshold": threshold, "auc": average_precision_score(y_test, prob),
                    "recall": recall_score(y_test, flag), "precision": precision_score(y_test, flag),
                    "cost": cost(y_test, flag)})
    print(f"{name}: PR AUC {results[-1]['auc']:.4f} recall {results[-1]['recall']:.4f} "
          f"precision {results[-1]['precision']:.4f} cost {results[-1]['cost']:.0f}")

old, new = results
network_wins = new["cost"] < 0.95 * old["cost"] and new["auc"] > old["auc"]
choice = "neural network" if network_wins else "logistic regression"
advice = (
    f"Serve the {choice}. On the test set logistic regression has PR AUC {old['auc']:.3f} and costs INR "
    f"{old['cost']:.0f} per 1,000 orders; the network has {new['auc']:.3f} and INR {new['cost']:.0f}. "
    + ("The network's gain is large enough to justify being harder to explain and maintain."
       if network_wins else
       "The network does not show a clear enough gain. Logistic regression has readable coefficients, "
       "needs no PyTorch in production and is cheaper to run and retrain.")
)
assert len(advice.split()) <= 150

lines = ["# Part B Stage 3: Neural-network challenger", "", "## Architecture", "",
         f"Input {n_in} -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1. "
         "He initialisation on the linear layers.", "",
         f"Parameters: {by_formula} by formula, {by_library} by library (equal).", "",
         f"Loss: binary cross-entropy with logits, positive-class weight {float(pos_weight):.2f}. "
         "Optimiser: Adam. Batches of 256. Validation: 20% of training data, stratified, seed 42.", "",
         "## Training log", "", "| epoch | train loss | val PR AUC | learning rate |", "|---|---|---|---|"]
lines += ["| " + " | ".join(map(str, row)) + " |" for row in history]
lines += ["", (f"Early stopping triggered at epoch {stopped}; " if stopped else "The 60-epoch cap was reached; ")
          + f"best weights are from epoch {best_epoch}. The reload check passed.", "",
          "## Test comparison", "", "Each threshold was chosen by cost on training-side data only.", "",
          "| model | threshold | PR AUC | recall | precision | cost per 1,000 (INR) |", "|---|---|---|---|---|---|"]
lines += [f"| {r['name']} | {r['threshold']:.2f} | {r['auc']:.4f} | {r['recall']:.4f} | "
          f"{r['precision']:.4f} | {r['cost']:.0f} |" for r in results]
lines += ["", "## Recommendation", "", advice, ""]
with open("reports/partB_neural_challenger.md", "w") as f:
    f.write("\n".join(lines))
print("recommend:", choice, "| report written: reports/partB_neural_challenger.md")
