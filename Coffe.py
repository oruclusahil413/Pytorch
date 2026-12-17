import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from lab_coffee_utils import load_coffee_data, plt_roast, plt_network

plt.style.use('./deeplearning.mplstyle')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(1234)

X_np, Y_np = load_coffee_data()
X = torch.tensor(X_np, dtype=torch.float32)
Y = torch.tensor(Y_np, dtype=torch.float32).reshape(-1, 1)
print(X.shape, Y.shape)

plt_roast(X_np, Y_np)

def normalize(x, mean, std):
    return (x - mean) / std

print(f"Temperature Max, Min pre normalization: {X[:, 0].max():.2f}, {X[:, 0].min():.2f}")
print(f"Duration    Max, Min pre normalization: {X[:, 1].max():.2f}, {X[:, 1].min():.2f}")

mean = X.mean(dim=0, keepdim=True)
std = X.std(dim=0, correction=0, keepdim=True).clamp(min=1e-7)
Xn = normalize(X, mean, std)

print(f"Temperature Max, Min post normalization: {Xn[:, 0].max():.2f}, {Xn[:, 0].min():.2f}")
print(f"Duration    Max, Min post normalization: {Xn[:, 1].max():.2f}, {Xn[:, 1].min():.2f}")

def my_dense_torch(a_in, W, b):
    z = a_in @ W + b
    return torch.sigmoid(z)

def my_sequential_torch(x, W1, b1, W2, b2):
    a1 = my_dense_torch(x, W1, b1)
    a2 = my_dense_torch(a1, W2, b2)
    return a2

def my_predict_torch(x, W1, b1, W2, b2):
    return my_sequential_torch(x, W1, b1, W2, b2)

W1_tmp = torch.tensor([[-8.93,  0.29, 12.90],
                       [-0.10, -7.32, 10.81]], dtype=torch.float32)
b1_tmp = torch.tensor([-9.82, -9.28,  0.96], dtype=torch.float32)
W2_tmp = torch.tensor([[-31.18],
                       [-27.59],
                       [-32.56]], dtype=torch.float32)
b2_tmp = torch.tensor([15.41], dtype=torch.float32)

class CoffeeRoastingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(2, 3)
        self.layer2 = nn.Linear(3, 1)

    def forward(self, x):
        a1 = torch.sigmoid(self.layer1(x))
        logits = self.layer2(a1)
        return logits

    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x))

pretrained_model = CoffeeRoastingNet().to(device)
with torch.no_grad():
    pretrained_model.layer1.weight.copy_(W1_tmp.T)
    pretrained_model.layer1.bias.copy_(b1_tmp)
    pretrained_model.layer2.weight.copy_(W2_tmp.T)
    pretrained_model.layer2.bias.copy_(b2_tmp)

print("Total parameters:", sum(p.numel() for p in pretrained_model.parameters()))

X_tst = torch.tensor([
    [200.0, 13.9],
    [200.0, 17.0]
], dtype=torch.float32)
X_tstn = normalize(X_tst, mean, std)

manual_preds = my_predict_torch(X_tstn, W1_tmp, b1_tmp, W2_tmp, b2_tmp)

pretrained_model.eval()
with torch.no_grad():
    pt_preds = pretrained_model.predict_proba(X_tstn.to(device)).cpu()

yhat = (pt_preds >= 0.5).int()
print("Manual == nn.Module:", torch.allclose(manual_preds, pt_preds, atol=1e-5))
print(f"probabilities =\n{pt_preds}")
print(f"decisions =\n{yhat}")

def make_netf(net, norm_mean, norm_std):
    def netf(x):
        x_t = torch.as_tensor(x, dtype=torch.float32)
        x_tn = normalize(x_t, norm_mean, norm_std).to(device)
        net.eval()
        with torch.no_grad():
            return net.predict_proba(x_tn).cpu().numpy()
    return netf

plt_network(X_np, Y_np, make_netf(pretrained_model, mean, std))

perm = torch.randperm(len(X))
split = int(0.8 * len(X))
train_idx, val_idx = perm[:split], perm[split:]

X_train, Y_train = X[train_idx], Y[train_idx]
X_val, Y_val = X[val_idx], Y[val_idx]

train_mean = X_train.mean(dim=0, keepdim=True)
train_std = X_train.std(dim=0, correction=0, keepdim=True).clamp(min=1e-7)
X_train_n = normalize(X_train, train_mean, train_std)
X_val_n = normalize(X_val, train_mean, train_std)

train_loader = DataLoader(TensorDataset(X_train_n, Y_train), batch_size=32, shuffle=True)

trained_model = CoffeeRoastingNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(trained_model.parameters(), lr=0.01)

epochs = 1000
for epoch in range(1, epochs + 1):
    trained_model.train()
    epoch_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = trained_model(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * bx.size(0)

    if epoch % 200 == 0 or epoch == 1:
        trained_model.eval()
        with torch.no_grad():
            val_logits = trained_model(X_val_n.to(device))
            val_loss = criterion(val_logits, Y_val.to(device)).item()
            val_probs = torch.sigmoid(val_logits).cpu()
            val_acc = (val_probs >= 0.5).float().eq(Y_val).float().mean().item()
        train_loss = epoch_loss / len(train_loader.dataset)
        print(f"Epoch {epoch:4d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

trained_model.eval()
with torch.no_grad():
    trained_probs = trained_model.predict_proba(normalize(X_tst, train_mean, train_std).to(device)).cpu()
print("Trained probs:\n", trained_probs)
print("Trained decisions:\n", (trained_probs >= 0.5).int())

plt_network(X_np, Y_np, make_netf(trained_model, train_mean, train_std))

torch.save({
    "model_state": trained_model.state_dict(),
    "mean": train_mean,
    "std": train_std
}, "coffee_model.pt")
