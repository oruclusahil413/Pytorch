import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Nümunə data yüklənməsi (X: [200, 2], Y: [200, 1])
X, Y = load_coffee_data()
X_tensor = torch.tensor(X, dtype=torch.float32)
Y_tensor = torch.tensor(Y, dtype=torch.float32)

# Normalizasiya (TensorFlow Normalization lay-nın ekvivalenti)
mean = X_tensor.mean(dim=0, keepdim=True)
std = X_tensor.std(dim=0, unbiased=False, keepdim=True)
X_norm = (X_tensor - mean) / std

# 200 nümunəni 1000 dəfə təkrarlayırıq -> (200000, 2)
Xt = X_norm.repeat(1000, 1)
Yt = Y_tensor.repeat(1000, 1)

# Batch-lərə bölmək üçün DataLoader (batch_size=32)
dataset = TensorDataset(Xt, Yt)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
class CoffeeRoastingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(2, 3)
        self.sigmoid1 = nn.Sigmoid()
        self.layer2 = nn.Linear(3, 1)
        self.sigmoid2 = nn.Sigmoid()

    def forward(self, x):
        a1 = self.sigmoid1(self.layer1(x))
        a2 = self.sigmoid2(self.layer2(a1))
        return a2

torch.manual_seed(1234)
model = CoffeeRoastingNet()

# Parametrlərin sayını yoxlayaq (Cəmi 13 parametr)
total_params = sum(p.numel() for p in model.parameters())
print(f"Ümumi parametrlər: {total_params}")

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 10
for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()  # 1. Qradiyentləri sıfırla
        predictions = model(batch_x)  # 2. İrəli yayılım (Forward pass)
        loss = criterion(predictions, batch_y)  # 3. Xətanı hesabla
        loss.backward()  # 4. Geri yayılım (Backpropagation)
        optimizer.step()  # 5. Parametrləri yenilə

        epoch_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss / len(train_loader):.4f}")

W1 = torch.tensor([[-8.94,  0.29, 12.89],
                   [-0.17, -7.34, 10.79]], dtype=torch.float32)
b1 = torch.tensor([-9.87, -9.28, 1.01], dtype=torch.float32)

W2 = torch.tensor([[-31.38],
                   [-27.86],
                   [-32.79]], dtype=torch.float32)
b2 = torch.tensor([15.54], dtype=torch.float32)

with torch.no_grad():
    model.layer1.weight.copy_(W1.T)
    model.layer1.bias.copy_(b1)
    model.layer2.weight.copy_(W2.T)
    model.layer2.bias.copy_(b2)

# Yeni test datası üzərində proqnoz
X_test = torch.tensor([
    [200.0, 13.9],   # Yaxşı qovrulma nümunəsi
    [200.0, 17.0]    # Pis qovrulma nümunəsi
])

# Eyni mean və std ilə normallaşdırırıq!
X_test_norm = (X_test - mean) / std

model.eval()
with torch.no_grad():
    probs = model(X_test_norm)
    decisions = (probs >= 0.5).int()

print("Ehtimallar:\n", probs)
print("Qərarlar:\n", decisions)
