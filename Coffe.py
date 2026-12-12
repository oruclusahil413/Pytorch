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

