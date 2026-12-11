import torch
import numpy as np
import torch.nn as nn

X_train = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=torch.float32)
Y_train = torch.tensor([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]], dtype=torch.float32)

model= nn.Sequential(
    nn.Linear(1, 1),
    nn.Sigmoid(),
)
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[2.0]]))
    model[0].bias.copy_(torch.tensor([-4.5]))

    output=model(X_train[0]).reshape(1, 1)

print(output)
