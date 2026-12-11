import numpy as np
import torch
import torch.nn as nn

X_train=torch.tensor([[1.0],[2.0]])
Y_train=torch.tensor([[200],[300]])

linear_layer=nn.Linear(in_features=1,out_features=1)

with torch.no_grad():

    linear_layer.weight.copy_(torch.tensor([[200.0]]))
    linear_layer.bias.copy_(torch.tensor([100.0]))

print(linear_layer(X_train))
