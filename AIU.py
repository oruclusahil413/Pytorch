import numpy as np
import torch
import torch.nn as nn

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
