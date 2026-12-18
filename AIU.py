import torch
import torch.nn as nn
from Pandas import (X_i,Y_i,
                    X,Y)
from Plotting import roasting

device = torch.device ("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(143)

roasting(X_i,Y_i)



"----------------------------------"
perm = torch.randperm(len(X))
split = int(0.8 * len(X))
train_idx, val_idx = perm[:split], perm[split:]
"--------------------------------------------"