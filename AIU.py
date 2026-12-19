import torch
import torch.nn as nn
from Pandas import (X_i,Y_i,
                    X,Y)
from Plotting import roasting

device = torch.device ("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(143)

roasting(X_i,Y_i)

# a_prev = None

# for h in range(n_H):                   # loop on the vertical axis
# for w in range(n_W):               # loop on the horizontal axis
# for c in range(n_C):           # loop over the channels (depth)

# Find the corners of the current "slice"