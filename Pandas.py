import pandas as pd
import numpy as np
import torch

Dataframe=pd.read_csv("coffee_roasting_data.csv")

X_i=Dataframe[["temperature_c","duration_min"]].to_numpy()
X=torch.tensor(X_i,dtype=torch.float32)

Y_i=Dataframe[["label"]].to_numpy()
Y=torch.tensor(Y_i,dtype=torch.float32)

# Retrieve dimensions from A_prev's shape and dA's shape (≈2 lines)
# m, n_H_prev, n_W_prev, n_C_prev = None
# m, n_H, n_W, n_C = None

# Initialize dA_prev with zeros (≈1 line)
# dA_prev = None
