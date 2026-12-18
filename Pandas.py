import pandas as pd
import numpy as np
import torch

Dataframe=pd.read_csv("coffee_roasting_data.csv")

X_i=Dataframe[["temperature_c","duration_min"]].to_numpy()
X=torch.tensor(X_i,dtype=torch.float32)

Y_i=Dataframe[["label"]].to_numpy()
Y=torch.tensor(Y_i,dtype=torch.float32)

"---------------------------------------"
mean = X_train.mean(dim=0, keepdim=True)
std = X_train.std(dim=0, correction=0, keepdim=True).clamp(min=1e-7)

X_train_n = (X_train - mean) / std
X_val_n = (X_val - mean) / std

train_loader = DataLoader(TensorDataset(X_train_n, Y_train), batch_size=32, shuffle=True)
"-------------------------------------------------------------------------------------"