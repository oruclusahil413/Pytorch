import pandas as pd
import numpy as np
import torch

Dataframe=pd.read_csv("coffee_roasting_data.csv")

X_i=Dataframe[["temperature_c","duration_min"]].to_numpy()
X=torch.tensor(X_i,dtype=torch.float32)

Y_i=Dataframe[["label"]].to_numpy()
Y=torch.tensor(Y_i,dtype=torch.float32)

