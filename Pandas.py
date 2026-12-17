import pandas as pd
import numpy as np
import torch

Dataframe=pd.read_csv("coffee_roasting_data.csv")

X=Dataframe[["temperature_c","duration_min"]].to_numpy
X=torch.tensor(X,dtype=torch.float32)

Y=Dataframe[["label"]].to_numpy
Y=torch.tensor(Y,dtype=torch.float32)
