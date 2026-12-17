import torch
import torch.nn as nn
from Pandas import X,Y
from Plotting import

device = torch.device ("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(143)



