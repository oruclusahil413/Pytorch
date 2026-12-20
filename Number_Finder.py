import torch
import torch.nn as nn

x = torch.randn(1, 3, 64, 64)

conv_s1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
conv_s2 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
pool = nn.MaxPool2d(kernel_size=2, stride=2)

print(conv_s1(x).shape)  # torch.Size([1, 16, 64, 64])
print(conv_s2(x).shape)  # torch.Size([1, 16, 32, 32])
print(pool(x).shape)     # torch.Size([1, 16, 32, 32])
