import torch
import torch.nn as nn

input= torch.tensor([1.0,2.0,3.0])
neurons=nn.Linear(in_features=3,out_features=1)
output=neurons(input)
print(output)

print(neurons.weight @ input+neurons.bias)