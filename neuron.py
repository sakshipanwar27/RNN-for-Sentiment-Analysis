import torch
import torch.nn as nn

torch.manual_seed(42)
inputs = torch.tensor([1.0, 2.0, 3.0]) # vectors

neuron = nn.Linear(in_features=3, out_features=1) #input and output features
output = neuron(inputs)

#print(output)

# print(neuron.weight @ inputs + neuron.bias)
# print(neuron.bias)
print(neuron.weight)