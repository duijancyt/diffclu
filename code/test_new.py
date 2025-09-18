import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from net import *
from dataset import randsn
import numpy as np
import torch.nn.functional as F
import dill
import time
from tqdm import tqdm
# model = LightweightNet_nonbn(bn=0)
model = LightweightNet()
model.load_state_dict(torch.load("./FC.pth"))
s = time.time()
from dataset import *


snr=-6

size=(32,32)
len_train=5000
ktrain0=1
len_train=2000
ktrain0=1/2
kw=2

N = 1
A = 2
# N = 10
# A = 8.6
batch_size=32
lr=1e-4
epochs=20
phase=1
a = torch.ones(len_train)
a[:int(len_train*ktrain0)]=0

# train_dataset = randsn(size,a,len_train,N,A,phase=phase)
test_dataset = randpc_snr(size,a,len_train,snr,A)

test_loader = DataLoader(test_dataset, shuffle=False, batch_size=batch_size)
x,y=next(iter(test_loader))
print(x.shape)
def val(model):
    fa=0
    d=0
    acc=0
    total_correct = 0
    total_data = 0
    # model.eval()
    train_bar = tqdm(test_loader)
    for data in train_bar:
        images, labels = data
        outputs = model(images)
        threshold = 0.5
        predicted = (outputs.squeeze() > threshold).float()
        total_correct+= torch.eq(predicted, labels).sum().item()
        fa+=(predicted*(1-label)).sum().item()
        d+=(predited*labels).sum().item()
        total_data += labels.size(0)
    acc = 100 * total_correct / total_data
    return acc,fa * total_correct / total_data*2,d * total_correct / total_data*2
model.eval()
acc,fa,d=val(model)
print(acc,fa,d)