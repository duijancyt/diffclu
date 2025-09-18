# This is a sample Python script.
import torch
from net import *
from dataset import *
import torch
import argparse
import pandas as pd
import numpy as np
from torch.optim import lr_scheduler
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

size=(32,32)
len_train=1500
ktrain0=1/2
tempdir= "./fft1.pth"
fft = 1
snr=-8
batch_size=64
lr=1e-4
epochs=30
a = torch.ones(len_train)
a[:int(len_train*ktrain0)]=0
train_dataset = randpc_snr(size,a,len_train,snr,fft)
x,y=next(iter(train_dataset))
# print(x.shape)
#model = LightweightNet(mp=1)
model = ResNet18(num_classes=1)
model.to(device=device)
train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

x, y = next(iter(train_loader))
print(x.shape)
# x,y=next(iter(train_loader))
# model = FC(phase)
# print(model.pha.fc3layer[0].weight.data.flatten())

criterion = torch.nn.BCELoss()
# criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
# model=SignalClassifier()
# 损失函数和优化器
# criterion = torch.nn.CrossEntropyLoss()
# criterion=Pdloss(kw/len_train/ktrain0)
# criterion=nn.MSELoss()#SSEloss(2)
# optimizer = torch.optim.Adam(model.parameters(), lr=lr)
# 设置动态学习率
scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=0.9)


train_loss = []
train_acc = []
validate_loss = []
validate_acc = []
iteration = 1
def train(epoch):
    start = time.time()
    total_loss = 0
    total_correct = 0
    total_data = 0
    global iteration


    train_bar = tqdm(train_loader)
    for data in train_bar:
        
        images, labels =data
        # 训练模型
        # 梯度清零
        images=images.to(device=device)
        labels=labels.to(device=device)
        optimizer.zero_grad()
        # 正向传播
        outputs = model(images)
        # n_batch = images.size()[0]  # batchsize的大小
        # labels = labels.view(n_batch, GL_NUMGRID, GL_NUMGRID, -1)
        # labels = labels.permute(0,3,1,2)
        # loss = model.calculate_loss(labels)
        # total_loss += loss.item()
        # total_data += labels.size(0)
        threshold=0.5
        predicted = (outputs.squeeze() > threshold).float()
        total_data += labels.size(0)
        total_correct += torch.eq(predicted, labels).sum().item()
        # 计算损失
        loss = criterion(outputs.squeeze(), labels.float())
        total_loss += loss.item()
        
        forward = time.time()  # 记录结束时间
        epoch_time = forward - start  # 计算单次训练时间
        # 反向传播
        loss.backward()
        # 权重更新
        optimizer.step()
        backward=time.time()
        epoch_time = backward -forward # 计算单次训练时间

        total_data += 1#labels.size(0)
        iteration = iteration + 1

        # 更新学习率
        scheduler.step()
        #
    
    loss = total_loss / len(train_loader)
    acc = 100 * total_correct / total_data
    train_loss.append(loss)
    train_acc.append(acc)
    # weight_pha0.append(model.pha.fc3layer[0].weight.data.flatten())
    # weight_pha1.append(model.pha.fc3layer[2].weight.data.flatten()[0:500])
    # weight_pha2.append(model.pha.fc3layer[4].weight.data.flatten()[0:500])
    # weight_pha3.append(model.pha.fc3layer[6].weight.data.flatten()[0:500])
    # weight_amp0.append(model.amp.fc3layer[0].weight.data.flatten())
    # weight_amp1.append(model.amp.fc3layer[2].weight.data.flatten()[0:500])
    # weight_amp2.append(model.amp.fc3layer[4].weight.data.flatten()[0:500])
    # weight_amp3.append(model.amp.fc3layer[6].weight.data.flatten()[0:500])
    # weight_cls.append(model.cls.weight.data.flatten()[0:500])
    # weight_cls.append(torch.std(model.cls.weight.data.flatten()))
    # weight_pha0.append(torch.std(model.pha.fc3layer[0].weight.data.flatten()))
    # weight_pha1.append(torch.std(model.pha.fc3layer[2].weight.data.flatten()))
    # weight_amp0.append(torch.std(model.amp.fc3layer[0].weight.data.flatten()))
    # weight_amp1.append(torch.std(model.amp.fc3layer[2].weight.data.flatten()))


    end=time.time()
    epoch_time = end-start # 计算单次训练时间

    print(f"Epoch [{epoch + 1}], Loss: {loss:.4f},time:{epoch_time}")
    return loss
    




model.train()
# images = torch.stack([train_loader[i][0] for i in range(len(train_loader))])
# labels = torch.tensor([train_loader[i][1] for i in range(len(train_loader))])
best_loss=train(0)
# torch.save(model.state_dict(),tempdir)
for i in range(1,epochs):

    loss=train(i)
    # if loss<best_loss:
    #     torch.save(model.state_dict(),tempdir)
#     validate(i)
#

# ##val
# lPfa=[]
# lPd=[]
# gates = np.power(10,np.arange(-1.2,0,0.05)) #虚警率
# gates=np.insert(gates,0,0)
# gates=np.append(gates,1)
# for gate in gates:
#     fa, d = val(gate)
#     Pfa = fa / len_train / ktrain0
#     Pd = d / len_train #/(1-ktrain0)
#     print(Pfa,Pd)
#     lPfa.append(Pfa)
#     lPd.append(Pd)
# ##
import time

torch.save(model,"{:.2f}".format(ktrain0)+'_'+str(epochs)+time.strftime('%H%M', time.localtime())+str(fft)+".pt")

model.load_state_dict(torch.load(tempdir))
torch.save(model.state_dict(),"{:.2f}".format(ktrain0)+'_'+str(epochs)+str(fft)+time.strftime('%H%M', time.localtime())+str(fft)+".pth")
epoch = np.arange(1, epochs + 1)
dataframe = pd.DataFrame({'epoch': epoch,
                          'train loss': train_loss,
                          'train accuracy': train_acc,
                          })
dataframe.to_csv(time.strftime('%b%d%Y%H%M', time.localtime())+"loss&acc.csv")

# std=0
# for i in range(14999):
#     x,_=train_dataset[i]
#     std=std+torch.mean(abs(x))


len_train=100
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
snr=-6
# train_dataset = randsn(size,a,len_train,N,A,phase=phase)
test_dataset = randpc_snr(size,a,len_train,snr,fft)
x,y=next(iter(test_dataset))
test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size)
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
        images=images.to(device=device)
        labels=labels.to(device=device)
        outputs = model(images)
        threshold = 0.5
        predicted = (outputs.squeeze() > threshold).float()
        total_correct+= torch.eq(predicted, labels).sum().item()
        fa+=(predicted*(1-labels)).sum().item()
        d+=(predicted*labels).sum().item()
        total_data += labels.size(0)
    acc = 100 * total_correct / total_data
    return acc,fa * total_correct / total_data*2,d * total_correct / total_data*2
model.eval()
acc,fa,d=val(model)
print(acc,fa,d)


