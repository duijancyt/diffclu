import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from net import FC,SignalClassifier
from dataset import randsn
import numpy as np
import torch.nn.functional as F
import dill
import time
size=8
len_test=int(1e5)
ktest=0.5
lr=1e-4
N =2
A =2
a = torch.ones(len_test)
a[:int(len_test*ktest)]=0
phase=1
# with open('./dataset_save.pkl','rb') as f:
#     dataset = dill.load(f)
dataset = randsn(size,a,len_test,N,A,phase=phase)
# test_loader=dataset
test_loader = DataLoader(dataset=dataset, shuffle=False)
images, labels =next(iter(test_loader))
# x,y=test_loader.dataset[-1]
print(images.shape)
# model=SignalClassifier()"D:\CJY\dataset\cfar\18_0.50_501024FC.pth"
# model = FC(phase)
# model.load_state_dict(torch.load("./FC.pth"))
print("x.shape")
model=torch.load("D:\CJY\dataset\cfar/18_0.50_200221FC.pt")
s = time.time()

def softmax(x, dim=0):
    if dim == 0:
        x=x.flatten()
        return torch.exp(x) / torch.sum(torch.exp(x))

    else:
        return torch.exp(x).T / torch.sum(torch.exp(x), axis=1)


images, labels =next(iter(test_loader))
def test(gate):
    correct = 0
    total = 0
    fa=0
    d=0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            outputs = model(images)
            # outputs=torch.sum(images**2)
            outputs= softmax(outputs, dim=0)
            # _, predicted = torch.max(outputs.data, dim=1)
            # outputs[0]=outputs[0]+outputs[2]
            predicted = torch.where(outputs.data[0]< gate, 1, 0)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            fa+= (predicted *(1-labels) ).sum().item()
            d+= (predicted *labels ).sum().item()

        print('FC trained model: accuracy on mymnist set:%d %%' % (100 * correct / total))
        return fa,d

lPfa=[]
lPd=[]
# gates=[1e-4,1e-3,1e-2,5e-2,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
gates = np.power(10,np.arange(-20,-3.1,1.2)) #虚警率
# images = torch.stack([test_loader[i][0] for i in range(len(test_loader))])
# labels = torch.tensor([test_loader[i][1] for i in range(len(test_loader))])
print("x.shape")
# gates=np.insert(gates,0,0)
#gates=np.append(gates,1)
for gate in gates:
    fa, d = test(gate)
    Pfa = fa / len_test / ktest
    Pd = d / len_test /(1-ktest)
    print(Pfa,Pd)
    lPfa.append(Pfa)
    lPd.append(Pd)
end = time.time()
epoch_time = end - s # 计算单次训练时间
print(f'  Time: {epoch_time:.4f} seconds')
from scipy import special as sp
import numpy as np

def thero0(snrdb):
    def qfuncinv(y):
        return np.sqrt(2) * sp.erfinv(1 - 2 * y)

    def qfunc(x):
        return 0.5 - 0.5 * sp.erf(x / np.sqrt(2))

    def coherentPd(pfa, snrdb, numPulses):
        snr = np.power(10, snrdb / 10)
        return qfunc(qfuncinv(pfa) - np.sqrt(numPulses * snr))

    ## 相参积累检测器的检测性能
    K =16 # 积累脉冲个数
    pfa = np.power(10, np.arange(-4., -0.4, 0.18))  # 虚警率
    pd = []
    for i in range(0, len(pfa)):
        pd_result = coherentPd(pfa[i], snrdb, K)
        pd.append(pd_result)
    return pfa,pd
def thero2(a,n):

    def qfuncinv(y):
        return np.sqrt(2) * sp.erfinv(1 - 2 * y)

    def qfunc(x):
        return 0.5 - 0.5 * sp.erf(x / np.sqrt(2))


    def coherentPd(pfa, a,n):
        ther=qfuncinv(pfa) * np.sqrt(2) * a * n - a
        return qfunc((ther-a**2)/np.sqrt(2)*a*n)
    [2]
    ## 相参积累检测器的检测性能
    K = 8#积累脉冲个数
    pfa = np.power(10,np.arange(-6.,0,0.2)) #虚警率
    pd = []
    for i in range(0,len(pfa)):
        pd_result = coherentPd(pfa[i], a*K,n)
        pd.append(pd_result)
    return  pfa,pd
import numpy as np
from scipy.stats import chi2
def thero1(snr0):


    def noncoherentPd(pfa, snr0, numPulses):
        threshold = chi2.ppf(1 - pfa, 2 * numPulses) # 计算阈值
        print(threshold)
        return 1 - chi2.cdf(threshold /(snr0+1) , 2 * numPulses)  # 计算检测概率

    # 画图
    K = 8  # 积累脉冲个数
    pfa = np.power(10, np.arange(-4., -0.5, 0.2))  # 虚警率

    pd = []
    for i in range(0, len(pfa)):
        pd_result = noncoherentPd(pfa[i], snr0, K)
        pd.append(pd_result)
    return pfa, pd
import matplotlib.pyplot as plt
pfa,pd=thero1(A**2/N**2)

#fa,pd=thero0(3)
plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线
# pfa,pd=thero2(A,N)
# plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线
# pfa,pd=thero1(A/N)
# plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线
font1 = {'family' : 'Times New Roman',
'weight' : 'normal',
'size'   : 23,
}
# 一个图上两条两种颜色的曲线，加个图例，然后字体大点，清晰度稍微高点。这个文档要发给外单位，咱们弄的稍微好看点

plt.xlabel('PFA',font1)
plt.ylabel('PD',font1)
lPfa=np.asarray(lPfa)
plt.semilogx(lPfa,lPd,'*-')
plt.legend(['Perfect','DeepLearning'],prop=font1)
plt.xlim(-0.1,1.1)

# pfa,pd=thero0(20*np.log10(A/N/2))
# plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线
# plt.legend(['Perfect','DeepLearning','Real part'],prop=font1)
#plt.legend(['ROC_t0','DeepLearning'],prop=font1)
plt.title("ROC curve",prop=font1)
plt.show()
fig=plt.gcf()
plt.savefig("a.jpg",dpi=600)
# acc=(np.asarray(lPd)-np.asarray(lPfa)+1)/2
# plt.plot(gates, lPd, '*-')  # '*'表示标记点，'-'表示连接线
# plt.plot(gates, lPfa, 'o-')  # '*'表示标记点，'-'表示连接线
# plt.plot(gates, acc)  # '*'表示标记点，'-'表示连接线
# plt.legend(['pd','pfa','acc'])
# plt.xlabel('gate')
# plt.ylim(0,1.1)
# std=0
# for i in range(9999):
#     x,_=dataset[i]
#     std=std+torch.mean(abs(x))

# #测试模型
#     k = int(size1 - P1_test * (1 + Pfa) * size1)
#     # value, index = torch.topk(y_train[:, 0], 1)
#     outputs=[]
#     for s in range(int(size1/batch)):
#         outputs_batch = svm(x_test[s*batch:s*batch+batch])
#         outputs.append(outputs_batch)
#     outputs_batch = svm(x_test[size1-size1%batch:size1])
#     outputs.append(outputs_batch)
#     outputs= torch.cat(outputs,dim=0)
#     outputs=softmax(outputs,dim=1).T
#     predicted = torch.where(outputs[:,0]<gate,1,0)
#     predicted=F.one_hot(predicted,num_classes=2)
#     print(torch.sum(predicted==y_test))
#     z=predicted.detach().numpy()
#     z=(z[:,0]<z[:,1])*1
#     z1=y_test.numpy()
#     z1=(z1[:,0]<z1[:,1])*1
#     print(sum(z==z1))
#     OPfa=sum((1-z1)*z)/sum(1-z1)
#     OPd=sum(z*z1)/sum(z1)
#     print(OPfa)
#     print(OPd)
#     print(sum(z==z1)/size1)
#     lPfa.append(OPfa)
#     lPd.append(OPd)
#
# if __name__ == '__main__':
#     test()



import dill


filename= 'D:/CJY/dataset/cfar/dnet_1e7_run.pkl'
dill.dump_session(filename)
with open('./dataset_save.pkl','wb') as f:
    dill.dump(dataset, f)