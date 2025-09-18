import torch
from torch.utils.data import Dataset
import random
import torch.nn.functional as F
import numpy as np
GL_NUMBBOX = 2
GL_NUMGRID = 7
GL_CLASSES=['0']
def convert_bbox2labels(bbox):
    """将bbox的(cls,x,y,w,h)数据转换为训练时方便计算Loss的数据形式(7,7,5*B+cls_num)
    注意，输入的bbox的信息是(xc,yc,w,h)格式的，转换为labels后，bbox的信息转换为了(px,py,w,h)格式"""
    gridsize = 1.0/GL_NUMGRID
    labels = np.zeros((7,7,5*GL_NUMBBOX+len(GL_CLASSES)))  # 注意，此处需要根据不同数据集的类别个数进行修改
    if bbox[0]==-1:
        labels = labels.reshape(1, -1)
        return labels
    for i in range(len(bbox)//5):
        gridx = int(bbox[i*5+1] // gridsize)  # 当前bbox中心落在第gridx个网格,列
        gridy = int(bbox[i*5+2] // gridsize)  # 当前bbox中心落在第gridy个网格,行
        # (bbox中心坐标 - 网格左上角点的坐标)/网格大小  ==> bbox中心点的相对位置
        gridpx = bbox[i * 5 + 1] / gridsize - gridx
        gridpy = bbox[i * 5 + 2] / gridsize - gridy
        # 将第gridy行，gridx列的网格设置为负责当前ground truth的预测，置信度和对应类别概率均置为1
        labels[gridy, gridx, 0:5] = np.array([gridpx, gridpy, bbox[i * 5 + 3], bbox[i * 5 + 4], 1])
        labels[gridy, gridx, 5:10] = np.array([gridpx, gridpy, bbox[i * 5 + 3], bbox[i * 5 + 4], 1])
        labels[gridy, gridx, 10+int(bbox[i*5])] = 1
    labels = labels.reshape(1, -1)
    return labels
class randsn(Dataset):
    def __init__(self, input_size, label,len,N,A,phase):
        self.input_size=input_size
        self.label=label
        self.len=len
        # self.N=N*random.random()
        # self.A=A*random.random()
        self.N=N
        self.A=A


        self.phase=phase


    # 读取标签txt文件，并生成字典
    def generate_rand(self,label,input_c):
        epsi = 1e-4
        # N = 1
        # A = 1.62
        # N = float(self.N+torch.rand(1,1))
        # self.A = float(self.A+torch.rand(1,1))

        if self.phase:
            # A= self.A/4*torch.sqrt(torch.distributions.Chi2(4).sample((input_c,1)))
            # A =  torch.normal(0, self.A/2, size=(input_c, 1))
            # A = torch.ones(size=(input_c, 1))*(self.A / 2)**0.5
            # signal = torch.normal(0, N/2, size=(input_c, 1))
            #signal = torch.normal(0, self.N / 2, size=(input_c, 1)) + (self.A / 2) ** 0.5 * label * torch.ones(size=(input_c, 1))
            signal = torch.normal(0, self.N / 2, size=(input_c, 1)) + label * torch.normal(0, self.A / 2, size=(input_c, 1))

        else:
            # A=torch.normal(0, self.A, size=(input_c, 1))
            signal = torch.normal(0, self.N, size=(input_c, 1))+ self.A ** 0.5*label
            # signal=signal+label*A

        # if label == 0:
        #     # N=random.randint(0,2)
        #     n = 0
        #     target = random.sample(range(input_c), n)
        #     signal[target,:] = signal[target,:] + A[target,:]
        # elif label == 1:
        #     # N=random.randint(3,input_size)
        #     n = 8
        #     target = random.sample(range(input_c), n)
        #     signal[target,:] = signal[target,:] + A[target,:]
        # else:
        #     print("label error:label=", label)
        if self.phase:
            # im =torch.normal(0, self.N / 2, size=(input_c, 1))+torch.rand(input_c,1)*6.2832
            #im =torch.normal(0, self.N / 2, size=(input_c, 1)) + (self.A / 2) ** 0.5 * label * torch.ones(size=(input_c, 1))
            im = torch.normal(0, self.N / 2, size=(input_c, 1)) + label * torch.normal(0, self.A / 2, size=(input_c, 1))
            signal = torch.stack((signal,im),2)
            # signal=torch.permute(signal,(2,0,1))
            # signal = torch.cat((signal, im), 0)
            # signal=abs(signal)
        return signal

    def __getitem__(self, index):
        # label = F.one_hot(self.label[index].to(torch.int64), num_classes=2)
        label=self.label[index].to(torch.int64)
        data=self.generate_rand(self.label[index],self.input_size)

        return data, label

    def __len__(self):
        return self.len



class randrd(Dataset):
    def __init__(self, size, label,len,N,A):
        self.size=size
        self.label=label
        self.len=len
        self.N=N
        self.A=A



    # 读取标签txt文件，并生成字典
    def generate_rand(self,label,size):
        background=torch.randn(size)*0.2

        random_row = torch.randint(0, size[0], (1,)).item()  # 随机选择行
        random_col = torch.randint(0, size[1], (1,)).item()  # 随机选择列
        target=torch.zeros(size)
        target[random_row, random_col] =self.A

        clutter = torch.zeros(size)
        length=torch.randint(0, size[1], (1,)).item()
        random_row = torch.randint(0, size[1]-length + 1, (1,)).item()
        random_col = torch.randint(0, size[0] , (1,)).item()
        clutter[random_row:random_row+length, random_col] = 1

        signal=target*label+clutter+background
        return signal

    def __getitem__(self, index):
        # label = F.one_hot(self.label[index].to(torch.int64), num_classes=2)
        label=self.label[index].to(torch.int64)
        data=self.generate_rand(self.label[index],self.size)

        return data, label

    def __len__(self):
        return self.len




class randpc_snr(Dataset):
    def __init__(self, size, label, len, snr, fft):
        self.size = size
        self.label = label
        self.len = len
        self.fft=fft
        if snr==999:
            self.snr=random.randint(-6,6)
        else:
            self.snr = snr

    def rectpuls(self,t, Tp):
        return np.where(np.abs(t) <= Tp / 2, 1, 0)
    # 读取标签txt文件，并生成字典
    def generate_rand(self, label, size):
        # 参数设置
        N = 800
        fs = 50e6
        Ts = 1 / fs
        R0 = random.randint(0, 2400)
        v = random.randint(-70,70)
        M = 20  # 脉冲重复次数
        f0 = 10e9
        Tp = 5e-6
        PRT = 100e-6
        PRF = 1 / PRT
        B = 10e6
        c = 3e8
        lambda_ = c / f0  # 波长
        beta = B / Tp  # 调频斜率
        # 信噪比 (dB)
        SNR = self.snr
        multipath = 0

        sigma2 = 1 / (10 ** (SNR / 10))  # 噪声方差
        echo = np.zeros((M, N), dtype=complex)  # 回波
        echo_clutter = np.zeros((M, N), dtype=complex)  # 回波
        echo_noise = np.zeros((M, N), dtype=complex)  # 回波+噪声
        echo_fft = np.zeros((M, N), dtype=complex)  # FFT(回波)
        echo_noise_fft = np.zeros((M, N), dtype=complex)  # FFT(回波+噪声)


        # 每个脉冲的延迟
        tau = np.zeros(M)
        for m in range(M):
            tau[m] = 2 * (R0 - m * PRT * v) / c

        n = np.arange(N)
        t = n * Ts  # 时间范围

        x = self.rectpuls(t, Tp) * np.exp(1j * np.pi * beta * t ** 2)
        y = np.zeros((M, N), dtype=complex)
        y_noise = np.zeros((M, N), dtype=complex)
        for m in range(M):
            tm = tau[m]
            if multipath > 0:
                y[m, :] = 0.5*self.rectpuls(t - tm + multipath * Ts, Tp) * np.exp(
                    1j * np.pi * beta * (t - tm + multipath * Ts) ** 2) * np.exp(-1j * 2 * np.pi * f0 * tm)
                y[m, :] +=0.5* self.rectpuls(t - tm - multipath * Ts, Tp) * np.exp(
                    1j * np.pi * beta * (t - tm - multipath * Ts) ** 2) * np.exp(-1j * 2 * np.pi * f0 * tm)
            else:
                y[m, :] = self.rectpuls(t - tm, Tp) * np.exp(1j * np.pi * beta * (t - tm) ** 2) * np.exp(
                    -1j * 2 * np.pi * f0 * tm)

            if label:
                y_noise[m, :] = y[m, :] + np.sqrt(sigma2/ 4) * (np.random.randn(N) + 1j * np.random.randn(N))
            else:
                y_noise[m, :] = np.sqrt(sigma2/ 4) * (
                            np.random.randn(N) + 1j * np.random.randn(N))
            clutter = np.sqrt(sigma2) * (np.random.rayleigh(scale=1, size=N) + 1j * np.random.rayleigh(scale=1, size=N))
            y_noise[m, :] += clutter  # 将杂波添加到噪声信号中
            # 脉冲压缩
            X = np.fft.fftshift(np.fft.fft(x, N))
            Y = np.fft.fftshift(np.fft.fft(y[m, :], N))
            Y_noise = np.fft.fftshift(np.fft.fft(y_noise[m, :], N))
            S_noise = np.conj(X) * Y_noise
            s_noise = np.fft.ifft(S_noise)
            echo_noise[m, :] = s_noise

        for n in range(N):
            # echo_fft[:, n] = np.fft.fftshift(np.fft.fft(echo[:, n], M))
            echo_noise_fft[:, n] = np.fft.fftshift(np.fft.fft(echo_noise[:, n], M))
        if self.fft==0:
            arr=np.abs(echo_noise)
        else:
            arr=np.abs(echo_noise_fft)
        min_val = np.min(arr)
        max_val = np.max(arr)
        if min_val==max_val:
            return torch.tensor(arr).unsqueeze(0)
        # 计算归一化后的数组
        normalized_arr = (arr - min_val) / (max_val - min_val)
        labels=np.zeros((5))
        if label:
            labels[0]=0
            labels[1]=(R0/3-1)/800
            labels[2]=(10+v/7.5-1)/20
            labels[3],labels[4]=0.1,0.1
        else:
            labels[0]=-1
        # labels=convert_bbox2labels(labels)
        return torch.tensor(normalized_arr).unsqueeze(0)

    def __getitem__(self, index):
        # label = F.one_hot(self.label[index].to(torch.int64), num_classes=2)
        label = self.label[index].to(torch.int64)
        data = self.generate_rand(self.label[index], self.size).to(torch.float32)

        return data, label

    def __len__(self):
        return self.len



# import matplotlib.pyplot as plt
# import numpy as np
# len_train=5500
# ktrain0=10/11

# size=(32,32)

# len_train=1
# ktrain0=1
# kw=2
# a = torch.ones(len_train)
# a[:int(len_train*ktrain0)]=0
# N = 1
# A = 1
# # N = 10
# # A = 8.6
# snr=1
# batch_size=32
# lr=1e-4
# epochs=20
# phase=1
# train_dataset = randpc_snr(size,a,len_train,snr,A)
# tensor,_=next(iter(train_dataset))
# tensor=tensor.squeeze()
# # 获取张量的索引和值
# x, y = np.meshgrid(np.arange(tensor.shape[1]), np.arange(tensor.shape[0]))
# values = tensor.flatten()

# # 使用 matplotlib 绘制散点图
# # plt.figure(figsize=(8, 6))
# # plt.scatter(x.flatten(), y.flatten(), c=values, cmap='viridis', s=100)
# # plt.colorbar()  # 添加颜色条
# # plt.title("Target 0")
# # plt.show()
# plt.figure()
# plt.imshow(tensor, extent=[0, 3069, -75, 75], aspect='auto', origin='lower')
# # plt.title('Echo with Noise')
# # plt.xlabel('Range (m)')
# # plt.ylabel('Velocity (m/s)')
# plt.title("Target 0")
# plt.show()