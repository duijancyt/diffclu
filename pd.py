import numpy as np
import matplotlib.pyplot as plt
import random
# 参数设置
N = 800
fs = 30e6
Ts = 1 / fs



M = 20  # 脉冲重复次数##
f0 = 8e9##
Tp = 20e-6
PRT = 2e-4
PRF = 1 / PRT##
B = 30e6
c = 3e8##
lambda_ = c / f0  # 波长
beta = B / Tp  # 调频斜率
lambda_ = c / f0  # 波长
beta = B / Tp  # 调频斜率
delta_R = c / (2 * B)                     # 距离分辨单元 [m]
delta_f = PRF / M                         # 多普勒分辨单元 [Hz]

# 初始化变量
echo = np.zeros((M, N), dtype=complex)  # 回波
echo_clutter = np.zeros((M, N), dtype=complex)  # 回波
echo_noise = np.zeros((M, N), dtype=complex)  # 回波+噪声
echo_fft = np.zeros((M, N), dtype=complex)  # FFT(回波)
echo_noise_fft = np.zeros((M, N), dtype=complex)  # FFT(回波+噪声)
multipath=5

def rectpuls(t, Tp):
    return np.where(np.abs(t) <= Tp / 2, 1, 0)

def near(A,x, y):
    rows, cols = A.shape
    for i in range(max(0, x - 1), min(rows, x + 2)):
        for j in range(max(0, y - 1), min(cols, y + 2)):
            if A[i, j] == 0.3:
                A[i, j] =0
    return A


def pd_generator(R0,v,SNR):
    sigma2 = 1 / (10 ** (np.array(SNR) / 10))  # 噪声方差
    # 每个脉冲的延迟
    tau = np.zeros(M)
    n = np.arange(N)
    t = n * Ts  # 时间范围
    # 发送信号 (本振信号)
    x = rectpuls(t, Tp) * np.exp(1j * np.pi * beta * t**2)
    # 接收信号
    y = np.zeros((M, N), dtype=complex)
    y_noise = np.zeros((M, N), dtype=complex)
    A=np.random.uniform(-0.5, 0.5, size=(len(R0)-1))
    A = np.insert(A, 0, 0)
    for target in range(len(R0)):
        for m in range(M):
            tm = 2 * (R0[target] - m * PRT * v[target]) / c
            y[m, :] += rectpuls(t - tm, Tp) * np.exp(1j * np.pi * beta * (t - tm)**2) * np.exp(-1j * 2 * np.pi * f0 * tm)*np.exp(A[target])
    for m in range(M):    
        X = np.fft.fftshift(np.fft.fft(x, N))
        Y = np.fft.fftshift(np.fft.fft(y[m, :], N))
        S = np.conj(X) * Y
        s = np.fft.ifft(S)
        echo[m, :] = s
        y_noise[m, :] = y[m, :] + np.sqrt(sigma2) * (np.random.randn(N) + 1j * np.random.randn(N))
        Y_noise = np.fft.fftshift(np.fft.fft(y_noise[m, :], N))
        S_noise = np.conj(X) * Y_noise
        s_noise = np.fft.ifft(S_noise)
        echo_noise[m, :] = s_noise
    mask = np.zeros((M, N), dtype=float)
    for target in range(len(R0)):
        # 距离索引
        r_idx = int(np.round(R0[target] / delta_R)) % N
        # 多普勒索引（自然顺序）
        fd = 2 * v[target] / lambda_
        d_idx = int(np.round(fd / delta_f)) % M
        mask[d_idx, r_idx] = 1
    echo_fft = np.fft.fft(echo, axis=0)
    echo_noise_fft = np.fft.fft(echo_noise, axis=0)
    return echo_fft, echo_noise_fft, mask   # 复数图，方便后面算局部 SNR
def target_local_snr(clean_rd, noise_rd, r_idx, d_idx, guard=2, train=5):
    M, N = clean_rd.shape
    sig_pow = np.abs(clean_rd[d_idx, r_idx])**2
    mask = np.ones((M, N), dtype=bool)
    # 保护带
    d_guard = np.arange(d_idx - guard, d_idx + guard + 1) % M
    r_guard = np.arange(r_idx - guard, r_idx + guard + 1) % N
    mask[np.ix_(d_guard, r_guard)] = False
    # 训练带
    d_train = np.arange(d_idx - train, d_idx + train + 1) % M
    r_train = np.arange(r_idx - train, r_idx + train + 1) % N
    train_mask = np.zeros((M, N), dtype=bool)
    train_mask[np.ix_(d_train, r_train)] = True
    train_mask &= mask  # 去掉保护带
    # noise_pow = np.mean(np.abs(noise_rd[train_mask])**2)
    noise_pow = np.mean(np.abs(noise_rd) ** 2)

    snr_linear = sig_pow / noise_pow
    snr_db = 10 * np.log10(snr_linear)
    return snr_linear, snr_db

if __name__ == '__main__':
    R0=[149*delta_R,109*delta_R,400*delta_R]
    v=[30,70,15]
    delta_R = c / (2 * B)  # 距离分辨力
    SNR=-30
    clean,noisy,mask=pd_generator(R0,v,SNR)
    det_fd=1/PRT/64
    det_v=det_fd*c/2/f0
    det_t=(1/fs)
    det_po=det_t*c/2
    print('测速精度:%fm/s',det_v);
    print('测距精度:%fm',det_po);
    dv=lambda_/2/M/PRT
    dr=c/2/B
    print('测速精度:%fm/s',det_v);
    print('距离分辨率:%fm',dr);
    V_max = lambda_*PRF/4
    print('最大不模糊速度:%fm/s',V_max)
    R_max = c/2/PRF
    print('最大不模糊距离:%fm',R_max)
    tensor_int=np.abs(noisy)
    area=slice(0,800)
    plt.figure(figsize=(15, 8))
    plt.imshow(tensor_int[:,area].squeeze(), cmap='Greys', aspect='auto', interpolation='none')
    plt.colorbar(label='Value (0: False, 1: True)')
    plt.title('20x800 Boolean Tensor Visualization')
    plt.xlabel('Width (800)')
    plt.ylabel('Height (20)')
    plt.show(block=True)
    tensor_int=np.abs(clean)
    area=slice(0,800)
    plt.figure(figsize=(15, 8))
    plt.imshow(tensor_int[:,area].squeeze(), cmap='Greys', aspect='auto', interpolation='none')
    plt.colorbar(label='Value (0: False, 1: True)')
    plt.title('20x800 Boolean Tensor Visualization')
    plt.xlabel('Width (800)')
    plt.ylabel('Height (20)')
    plt.show(block=True)
    tensor_int = mask #.astype(np.int32)#.numpy().astype(np.int32)
    plt.figure(figsize=(15, 8))
    plt.imshow(tensor_int[:,area].squeeze(), cmap='Greys', aspect='auto', interpolation='none')
    plt.colorbar(label='Value (0: False, 1: True)')
    plt.title('true')
    plt.xlabel('Width (800)')
    plt.ylabel('Height (20)')
    plt.show(block=True)
    peak_coords = []
    for i in range(len(R0)):
        fd = 2 * v[i] / lambda_
        d_idx = int(np.round(fd / delta_f)) % M
        r_idx = int(np.round(R0[i] / delta_R)) % N
        win = 3
        d_low, r_low = max(0, d_idx - win // 2), max(0, r_idx - win // 2)
        d_high, r_high = min(M, d_low + win), min(N, r_low + win)
        sub = np.abs(clean[d_low:d_high, r_low:r_high])
        dy, dx = np.unravel_index(sub.argmax(), sub.shape)
        d_peak = d_low + dy
        r_peak = r_low + dx
        peak_coords.append((r_peak, d_peak))
    snr_list = []
    for (r_pk, d_pk) in peak_coords:
        snr_lin, snr_db = target_local_snr(clean, noisy-clean, r_pk, d_pk)
        snr_list.append(snr_db)
        print(f"目标@{r_pk, d_pk}  局部 SNR = {snr_db:.2f} dB")
