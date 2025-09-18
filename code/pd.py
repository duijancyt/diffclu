import numpy as np
import matplotlib.pyplot as plt

# 参数设置
N =1024
fs = 50e6
Ts = 1 / fs
R0 = 1500
v = 20  # 径向速度
M = 16 # 脉冲重复次数
f0 = 10e9
Tp = 5e-6
PRT =100e-6
PRF = 1 / PRT
B = 10e6
c = 3e8
lambda_ = c / f0  # 波长
beta = B / Tp  # 调频斜率
det_fd=1/PRT/64
det_v=det_fd*c/2/f0
det_t=(1/fs)
det_po=det_t*c/2
print('测速精度:%fm/s',det_v);
print('测距精度:%fm',det_po);

V_max = lambda_*PRF/4
print('最大不模糊速度:%fm/s',V_max)
R_max = c/2/PRF
print('最大不模糊距离:%fm',R_max)

# 信噪比 (dB)
SNR = [0, 10, 20]
multipath=5
sigma2 = 1 / (10 ** (np.array(SNR) / 10))  # 噪声方差
noise_index = 0  # 选择噪声方差的索引

# 初始化变量
echo = np.zeros((M, N), dtype=complex)  # 回波
echo_clutter = np.zeros((M, N), dtype=complex)  # 回波
echo_noise = np.zeros((M, N), dtype=complex)  # 回波+噪声
echo_fft = np.zeros((M, N), dtype=complex)  # FFT(回波)
echo_noise_fft = np.zeros((M, N), dtype=complex)  # FFT(回波+噪声)
multipath=5
# 手动实现 rectpuls 函数
def rectpuls(t, Tp):
    return np.where(np.abs(t) <= Tp / 2, 1, 0)

# 每个脉冲的延迟
tau = np.zeros(M)
for m in range(M):
    tau[m] = 2 * (R0 - m * PRT * v) / c

n = np.arange(N)
t = n * Ts  # 时间范围

# 发送信号 (本振信号)
x = rectpuls(t, Tp) * np.exp(1j * np.pi * beta * t**2)

# 接收信号
y = np.zeros((M, N), dtype=complex)
y_noise = np.zeros((M, N), dtype=complex)
for m in range(M):
    tm = tau[m]
    if multipath>0:
        y[m, :] =0.5* rectpuls(t - tm+multipath*Ts, Tp) * np.exp(1j * np.pi * beta * (t - tm+multipath*Ts) ** 2) * np.exp(-1j * 2 * np.pi * f0 * tm)
        y[m, :] +=0.5* rectpuls(t - tm-multipath*Ts, Tp) * np.exp(1j * np.pi * beta * (t - tm-multipath*Ts) ** 2) * np.exp(-1j * 2 * np.pi * f0 * tm)
    else:
        y[m, :] = rectpuls(t - tm, Tp) * np.exp(1j * np.pi * beta * (t - tm)**2) * np.exp(-1j * 2 * np.pi * f0 * tm)
    y_noise[m, :] = y[m, :] + np.sqrt(sigma2[noise_index] / 4) * (np.random.randn(N) + 1j * np.random.randn(N))
    clutter = np.sqrt(sigma2[noise_index]/4) * (np.random.rayleigh(scale=1, size=N) + 1j * np.random.rayleigh(scale=1, size=N))
    y_noise[m, :] += clutter  # 将杂波添加到噪声信号中
    # 脉冲压缩
    X = np.fft.fftshift(np.fft.fft(x, N))
    Y = np.fft.fftshift(np.fft.fft(y[m, :], N))
    Y_noise = np.fft.fftshift(np.fft.fft(y_noise[m, :], N))
    S = np.conj(X) * Y
    S_noise = np.conj(X) * Y_noise
    s = np.fft.ifft(S)
    s_noise = np.fft.ifft(S_noise)
    echo[m, :] = s
    echo_noise[m, :] = s_noise
# for m in range(M):
#     x= np.sqrt(sigma2[noise_index]) * (np.random.rayleigh(scale=1, size=N) + 1j * np.random.rayleigh(scale=1, size=N))
#     # 脉冲压缩
#     X = np.fft.fftshift(np.fft.fft(x, N))
#     Y = np.fft.fftshift(np.fft.fft(y[m, :], N))
#     S = np.conj(X) * Y
#     s = np.fft.ifft(S)
#     clutter[m, :]=s
# echo[4:6,100:120]=1e3
# 慢时间 FFT
# echo=echo+clutter
for n in range(N):
    echo_fft[:, n] = np.fft.fftshift(np.fft.fft(echo[:, n], M))
    echo_noise_fft[:, n] = np.fft.fftshift(np.fft.fft(echo_noise[:, n], M))

# 慢时间 iFFT
for n in range(N):
    echo_fft[:, n] = np.fft.fftshift(np.fft.fft(echo[:, n], M))
    echo_noise_fft[:, n] = np.fft.fftshift(np.fft.fft(echo_noise[:, n], M))

# 逆运算
echo_recovered = np.zeros((M, N), dtype=complex)
for n in range(N):
    # 逆频移
    echo_fft_unshifted = np.fft.ifftshift(echo_fft[:, n])
    # 逆傅里叶变换
    echo_recovered[:, n] = np.fft.ifft(echo_fft_unshifted)
# 绘图
r = t * c / 2  # 距离
f = np.linspace(-PRF / 2, PRF / 2, M)  # 频率
v = f * c / f0 / 2  # 速度


# 原始信号的 3D 图
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
X, Y = np.meshgrid(r, v)
ax.plot_surface(X, Y, np.abs(np.real(echo)), cmap='viridis')
ax.set_xlabel('Range (m)')
ax.set_ylabel('Velocity (m/s)')
ax.set_title('Original Signal')


# 脉冲压缩结果
plt.figure()
plt.imshow(np.abs(echo), extent=[0, r[-1], 0, M], aspect='auto', origin='lower')
plt.title('Pulse Compression')
plt.xlabel('Range (m)')
plt.ylabel('Slow Time')


# 脉冲多普勒处理
plt.figure()
plt.imshow(np.abs(echo_fft), extent=[0, r[-1], v[0], v[-1]], aspect='auto', origin='lower')
plt.title('Pulse Doppler Processing')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')

# 噪声影响
plt.figure()
plt.imshow(np.abs(echo_noise_fft), extent=[0, r[-1], v[0], v[-1]], aspect='auto', origin='lower')
plt.title('Echo with Noise')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')


plt.figure()
plt.imshow(np.abs(echo_recovered), extent=[0, r[-1], v[0], v[-1]], aspect='auto', origin='lower')
plt.title('Echo recovered')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')

plt.show()

