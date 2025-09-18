#
# from scipy import special as sp
# import numpy as np
# from scipy.stats import chi2
#
# def qfuncinv(y):
#     return np.sqrt(2) * sp.erfinv(1 - 2 * y)
#
# def qfunc(x):
#     return 0.5 - 0.5 * sp.erf(x / np.sqrt(2))
#
# def chi2_inv(pfa, df):
#     # 使用数值方法求解卡方分布的逆累积分布函数
#     # 这里使用scipy的chi2.ppf函数
#     return chi2.ppf(1 - pfa, df)
#
# def noncoherentPd(pfa, snrdb, numPulses, signal_df):
#     snr = np.power(10, snrdb/10)
#     q_pfa = chi2_inv(pfa, 2 * signal_df)  # 信号的自由度
#     return 1 - chi2.cdf(q_pfa**2 / (snr * numPulses + 1), 2 * (signal_df + 1))
#
# # 画图
# K = 8 #积累脉冲个数
# pfa = np.power(10,np.arange(-4.,-0.5,0.2)) #虚警率
# snrdb = 0 #输入信噪比
# signal_df = 1 # 信号的自由度，这里假设为1
# pd = []
# for i in range(0,len(pfa)):
#     pd_result = noncoherentPd(pfa[i], snrdb, K, signal_df)
#     pd.append(pd_result)
#
# import matplotlib.pyplot as plt
# plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线
#
# # 添加标题和标签
# plt.title('ROC curve')
# plt.xlabel('PFA')
# plt.ylabel('PD')
# plt.ylim(0,1.1)
#
# # 显示图例
# # plt.legend(['Noncoherent Detector'])
#
# # 显示图表
# plt.show()
#
# ###
#
# from scipy import special as sp
# import numpy as np
#
# def qfuncinv(y):
#     return np.sqrt(2) * sp.erfinv(1 - 2 * y)
#
# def qfunc(x):
#     return 0.5 - 0.5 * sp.erf(x / np.sqrt(2))
#
# def Qfunc(x):
#     return 1 - qfunc(x)
#
# def noncoherentPd(pfa, snrdb, numPulses, signal_power):
#     snr = np.power(10, snrdb/10)
#     theta = signal_power / (snr + signal_power)  # 非中心参数
#     return Qfunc(np.sqrt(2 * snr * numPulses / (theta + 1)) * qfuncinv(pfa))
#
# # 画图
# K = 10 #积累脉冲个数
# pfa = np.power(10,np.arange(-4.,-1.,0.2)) #虚警率
# snrdb = 2 #输入信噪比
# signal_power = 1 # 信号功率
# pd = []
# for i in range(0,len(pfa)):
#     pd_result = noncoherentPd(pfa[i], snrdb, K, signal_power)
#     pd.append(pd_result)
#
# import matplotlib.pyplot as plt
# plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线
#
# # 添加标题和标签
# plt.title('ROC curve')
# plt.xlabel('PFA')
# plt.ylabel('PD')
# plt.ylim(0,1.1)
#
# # 显示图例
# # plt.legend(['Noncoherent Detector'])
#
# # 显示图表
# plt.show()

import numpy as np
from scipy.stats import chi2

def noncoherentPd(pfa, snrdb, numPulses):
    threshold = chi2.ppf(1 - pfa, 2 * numPulses)  # 计算阈值
    print(threshold)
    return 1 - chi2.cdf(threshold /2, 2 * numPulses)  # 计算检测概率

# 画图
K = 8 # 积累脉冲个数
pfa = np.power(10,np.arange(-4.,-0.5,0.2)) # 虚警率
snrdb = 0 # 输入信噪比
pd = []
for i in range(0,len(pfa)):
    pd_result = noncoherentPd(pfa[i], snrdb, K)
    pd.append(pd_result)

import matplotlib.pyplot as plt
plt.semilogx(pfa, pd, '*-')  # '*'表示标记点，'-'表示连接线

# 添加标题和标签
plt.title('ROC curve')
plt.xlabel('PFA')
plt.ylabel('PD')
plt.ylim(0,1.1)

# 显示图例
# plt.legend(['Noncoherent Detector'])

# 显示图表
plt.show()