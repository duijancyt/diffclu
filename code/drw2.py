import numpy as np
import matplotlib.pyplot as plt


# 横坐标数据
x = ["small", "medium", "large"]

y1=np.array([3637.429931640625, 3725.518310546875, 4381.37646484375])
y2=np.array([2567.06201171875, 2618.804443359375, 3025.603759765625])
y3=np.array([2871.30029296875, 2952.0048828125, 3550.458251953125])
y4=np.array([332.8388671875, 332.8418884277344, 332.8497009277344])
y5=np.array([123.2166976928711, 123.61349487304688, 126.9124755859375])
# 三条折线的数据
# y1 = np.array([3647.4937,3760.5737,4147.8955]) # 第一条折线
# y2 = np.array([2579.4690,2695.5605,3146.2864]) # 第二条折线
# y3 = np.array([2880.0198,2976.4900,3307.7295]) # 第三条折线
# y4 = np.array([332.8422,332.7939,332.7391])
# y5 = np.array([330.3032,330.2374,330.3537])
def calculate_psnr(mse):
    # 计算PSNR
    max_value=13.555719375610352+12.959728240966797
    psnr = 10 * np.log10((max_value ** 2) / mse)
    return psnr

y1 = y1 / 648
y2 = y2 / 648
y3 = y3 / 648
y4 = y4 / 648
y5 = y5 / 648
# 对每个 y 值进行数学运算
# y1 = calculate_psnr(y1)
# y2 = calculate_psnr(y2)
# y3 = calculate_psnr(y3)
# y4 = calculate_psnr(y4)
# y5 = calculate_psnr(y5)

# 绘制折线图
plt.plot(x, y1, marker='o', color='blue', label='Input')    # 第一条折线，圆形标记，蓝色
plt.plot(x, y2, marker='s', color='red', label='Gaussian Filtering')     # 第二条折线，方形标记，红色
plt.plot(x, y3, marker='^', color='green', label='DnCNN')   # 第三条折线，三角形标记，绿色
plt.plot(x, y4, marker='*', color='purple', label='3D-Unet')  # 第四条折线，星形标记，紫色
plt.plot(x, y5, marker='x', color='orange', label='3D-UNet with mp')  # 第五条折线，叉形标记，橙色


# 添加图例
plt.legend()

# 添加标题和坐标轴标签
plt.ylabel("mse")
plt.xlabel("Missing value proportion")
# plt.ylabel("PSNR")

# 显示图表
plt.show()