import numpy as np
import matplotlib.pyplot as plt

# 横坐标数据
x = ['very low', "low", "medium", "high"]

# 三条折线的数据
# y1 = np.array([491.8102, 1325.1881, 3631.6094, 15774.5039])  # 第一条折线
# y2 = np.array([203.2367, 981.7059, 2502.0366, 11595.1260])   # 第二条折线
# y3 = np.array([341.7500, 915.6104, 2866.1199, 14141.6475])  # 第三条折线
# y4 = np.array([343.4445, 345.6149, 332.8405, 344.4881])    # 第四条折线
# y5 = np.array([342.2903, 342.5419, 330.2763, 350.3494])    # 第五条折线
y1=np.array([590.3458251953125, 1385.2119140625, 3631.609375, 15774.50390625])
y2=np.array([279.09112548828125, 981.7059326171875, 2563.66650390625, 11900.7041015625])
y3=np.array([421.26123046875, 931.9056396484375, 2866.119873046875, 14141.6474609375])
y4=np.array([348.3828125, 368.6727600097656, 332.84051513671875, 344.4881286621094])
y5=np.array([179.8599090576172, 170.96133422851562, 123.18511199951172, 127.14051055908203])
import numpy as np


def calculate_psnr(mse):
    # 计算PSNR
    max_value=np.array([10.757365226745605+14.660192489624023,11.950136184692383+13.399020195007324,13.555719375610352+12.959728240966797,19.65140724182129+13.73135757446289])
    psnr = 10 * np.log10((max_value ** 2) / mse)
    return psnr


y2 = y2 / 648
y3 = y3 / 648
y4 = y4 / 648
y5 = y5 / 648
# 对每个 y 值进行数学运算
y1 = calculate_psnr(y1)
y2 = calculate_psnr(y2)
y3 = calculate_psnr(y3)
y4 = calculate_psnr(y4)
y5 = calculate_psnr(y5)


# 绘制折线图
plt.plot(x, y1, marker='o', color='blue', label='Input')    # 第一条折线，圆形标记，蓝色
plt.plot(x, y2, marker='s', color='red', label='Gaussian Filtering')     # 第二条折线，方形标记，红色
plt.plot(x, y3, marker='^', color='green', label='DnCNN')   # 第三条折线，三角形标记，绿色
plt.plot(x, y4, marker='*', color='purple', label='3D-Unet')  # 第四条折线，星形标记，紫色
plt.plot(x, y5, marker='x', color='orange', label='3D-UNet with mp')  # 第五条折线，叉形标记，橙色

# 添加图例
plt.legend()

# 添加标题和坐标轴标签

plt.xlabel("Noise Level")
# plt.ylabel("MSE")
plt.ylabel("PSNR")
# 显示图表
plt.show()




'''snr=1
tensor(491.8102) tensor(203.2367) tensor(341.7500) tensor(343.4445) tensor(342.2903)
snr=2
tensor(1325.1881) tensor(981.7059) tensor(915.6104) tensor(345.6149) tensor(342.5419)
snr=4
tensor(3631.6094) tensor(2502.0366) tensor(2866.1199) tensor(332.8405) tensor(330.2763)
snr=8
tensor(15774.5039) tensor(11595.1260) tensor(14141.6475) tensor(344.4881) tensor(350.3494)



@ 2tensor(360.5542) 4 tensor(327.4906) 8 tensor(343.0232)
1
Max: 10.757365226745605
Min: -14.660192489624023
2
Max: 11.950136184692383
Min: -13.399020195007324
4
Max: 13.555719375610352
Min: -12.959728240966797
8
Max: 19.65140724182129
Min: -13.73135757446289

snr=4 (30, 50)
tensor(3631.4402) tensor(2563.4312) tensor(2865.2175) tensor(332.8448) tensor(330.2790)
(540, 740)
tensor(3629.5515) tensor(2560.4827) tensor(2847.8943) tensor(332.8601) tensor(330.3042)
random.randint(3840, 6400)
tensor(3624.6611) tensor(2542.8127) tensor(2718.1943) tensor(332.9207) tensor(330.5106)

tensor(3647.4937) tensor(2579.4690) tensor(2880.0198) tensor(332.8422) tensor(330.3032)
(3840, 6400)
tensor(3760.5737) tensor(2695.5605) tensor(2976.4900) tensor(332.7939) tensor(330.2374)
(15360, 25600)
tensor(4147.8955) tensor(3146.2864) tensor(3307.7295) tensor(332.7391) tensor(330.3537)'''