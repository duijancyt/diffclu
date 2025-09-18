import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
# UNet1D 模型（之前定义的代码）
class DoubleConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv1D(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up1D(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='linear', align_corners=True)
            self.conv = DoubleConv1D(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose1d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv1D(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffL = x2.size()[2] - x1.size()[2]
        x1 = F.pad(x1, [diffL // 2, diffL - diffL // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv1D, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet1D(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet1D, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv1D(n_channels, 64)
        self.down1 = Down1D(64, 128)
        self.down2 = Down1D(128, 256)
        self.down3 = Down1D(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down1D(512, 1024 // factor)
        self.up1 = Up1D(1024, 512 // factor, bilinear)
        self.up2 = Up1D(512, 256 // factor, bilinear)
        self.up3 = Up1D(256, 128 // factor, bilinear)
        self.up4 = Up1D(128, 64, bilinear)
        self.outc = OutConv1D(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


# 数据生成
def generate_sine_cosine_data(num_samples, length, freq=1.0):
    data = []
    labels = []
    for _ in range(num_samples):
        start = np.random.randint(3, size=1)[0]  # 返回[0,3)范围内的整数
        t = np.linspace(start, start + 10, length)
        sine_wave = np.sin(freq * t)
        cosine_wave = np.cos(freq * t)
        data.append(sine_wave)
        labels.append(cosine_wave)

    # data = np.array(data).reshape(length, 1,num_samples)  # [num_sequences, 256, 1]
    # labels = np.array(labels).reshape(length,1, num_samples)  # [num_sequences, 256, 1]
    return data, labels
# 超参数
num_samples = 1000
length = 50
learning_rate = 1e-3
epochs = 6

# 数据生成
X, Y = generate_sine_cosine_data(num_samples, length)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # [num_samples, 1, length]
Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(1)  # [num_samples, 1, length]

# 模型、损失函数和优化器
model = UNet1D(n_channels=1, n_classes=1, bilinear=True)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 训练
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, Y)
    loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.6f}")

# 测试
model.eval()
with torch.no_grad():
    test_input = X[:1]  # 取第一个样本
    test_output = model(test_input)
    test_output = test_output.squeeze().numpy()
    test_input = test_input.squeeze().numpy()
    true_output = Y[:1].squeeze().numpy()

# 可视化
plt.figure(figsize=(12, 6))
plt.plot(test_input, label="Input (Sine Wave)")
plt.plot(true_output, label="True Output (Cosine Wave)")
plt.plot(test_output, label="Predicted Output", linestyle="--")
plt.legend()
plt.title("Sine to Cosine Prediction")
plt.show()