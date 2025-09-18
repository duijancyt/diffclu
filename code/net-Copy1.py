import torch
import torch.nn.functional as F
import torch.nn as nn
def message_passing_forward(self, x):
    Vertical = [True, True, False, False]
    Reverse = [False, True, False, True]
    for ms_conv, v, r in zip(self.mp, Vertical, Reverse):
        x = self.mp(x, ms_conv, v, r)
    return x

def mp(x, conv, vertical=True,horizontal=False,reverse=False):
    nB, C,H, W = x.shape
    if vertical:
        slices = [x[:, :, i:(i + 1),:] for i in range(H)]
        dim = 2
    else:
        slices = [x[:, :, :,i:(i + 1)] for i in range(W)]
        dim = 3
    if reverse:
        slices = slices[::-1]
    out = [slices[0]]
    for i in range(1, len(slices)):
        out.append(slices[i] + F.relu(conv(out[i - 1])))
    if reverse:
        out = out[::-1]
    return torch.cat(out, dim=dim)

import torch
import torch.nn as nn
import torch.nn.functional as F

class LightweightResidualBlock(nn.Module):
    """轻量化的残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(LightweightResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
class LightweightResidualBlock_(nn.Module):
    """轻量化的残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(LightweightResidualBlock_, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out
class LightweightNet(nn.Module):
    """轻量化网络，适用于32x32单通道图像"""
    def __init__(self, num_classes=1,mp=0):
        super(LightweightNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)  # 输入是单通道图像
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False)  # 输入是单通道图像
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.mp=mp
        # 轻量化的残差块
        self.res_block1 = LightweightResidualBlock(16, 16)
        self.res_block2 = LightweightResidualBlock(16, 32, stride=2)
        self.res_block3 = LightweightResidualBlock(32, 64, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Linear(64, num_classes),nn.Sigmoid())


    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        if self.mp==1:
            out=mp(out,self.conv2)
        else:
            out = self.res_block1(out)
        out = self.res_block2(out)
        out = self.res_block3(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet18(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNet18, self).__init__()
        self.in_channels = 64
        
        # Initial convolution layer
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)
        
        # Final layers
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)
        
        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels * BasicBlock.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion),
            )

        layers = []
        layers.append(
            BasicBlock(
                self.in_channels,
                out_channels,
                stride,
                downsample
            )
        )
        self.in_channels = out_channels * BasicBlock.expansion
        
        for _ in range(1, blocks):
            layers.append(BasicBlock(
                self.in_channels,
                out_channels,
                stride=1
            ))
            
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)       # [B,3,224,224] -> [B,64,112,112]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)     # [B,64,112,112] -> [B,64,56,56]
        
        x = self.layer1(x)      # [B,64,56,56] -> [B,64,56,56]
        x = self.layer2(x)      # [B,64,56,56] -> [B,128,28,28]
        x = self.layer3(x)      # [B,128,28,28] -> [B,256,14,14]
        x = self.layer4(x)      # [B,256,14,14] -> [B,512,7,7]
        
        x = self.avgpool(x)     # [B,512,7,7] -> [B,512,1,1]
        x = torch.flatten(x, 1) # [B,512,1,1] -> [B,512]
        x = self.fc(x)          # [B,512] -> [B,num_classes]
        
        return x

