import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as utils
from torch.autograd import Variable
from torch.utils.data import DataLoader
from Dataset import MyDataset
from utils import *
import matplotlib.pyplot as plt
import torch.nn.functional as F
import time
from unet import UNet
from utils.dice_score import dice_loss
dataset_train = MyDataset(1,0)
train_loader = DataLoader(dataset=dataset_train, num_workers=0, batch_size=8, shuffle=True)
print("# of training samples: %d\n" % int(len(dataset_train)))
# Build model
model= UNet(1,1)
batch=next(iter(train_loader))
images, true_masks = batch['noisy'], batch['mask']

assert images.shape[1] == model.n_channels, \
    f'Network has been defined with {model.n_channels} input channels, ' \
    f'but loaded images have {images.shape[1]} channels. Please check that ' \
    'the images are loaded correctly.'

images = images.to(dtype=torch.float32)
true_masks = true_masks.to(dtype=torch.long)

criterion = nn.CrossEntropyLoss() if model.n_classes > 1 else nn.BCEWithLogitsLoss()
masks_pred = model(images)
if model.n_classes == 1:
    loss = criterion(masks_pred.squeeze(1), true_masks.float())
    loss += dice_loss(F.sigmoid(masks_pred.squeeze(1)), true_masks.float(), multiclass=False)
else:
    loss = criterion(masks_pred, true_masks)
    loss += dice_loss(
        F.softmax(masks_pred, dim=1).float(),
        F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float(),
        multiclass=True
    )