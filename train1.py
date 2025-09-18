import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as utils
from torch.autograd import Variable
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from Dataset import MyDataset
from utils import *
import matplotlib.pyplot as plt
import torch.nn.functional as F
import time
from unet_model import UNet
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="DnCNN")
parser.add_argument("--preprocess", type=bool, default=False, help='run prepare_data or not')
parser.add_argument("--batchSize", type=int, default=8, help="Training batch size")
parser.add_argument("--num_of_layers", type=int, default=17, help="Number of total layers")
parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
parser.add_argument("--milestone", type=int, default=30, help="When to decay learning rate; should be less than epochs")
parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
parser.add_argument("--outf", type=str, default="logs", help='path of log files')
parser.add_argument("--mode", type=str, default="B", help='with known noise level (S) or blind training (B)')
parser.add_argument("--noiseL", type=float, default=25, help='noise level; ignored when mode=B')
parser.add_argument("--val_noiseL", type=float, default=25, help='noise level used on validation set')
opt = parser.parse_args()


print('Loading dataset ...\n')
dataset_train = MyDataset(train=True)
dataset_val = MyDataset(train=False)
loader_train = DataLoader(dataset=dataset_train, num_workers=2, batch_size=opt.batchSize, shuffle=True)
print("# of training samples: %d\n" % int(len(dataset_train)))
# Build model
net = UNet(1,1)
# net=dnresnet34()
# net.apply(weights_init_kaiming)
criterion = nn.MSELoss(size_average=False)
# Move to GPU
device_ids = [0]
model = nn.DataParallel(net, device_ids=device_ids).cuda()
criterion.cuda()
# CPU
# model = net
# Optimizer
optimizer = optim.Adam(model.parameters(), lr=opt.lr)
# training
writer = SummaryWriter(opt.outf)
step = 0
noiseL_B = [0, 55]  # ingnored when opt.mode=='S'
for epoch in range(opt.epochs):
    if epoch < opt.milestone:
        current_lr = opt.lr
    else:
        current_lr = opt.lr / 10.
    # set learning rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    print('learning rate %f' % current_lr)
    for i,data in enumerate(loader_train):
        # training step
        model.train()
        model.zero_grad()
        optimizer.zero_grad()
        clean,noisy,mask=data['clean'],data['noisy'],data['mask']
        clean,noisy,mask = Variable(clean.cuda()), Variable(noisy.cuda()),Variable(mask.cuda())
        noise = Variable(noise.cuda())
        out_train = model(noisy)
        ##s
        print(out_train.shape)
        loss = criterion(out_train, clean) / (clean.size()[0] * 2)
        loss.backward()
        optimizer.step()
        # results
        model.eval()
        out_train = torch.clamp(model(imgn_train), 0., 1.)
        #### out_train = model(imgn_train)
        psnr_train = batch_PSNR(out_train, img_train, 1.)
        #n
        # loss = criterion(out_train, noise) / (imgn_train.size()[0] * 2)
        # loss.backward()
        # optimizer.step()
        # # results
        # model.eval()
        # out_train = torch.clamp(imgn_train - model(imgn_train), 0., 1.)
        # psnr_train = batch_PSNR(out_train, img_train, 1.)
        print("[epoch %d][%d/%d] loss: %.4f PSNR_train: %.4f" %
              (epoch + 1, i + 1, len(loader_train), loss.item(), psnr_train))
        # if you are using older version of PyTorch, you may need to change loss.item() to loss.data[0]
        if step % 10 == 0:
            # Log the scalar values
            writer.add_scalar('loss', loss.item(), step)
            writer.add_scalar('PSNR on training data', psnr_train, step)
        step += 1
    # the end of each epoch
    model.eval()
    # validate
    psnr_val = 0
    with torch.no_grad():
        for k,(img_val ,imgn_val) in enumerate(dataset_val):
            # training step
            img_val,imgn_val=torch.unsqueeze(img_val, dim=0),torch.unsqueeze(imgn_val, dim=0)
            # img_val= F.interpolate(img_val, size=(50, 50), mode='bilinear')
            # imgn_val= F.interpolate(imgn_val, size=(50, 50), mode='bilinear')
            # noise = imgn_val- img_val
            img_val, imgn_val = Variable(img_val.cuda()), Variable(imgn_val.cuda())
            imgn_val1=torch.reshape(imgn_val,(imgn_val.shape[0],imgn_val.shape[2],imgn_val.shape[3],imgn_val.shape[4]))
            out_val = torch.clamp(model(imgn_val), 0., 1.)
            # out_val = torch.clamp(imgn_val - model(imgn_val), 0., 1.)
            psnr_val += batch_PSNR(out_val, img_val, 1.)
    psnr_val /= len(dataset_val)
    print("\n[epoch %d] PSNR_val: %.4f" % (epoch + 1, psnr_val))
    writer.add_scalar('PSNR on validation data', psnr_val, epoch)
    # log the images
    # out_train = torch.clamp(model(imgn_train), -1., 1.)
    out_train = model(imgn_train)
    Img = utils.make_grid(img_train.data[0,:,:,:,:].transpose(0,1), nrow=4, normalize=True, scale_each=False)
    Imgn = utils.make_grid(imgn_train.data[0,:,:,:,:].transpose(0,1), nrow=4, normalize=True, scale_each=False)
    Irecon = utils.make_grid(out_train.data[0,:,:,:,:].transpose(0,1), nrow=4, normalize=True, scale_each=False)
    writer.add_image('clean image', Img, epoch)
    writer.add_image('noisy image', Imgn, epoch)
    writer.add_image('reconstructed image', Irecon, epoch)
    # save model
    torch.save(model.state_dict(), os.path.join(opt.outf,'s_u_'+time.strftime('%b%d%Y%H%M', time.localtime())+'.pth'))
    plt.imshow(img_val.data[0,0,19,:,:].cpu(), cmap=plt.cm.Reds,vmin=None,vmax=None)#这里设置颜色为红色，也可以设置其他颜色
    plt.colorbar()
    plt.show()
    plt.imshow(imgn_val.data[0,0,19,:,:].cpu(), cmap=plt.cm.Reds,vmin=None,vmax=None)#这里设置颜色为红色，也可以设置其他颜色
    plt.colorbar
    plt.show()
    plt.imshow(out_val.data[0,0,19,:,:].cpu(), cmap=plt.cm.Reds,vmin=None,vmax=None)#这里设置颜色为红色，也可以设置其他颜色
    plt.colorbar()
    plt.show()

