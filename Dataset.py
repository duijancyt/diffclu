import os
import os.path
import numpy as np
import math
import random
import h5py
import torch
import cv2
import glob
import torch.nn.functional as F
import torch.utils.data as udata
# from utils import *
import scipy.io as scio
import torch.nn.functional as F
import torch
import random

dtype1=torch.float32
root='dataset'
from pd import pd_generator

def numpy_tensor(image_np):
    # 将 NumPy 数组转换为 PyTorch tensor
    # image_tensor = torch.from_numpy(image_np).float()
    image_tensor=torch.tensor(image_np,dtype=torch.float32)
    return image_tensor
def numpy_tensor_s(image_np):
    # 将 NumPy 数组转换为 PyTorch tensor
    # image_tensor = torch.from_numpy(image_np).float()
    image_tensor=torch.tensor(image_np,dtype=torch.complex64)
    return image_tensor.unsqueeze(dim=0)
class MyDataset(udata.Dataset):
    def __init__(self,n_len,SNR):
        self.SNR_= SNR
        self.len=n_len
        self.dataset = []
  
        for i in range(n_len):
            target_num=random.randint(3, 5)
            R0=[random.randint(120, 2880) for _ in range(target_num)]
            v =[random.randint(-40, 40) for _ in range(target_num)]
            clean,noisy,mask=pd_generator(R0,v,SNR)
            self.dataset.append([clean,numpy_tensor_s(noisy),numpy_tensor(mask)])  # i作标签

    def __len__(self):
        return self.len

    def __getitem__(self, index): 
        return {'clean': self.dataset[index][0],'noisy':self.dataset[index][1],'mask':self.dataset[index][2]}


data=MyDataset(1,0)


