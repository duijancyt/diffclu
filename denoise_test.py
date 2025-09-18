import torch
from PIL import Image
from torchvision import transforms
from denoising_diffusion_pytorch import Unet, GaussianDiffusion

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. 网络结构与训练时完全一致
model = Unet(dim=64, dim_mults=(1, 2, 4, 8)).to(device)
diffusion = GaussianDiffusion(
    model,
    image_size=128,      # 与训练分辨率一致
    timesteps=1000,      # 与训练时相同
    sampling_timesteps=250,  # 用 DDIM 加速
).to(device)

# 2. 加载权重（只含模型参数）
ckpt = torch.load('results/model-700.pt', map_location=device)
model.load_state_dict(ckpt['model'])

# 3. 读一张干净图 → [-1,1]
tf = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Lambda(lambda t: t * 2 - 1)
])
clean = tf(Image.open('test.png').convert('RGB')).unsqueeze(0).to(device)

# 4. 人工加噪到任意时刻 t
t = torch.full((1,), 800, device=device, dtype=torch.long)  # 800/1000 步
noisy = diffusion.q_sample(clean, t)  # 一步加噪

# 5. 去噪还原
with torch.no_grad():
    denoised = diffusion.denoise(noisy, t)  # 从 t→0 完整采样链

# 6. 保存对比图
transforms.ToPILImage()((noisy[0] + 1) / 2).save('noisy.png')
transforms.ToPILImage()((denoised[0] + 1) / 2).save('denoised.png')
print('对比图已保存：noisy.png | denoised.png')