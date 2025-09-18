import tarfile, pathlib

tar_path  = 'D:\cjy3\denoising-diffusion-pytorch-main\cifar-10-python.tar.gz'
unpack_to = pathlib.Path("D:\cjy3\denoising-diffusion-pytorch-main\data\cifar")   # 空目录
unpack_to.mkdir(parents=True, exist_ok=True)

with tarfile.open(tar_path, 'r:gz') as t:
    t.extractall(unpack_to)