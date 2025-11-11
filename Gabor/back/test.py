import torch
from torch import nn

from Gabor.back import resnext_101_32x4d_

if __name__ == '__main__':
    net = resnext_101_32x4d_.resnext_101_32x4d
    net = list(net.children())
    print(*net[8:])