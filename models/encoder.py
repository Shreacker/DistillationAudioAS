import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.modules.utils import _pair

class DilatedDSConv(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            dilation
    ):
        super().__init__()
        kernel_size, dilation = _pair(kernel_size), _pair(dilation)
        padding = tuple(d * (k - 1) // 2 for k, d in zip(kernel_size, dilation))

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=False
        )

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.relu(self.bn(x))

        return x

class SincConv(nn.Module):
    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel):
        return 700 * (10**(mel / 2595) - 1)

    def __init__(self,
                 out_channels,
                 kernel_size,
                 sample_rate=16000,
                 in_channels=1,
                 stride=1,
                 padding=0,
                 dilation=1,
                 bias=False,
                 groups=1,
                 mask=False):
        super().__init__()
        if in_channels != 1:

            msg = "SincConv only support one input channel (here, in_channels = {%i})" % (
                in_channels)
            raise ValueError(msg)
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate

        # Forcing the filters to be odd (i.e, perfectly symmetrics)
        if kernel_size % 2 == 0:
            self.kernel_size = self.kernel_size + 1
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.mask = mask
        if bias:
            raise ValueError('SincConv does not support bias.')
        if groups > 1:
            raise ValueError('SincConv does not support groups.')

        NFFT = 512
        f = int(self.sample_rate / 2) * np.linspace(0, 1, int(NFFT / 2) + 1)
        fmel = self.to_mel(f)
        fmelmax = np.max(fmel)
        fmelmin = np.min(fmel)
        filbandwidthsmel = np.linspace(fmelmin, fmelmax, self.out_channels + 1)
        filbandwidthsf = self.to_hz(filbandwidthsmel)

        self.mel = filbandwidthsf
        self.hsupp = torch.arange(-(self.kernel_size - 1) / 2,
                                  (self.kernel_size - 1) / 2 + 1)
        self.band_pass = torch.zeros(self.out_channels, self.kernel_size)
        for i in range(len(self.mel) - 1):
            fmin = self.mel[i]
            fmax = self.mel[i + 1]
            hHigh = (2*fmax/self.sample_rate) * \
                np.sinc(2*fmax*self.hsupp/self.sample_rate)
            hLow = (2*fmin/self.sample_rate) * \
                np.sinc(2*fmin*self.hsupp/self.sample_rate)
            hideal = hHigh - hLow

            self.band_pass[i, :] = Tensor(np.hamming(
                self.kernel_size)) * Tensor(hideal)

    def forward(self, x, mask=False):
        band_pass_filter = self.band_pass.clone().to(x.device)
        if mask:
            A = np.random.uniform(0, 20)
            A = int(A)
            A0 = random.randint(0, band_pass_filter.shape[0] - A)
            band_pass_filter[A0:A0 + A, :] = 0
        else:
            band_pass_filter = band_pass_filter

        self.filters = (band_pass_filter).view(self.out_channels, 1,
                                               self.kernel_size)

        return F.conv1d(x,
                        self.filters,
                        stride=self.stride,
                        padding=self.padding,
                        dilation=self.dilation,
                        bias=None,
                        groups=1)

class Residual_block(nn.Module):
    def __init__(self, nb_filts, Ds, first=False):
        super(Residual_block, self).__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])

        # Using depth-wise dilated conv
        self.conv1 = DilatedDSConv(in_channels=nb_filts[0], 
                                   out_channels=nb_filts[1],
                                   kernel_size=3,
                                   dilation=Ds[0])
        self.selu = nn.SELU()

        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = DilatedDSConv(in_channels=nb_filts[1],
                                    out_channels=nb_filts[1],
                                    kernel_size=3,
                                    dilation=Ds[1])

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            # Use standard Conv for donwsampling
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0],
                                             out_channels=nb_filts[1],
                                             padding=(0, 1),
                                             kernel_size=(1, 3),
                                             stride=1)

        else:
            self.downsample = False
        self.mp = nn.MaxPool2d((1,4))

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x
        out = self.conv1(out)
        
        out = self.bn2(out)
        out = self.selu(out)

        out = self.conv2(out)
        
        if self.downsample:
            identity = self.conv_downsample(identity)
        out = out + identity
        out = self.mp(out)
        return out

class Encoder(nn.Module):
    def __init__(self, kernel_size, filts=[70,[1,32],[32,64],[64,64]], Ds=[[1,2],[2,4],[4,4]], in_channels=1):
        super(Encoder, self).__init__()
        self.sincConv = SincConv(out_channels=filts[0], kernel_size=kernel_size, in_channels=in_channels)
        self.bn1 = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU()
        self.relu = nn.ReLU()
        self.encoder = nn.Sequential(
            Residual_block(nb_filts=filts[1], Ds=Ds[0], first=True),
            Residual_block(nb_filts=filts[2], Ds=Ds[1]),
            Residual_block(nb_filts=filts[3], Ds=Ds[2]))

    def forward(self, x, Freq_aug=False):
        x = x.unsqueeze(1)
        x = self.sincConv(x, mask=Freq_aug)
        x = x.unsqueeze(dim=1)
        x = F.avg_pool2d(torch.abs(x), kernel_size=(3,12), ceil_mode=True)
        x = self.bn1(x)
        x = self.selu(x)
        x = self.encoder(x)
        x = self.relu(x)
        return x

if __name__=="__main__":
    encoder = Encoder(kernel_size=129)

    total_params = sum(
        p.numel() for p in encoder.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")