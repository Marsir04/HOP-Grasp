from typing import List, Tuple

import torch.nn as nn


class SharedMLP(nn.Sequential):
    def __init__(self, channels: List[int], bn=False):
        super().__init__()
        for index in range(len(channels) - 1):
            self.add_module(
                f"layer{index}",
                Conv2d(channels[index], channels[index + 1], bn=bn),
            )


class _BatchNormBase(nn.Sequential):
    def __init__(self, channels):
        super().__init__()
        self.add_module("bn", nn.BatchNorm2d(channels))
        nn.init.constant_(self[0].weight, 1.0)
        nn.init.constant_(self[0].bias, 0.0)


class _ConvBase(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, activation, bn, bias):
        super().__init__()
        use_bias = bias and not bn
        convolution = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=use_bias,
        )
        nn.init.kaiming_normal_(convolution.weight)
        if use_bias:
            nn.init.constant_(convolution.bias, 0.0)
        self.add_module("conv", convolution)
        if bn:
            self.add_module("bn", _BatchNormBase(out_channels))
        if activation is not None:
            self.add_module("activation", activation)


class Conv2d(_ConvBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (1, 1),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        activation=nn.ReLU(inplace=True),
        bn=False,
        bias=True,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            activation,
            bn,
            bias,
        )
