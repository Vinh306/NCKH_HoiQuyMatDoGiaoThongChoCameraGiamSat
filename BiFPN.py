import torch
import torch.nn as nn
from torch.nn import functional as F


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channel, in_channel, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channel, bias=False)
        self.pointwise = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channel)
        self.silu = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.silu(x)
        return x


class BiFPN(nn.Module):
    def __init__(self, channel=256, eps=1e-4):
        super().__init__()
        self.eps = eps
        self.topdown_p3 = DepthwiseSeparableConv(channel, channel)
        self.out_p2 = DepthwiseSeparableConv(channel, channel)
        self.out_p3 = DepthwiseSeparableConv(channel, channel)
        self.out_p4 = DepthwiseSeparableConv(channel, channel)
        self.w_p3_down = nn.Parameter(torch.ones(2))
        self.w_p2_out = nn.Parameter(torch.ones(2))
        self.w_p3_out = nn.Parameter(torch.ones(3))
        self.w_p4_out = nn.Parameter(torch.ones(2))

    def forward(self, feature):
        P2_in, P3_in, P4_in = feature
        
        w_p3_down = F.relu(self.w_p3_down)
        w_p2_out = F.relu(self.w_p2_out)
        w_p3_out = F.relu(self.w_p3_out)
        w_p4_out = F.relu(self.w_p4_out)

        # top down
        P3_down = self.topdown_p3(
            (w_p3_down[0] * P3_in + w_p3_down[1] * F.interpolate(P4_in, size=P3_in.size()[2:], mode='bilinear', align_corners=False))
            / (w_p3_down.sum() + self.eps)
        )

        P2_out = self.out_p2(
            (w_p2_out[0] * P2_in + w_p2_out[1] * F.interpolate(P3_down, size=P2_in.size()[2:], mode='bilinear', align_corners=False)) 
            / (w_p2_out.sum() + self.eps)
        )

        # bottom up
        P3_out = self.out_p3(
            (w_p3_out[0] * P3_in + w_p3_out[1] * P3_down + w_p3_out[2] * F.max_pool2d(P2_out, kernel_size=2)) 
            / (w_p3_out.sum() + self.eps)
        )

        P4_out = self.out_p4(
            (w_p4_out[0] * P4_in + w_p4_out[1] * F.max_pool2d(P3_out, kernel_size=2)) 
            / (w_p4_out.sum() + self.eps)
        )
        
        return P2_out, P3_out, P4_out