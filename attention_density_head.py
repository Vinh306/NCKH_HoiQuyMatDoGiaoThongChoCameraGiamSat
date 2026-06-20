import torch
import torch.nn as nn
import math
from torch.nn import functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channel, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # self.avg_pool = nn.AdaptiveAvgPool2d((4, 4))
        # self.max_pool = nn.AdaptiveMaxPool2d((4, 4))
        
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // ratio, channel, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.max(x, dim=1, keepdim=True)[0]
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, channel, ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channel, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class AttentionDensityHead(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        self.attention = CBAM(in_channel)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, in_channel // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channel // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channel // 2, in_channel // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channel // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channel // 4, 1, kernel_size=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.attention(x)
        x = self.conv(x)
        return x


# AdaptiveScaleFusion
class AdaptiveScaleFusion(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.scale_conv = nn.Sequential(
            nn.Conv2d(channel * 3, channel // 4, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channel // 4, 3, kernel_size=1), # Output có 3 kênh (tương ứng 3 scale)
            nn.Softmax(dim=1) # Softmax theo chiều channel để tổng 3 scale tại mỗi pixel = 1
        )

    def forward(self, p2, p3_resize, p4_resize):
        # Nối 3 tầng lại theo chiều channel: B x 3C x H x W
        feat_cat = torch.cat([p2, p3_resize, p4_resize], dim=1)

        # Tạo bản đồ trọng số: B x 3 x H x W
        masks = self.scale_conv(feat_cat)
        # Tách mask cho từng tầng
        w2, w3, w4 = masks[:, 0:1, :, :], masks[:, 1:2, :, :], masks[:, 2:3, :, :]

        # Nhân trực tiếp từng pixel với trọng số tương ứng
        fused = w2 * p2 + w3 * p3_resize + w4 * p4_resize
        return fused

