import torch
import torch.nn as nn
from torch.nn import functional as F

class ASPPDilatedConv(nn.Module):
    def __init__(self, in_channel, out_channel, dilation):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.SiLU(inplace=True)
        ) 
    
    def forward(self, x):
        return self.conv(x)

class StripPool(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((1, None))  # pool theo chiều cao → 1×W
        self.pool_w = nn.AdaptiveAvgPool2d((None, 1))  # pool theo chiều rộng → H×1
        self.conv_h = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.SiLU(inplace=True)
        )
        self.conv_w = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[-2:]
        # Pool theo từng chiều, giữ lại 1 chiều spatial
        h = self.conv_h(self.pool_h(x))  # 1×W → biết mật độ theo cột
        w = self.conv_w(self.pool_w(x))  # H×1 → biết mật độ theo hàng
        h = F.interpolate(h, size=size, mode='bilinear', align_corners=False)
        w = F.interpolate(w, size=size, mode='bilinear', align_corners=False)
        return h + w  

class ASPP(nn.Module):
    def __init__(self, in_channel, out_channel=256, dilation_rate=(2, 3, 4)):
        super().__init__()
        self.conv_1x1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.SiLU(inplace=True)
        )

        self.dilated_convs = nn.ModuleList(
            [ASPPDilatedConv(in_channel, out_channel, dilation) for dilation in dilation_rate]
        )
        self.pool = StripPool(in_channel, out_channel)
        self.conv_out = nn.Sequential(
            nn.Conv2d(out_channel * 5, out_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.SiLU(inplace=True)
        )
    
    def forward(self, x):
        x1 = self.conv_1x1(x)
        x2 = self.dilated_convs[0](x)
        x3 = self.dilated_convs[1](x)
        x4 = self.dilated_convs[2](x)
        x5 = self.pool(x)
        return self.conv_out(torch.cat([x1, x2, x3, x4, x5], dim=1))

