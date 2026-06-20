import torch
from torch import nn
from torch.nn import functional as F
import timm 

from BiFPN import BiFPN
from ASPP import ASPP
from attention_density_head import AttentionDensityHead, AdaptiveScaleFusion

class Model(nn.Module):
    def __init__(self, bifpn_channel=256, bifpn_layer=4):
        super().__init__()
        # 1. Backbone: Trích xuất đặc trưng
        self.frontend = timm.create_model(
            'mobilenetv4_conv_medium',
            pretrained=True,
            features_only=True,
            out_indices=(2, 3, 4)
        )
        
        p2_channel, p3_channel, p4_channel = self.frontend.feature_info.channels()
        
        # 2. Các lớp tiền xử lý đưa về cùng số channel (bifpn_channel)
        self.conv_p2 = nn.Sequential(
            nn.Conv2d(p2_channel, bifpn_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(bifpn_channel),
            nn.SiLU(inplace=True)
        )
        self.conv_p3 = nn.Sequential(
            nn.Conv2d(p3_channel, bifpn_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(bifpn_channel),
            nn.SiLU(inplace=True)
        )
        self.aspp_p4 = ASPP(
            in_channel=p4_channel, 
            out_channel=bifpn_channel, 
            dilation_rate=(2, 3, 4) 
        )
        
        # 3. Khối BiFPN để kết hợp đặc trưng đa quy mô
        self.bifpn = nn.ModuleList(
            [BiFPN(channel=bifpn_channel) for _ in range(bifpn_layer)]
        )

        # 4. AdaptiveScaleFusion và Density Head
        self.proj = AdaptiveScaleFusion(bifpn_channel)
        self.density_head = AttentionDensityHead(bifpn_channel)
        
        self.dropout = nn.Dropout2d(0.2)

    def forward(self, x):
        # Feature extraction
        p2, p3, p4 = self.frontend(x)
        
        # Tiền xử lý channel
        p2 = self.conv_p2(p2)
        # p2_skip = p2
        p3 = self.conv_p3(p3)
        p4 = self.aspp_p4(p4)
        
        # Chạy qua các tầng BiFPN
        for bifpn_layer in self.bifpn:
            p2, p3, p4 = bifpn_layer([p2, p3, p4])

        size = p2.shape[2:]
        p3_resize = F.interpolate(p3, size=size, mode='bilinear', align_corners=False)
        p4_resize = F.interpolate(p4, size=size, mode='bilinear', align_corners=False)

        # Dự đoán 1 lớp duy nhất
        feat = self.proj(p2, p3_resize, p4_resize)
        # feat = p2_skip + feat 
        feat = self.dropout(feat)
        
        density = self.density_head(feat)
        
        return density 

if __name__ == "__main__":
    # Test thử kích thước đầu ra
    model = SimpleModel()
    dummy_input = torch.randn(1, 3, 640, 640)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}") 
