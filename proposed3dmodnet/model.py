import torch 
import torch.nn as nn



import torch
import torch.nn as nn
import torch.nn.functional as F


class DW_PW_3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=(1,2,2)):
        super().__init__()
        self.dw = nn.Conv3d(
            in_ch, in_ch,
            kernel_size=3,
            padding=1,
            stride=stride,
            groups=in_ch,
            bias=False,
        )
        self.bn = nn.BatchNorm3d(in_ch)
        self.pw = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pw(x)
        x = self.relu(x)
        return x


class PW_DW_Up2D(nn.Module):
    def __init__(self, in_ch, out_ch, scale_factor=2):
        super().__init__()
        self.up = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False)
        
        self.dw = nn.Conv2d(
            in_ch, in_ch,
            kernel_size=3,
            padding=1,
            groups=in_ch,
            bias=False
        )
        self.bn = nn.BatchNorm2d(in_ch)

        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.up(x)
        x = self.dw(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pw(x)
        x = self.relu(x)
        return x


class SmallTemporalMODNet(nn.Module):
    """
    Inputs: [B, 3, T, H, W]
    Output: [B, 1, H, W]
    """

    def __init__(self, base_ch=32):
        super().__init__()

        # ---- Encoder 3D ----
        self.enc0 = nn.Conv3d(3, base_ch, 3, padding=1)              # [3 → 32]
        self.enc1 = DW_PW_3D(base_ch, base_ch*2, stride=(1,2,2))    # [32 → 64]
        self.enc2 = DW_PW_3D(base_ch*2, base_ch*4, stride=(1,2,2))  # [64 → 128]

        # ---- Decoder 2D ----
        self.dec1 = PW_DW_Up2D(base_ch*4, base_ch*2)  # 128 → 64
        self.dec2 = PW_DW_Up2D(base_ch*2, base_ch)    # 64 → 32
        self.dec3 = nn.Conv2d(base_ch, 1, 1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, 3, T, H, W]

        x = self.enc0(x)    # [B,32,T,H,W]
        x = self.enc1(x)    # [B,64,T,H/2,W/2]
        x = self.enc2(x)    # [B,128,T,H/4,W/4]

        # Collapse time dimension by averaging features
        x = x.mean(dim=2)   # → [B,128,H/4,W/4]

        # Decoder
        x = self.dec1(x)    # 64
        x = self.dec2(x)    # 32
        x = self.dec3(x)    # 1

        return self.sigmoid(x)



