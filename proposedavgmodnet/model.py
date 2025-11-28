import torch
import torch.nn as nn

class SmallEncoder(nn.Module):
    def __init__(self, in_ch=3, base_ch=32):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1, stride=1),
            nn.ReLU(inplace=True)
        )

        self.block1 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1, groups=base_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch*2, 1),
            nn.ReLU(inplace=True)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(base_ch*2, base_ch*2, 3, padding=1, groups=base_ch*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch*2, base_ch*4, 1),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        return x


class MaskDecoder(nn.Module):
    def __init__(self, in_ch=256):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.decoder(x)
    


class SiameseAvgDiffNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SmallEncoder()        # shared weights
        self.decoder = MaskDecoder(128+128+128)  
        self.avg_img = None
        # 128 input, 128 avg

    def forward(self, x):
        self.avg(x)
        f1 = self.encoder(x)
        f2 = self.encoder(self.avg_img)
        fdiff = torch.abs(f1-f2)
        fused = torch.cat([f1, f2, fdiff], dim=0)
        return self.decoder(fused)
    
    def clear_background(self):
        with torch.no_grad():
            self.avg_img = None

    def avg(self,x):
        with torch.no_grad():
            if self.avg_img is None:
                self.avg_img = torch.zeros_like(x)
            else:
                self.avg_img = 0.9 * self.avg_img + 0.1 * x

