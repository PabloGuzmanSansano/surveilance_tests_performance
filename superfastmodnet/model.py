import torch 
import torch.nn as nn



class DW_PW_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()

        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, 
            stride=stride, padding=1, groups=in_channels, bias=False
        )

        self.bn = nn.BatchNorm2d(in_channels)

        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )


        self.relu = nn.ReLU(inplace=True)

    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pointwise(x)
        x = self.relu(x)
        return x
    
class PW_DW_Transposed_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()

        self.pw_t = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=1, stride=stride, padding=0, bias=False,
            output_padding=1 if stride == 2 else 0
        )

        self.dw_t = nn.ConvTranspose2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1,
            groups=out_channels, bias=False
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.pw_t(x)
        x = self.relu(x)
        x = self.dw_t(x)
        x = self.relu(x)
        return x
        


class SuperFastMODNet(nn.Module):
    def __init__(self):
        super().__init__()


        # Encoder
        self.block0 = nn.Sequential(
            nn.Conv2d(3,32,kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True)
        )

        
        self.block1 = DW_PW_Block(32, 64, stride=2)
        self.block2 = DW_PW_Block(64, 128, stride=1)
        self.block3 = DW_PW_Block(128, 128, stride=2)
        self.block4 = DW_PW_Block(128, 256, stride=1)
        self.block5 = DW_PW_Block(256, 256, stride=1)
        self.block6 = DW_PW_Block(256, 512, stride=1)
        self.block7 = DW_PW_Block(512, 512, stride=1)
        

        # Decoder

        self.block8  = PW_DW_Transposed_Block(512, 512, stride=1)
        self.block9  = PW_DW_Transposed_Block(512, 256, stride=2)
        self.block10 = PW_DW_Transposed_Block(256, 128, stride=2)
        self.block11 = PW_DW_Transposed_Block(128, 64, stride=1)
        self.block12 = PW_DW_Transposed_Block(64, 32, stride=1)

        self.block13 = nn.ConvTranspose2d(32, 1, kernel_size=1, stride=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        x = self.block0(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)

        # Decoder
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)
        x = self.block13(x)

        return self.sigmoid(x)

