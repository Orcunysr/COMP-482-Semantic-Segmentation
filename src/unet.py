import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=3, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        self.pool = nn.MaxPool2d(2)

        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)

        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)

        # Decoder (without skips there is no concat, so the input has half the channels)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512 if use_skip else 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256 if use_skip else 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128 if use_skip else 64, 64)

        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)              # [B, 64, 256, 256]
        e2 = self.enc2(self.pool(e1))  # [B, 128, 128, 128]
        e3 = self.enc3(self.pool(e2))  # [B, 256, 64, 64]

        # Bottleneck
        b = self.bottleneck(self.pool(e3))  # [B, 512, 32, 32]

        # Decoder
        d3 = self.up3(b)                     # [B, 256, 64, 64]
        if self.use_skip:
            d3 = torch.cat([d3, e3], dim=1)  # [B, 512, 64, 64]
        d3 = self.dec3(d3)                   # [B, 256, 64, 64]

        d2 = self.up2(d3)                    # [B, 128, 128, 128]
        if self.use_skip:
            d2 = torch.cat([d2, e2], dim=1)  # [B, 256, 128, 128]
        d2 = self.dec2(d2)                   # [B, 128, 128, 128]

        d1 = self.up1(d2)                    # [B, 64, 256, 256]
        if self.use_skip:
            d1 = torch.cat([d1, e1], dim=1)  # [B, 128, 256, 256]
        d1 = self.dec1(d1)                   # [B, 64, 256, 256]

        return self.out_conv(d1)             # [B, 3, 256, 256]


if __name__ == "__main__":
    x = torch.randn(1, 3, 256, 256)
    print(DoubleConv(3, 64)(x).shape)  # torch.Size([1, 64, 256, 256])
    print(UNet()(x).shape)             # torch.Size([1, 3, 256, 256])
    print(UNet(use_skip=False)(x).shape)  # torch.Size([1, 3, 256, 256])