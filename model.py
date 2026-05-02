import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ---------------- SE BLOCK ---------------- #
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# ---------------- RESIDUAL BLOCK ---------------- #
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )

        self.shortcut = nn.Identity()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch)
            )

        self.relu = nn.ReLU()
        self.se = SEBlock(out_ch)

    def forward(self, x):
        out = self.conv(x)
        out += self.shortcut(x)
        out = self.relu(out)
        return self.se(out)


# ---------------- ENCODER ---------------- #
class Encoder(nn.Module):
    def __init__(self, in_channels=3, base=32, pretrained=True):
        super().__init__()
        self.pretrained = pretrained
        
        if pretrained:
            res = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.initial = nn.Sequential(res.conv1, res.bn1, res.relu) # 64, stride 2
            self.p1 = res.maxpool # stride 2 (total 4)
            self.e2 = res.layer1 # 64, stride 4
            self.e3 = res.layer2 # 128, stride 8
            self.e4 = res.layer3 # 256, stride 16
            self.bn = res.layer4 # 512, stride 32
        else:
            self.e1 = ResidualBlock(in_channels, base)
            self.p1 = nn.MaxPool2d(2)
            self.e2 = ResidualBlock(base, base*2)
            self.p2 = nn.MaxPool2d(2)
            self.e3 = ResidualBlock(base*2, base*4)
            self.p3 = nn.MaxPool2d(2)
            self.e4 = ResidualBlock(base*4, base*8)
            self.p4 = nn.MaxPool2d(2)
            self.bn = ResidualBlock(base*8, base*16)

    def forward(self, x):
        if self.pretrained:
            s1 = self.initial(x) 
            x1 = self.p1(s1)
            s2 = self.e2(x1)
            s3 = self.e3(s2)
            s4 = self.e4(s3)
            bn = self.bn(s4)
            return bn, [s1, s2, s3, s4]
        else:
            s1 = self.e1(x)
            s2 = self.e2(self.p1(s1))
            s3 = self.e3(self.p2(s2))
            s4 = self.e4(self.p3(s3))
            bn = self.bn(self.p4(s4))
            return bn, [s1, s2, s3, s4]


# ---------------- CLASSIFIER ---------------- #
class ClassificationHead(nn.Module):
    def __init__(self, in_ch, n_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.net(x)


# ---------------- UNET ---------------- #
class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, n_domains=5, base=32, pretrained=True):
        super().__init__()
        self.encoder = Encoder(n_channels, base, pretrained=pretrained)
        
        # Channel counts based on encoder type
        if pretrained:
            ch = [64, 64, 128, 256, 512]
        else:
            ch = [base, base*2, base*4, base*8, base*16]

        # -------- DECODER -------- #
        self.up4 = nn.ConvTranspose2d(ch[4], ch[3], 2, 2)
        self.d4 = ResidualBlock(ch[3]*2, ch[3])

        self.up3 = nn.ConvTranspose2d(ch[3], ch[2], 2, 2)
        self.d3 = ResidualBlock(ch[2]*2, ch[2])

        self.up2 = nn.ConvTranspose2d(ch[2], ch[1], 2, 2)
        self.d2 = ResidualBlock(ch[1]*2, ch[1])

        self.up1 = nn.ConvTranspose2d(ch[1], ch[0], 2, 2)
        self.d1 = ResidualBlock(ch[0]*2, ch[0])

        if pretrained:
            self.final_up = nn.ConvTranspose2d(ch[0], base, 2, 2)
            self.seg_head = nn.Conv2d(base, n_classes, 1)
        else:
            self.seg_head = nn.Conv2d(ch[0], n_classes, 1)

        # -------- CLASSIFIER -------- #
        self.cls_head = ClassificationHead(ch[4], n_domains)

    def forward(self, x, mode='both'):
        bn, skips = self.encoder(x)

        if mode == 'cls':
            return self.cls_head(bn)

        s1, s2, s3, s4 = skips

        d4 = self.up4(bn)
        d4 = self.d4(torch.cat([d4, s4], dim=1))

        d3 = self.up3(d4)
        d3 = self.d3(torch.cat([d3, s3], dim=1))

        d2 = self.up2(d3)
        d2 = self.d2(torch.cat([d2, s2], dim=1))

        d1 = self.up1(d2)
        d1 = self.d1(torch.cat([d1, s1], dim=1))

        if hasattr(self, 'final_up'):
            seg = self.seg_head(self.final_up(d1))
        else:
            seg = self.seg_head(d1)

        if mode == 'seg':
            return seg

        cls = self.cls_head(bn)
        return seg, cls


# ---------------- SSL HEAD ---------------- #
class SSLHead(nn.Module):
    def __init__(self, in_ch, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, in_ch),
            nn.ReLU(),
            nn.Linear(in_ch, proj_dim)
        )

    def forward(self, x):
        return self.net(x)

# ---------------- TEST / RUN ---------------- #
if __name__ == "__main__":
    print("\n[VERIFYING] MedSegNet Model Architecture (ResNet-18 Backbone)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model
    model = UNet(n_domains=5, pretrained=True).to(device)
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    # Test Forward Pass
    with torch.no_grad():
        seg_out, cls_out = model(dummy_input)
        
    print(f"DEVICE: {device}")
    print(f"INPUT SHAPE: {dummy_input.shape}")
    print(f"SEGMENTATION OUTPUT SHAPE: {seg_out.shape}")
    print(f"CLASSIFICATION OUTPUT SHAPE: {cls_out.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"TOTAL PARAMETERS: {total_params:,}")
    print("\n[SUCCESS] Model architecture is valid and ready for training!")