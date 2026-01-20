import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# =====================
# GRL
# =====================
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grl(x, lambd):
    return GradReverse.apply(x, lambd)


# =====================
# Model
# =====================
class DRALN(nn.Module):
    def __init__(self, num_classes=16):
        super().__init__()

        # -------- Feature Extractor --------
        self.conv1 = nn.Conv2d(2, 16, 3, stride=2, padding=1)   # 24 -> 12
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1) # 12 -> 6
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1) # 6 -> 3
        self.bn3 = nn.BatchNorm2d(64)

        self.fc_feat = nn.Linear(64 * 3 * 3, 128)
        self.bn_feat = nn.BatchNorm1d(128)

        # -------- Classifier --------
        self.cls_fc1 = nn.Linear(128, 128)
        self.cls_bn1 = nn.BatchNorm1d(128)
        self.cls_fc2 = nn.Linear(128, num_classes)

        # -------- Domain Discriminator --------
        self.dom_fc1 = nn.Linear(128, 128)
        self.dom_bn1 = nn.BatchNorm1d(128)
        self.dom_fc2 = nn.Linear(128, 2)

        # -------- Reconstructor --------
        self.rec_fc = nn.Linear(128, 64 * 3 * 3)
        self.rec_bn0 = nn.BatchNorm1d(64 * 3 * 3)

        self.deconv1 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.rec_bn1 = nn.BatchNorm2d(32)

        self.deconv2 = nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1)
        self.rec_bn2 = nn.BatchNorm2d(16)

        self.deconv3 = nn.ConvTranspose2d(16, 2, 3, stride=2, padding=1, output_padding=1)
        # 输出不加激活（Linear）

    def extract_feat(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        x = F.relu(self.bn3(self.conv3(x)), inplace=True)
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_feat(self.fc_feat(x)), inplace=True)
        return x

    def forward(self, x, lambda_dom=1.0, lambda_rec=1.0):
        feat = self.extract_feat(x)

        # classifier
        c = F.relu(self.cls_bn1(self.cls_fc1(feat)), inplace=True)
        cls_logits = self.cls_fc2(c)
        cls_out = F.softmax(cls_logits, dim=1)

        # domain (GRL)
        d_feat = grl(feat, lambda_dom)
        d = F.relu(self.dom_bn1(self.dom_fc1(d_feat)), inplace=True)
        dom_logits = self.dom_fc2(d)
        dom_out = F.softmax(dom_logits, dim=1)

        # reconstructor (GRL)
        r_feat = grl(feat, lambda_rec)
        r = F.relu(self.rec_bn0(self.rec_fc(r_feat)), inplace=True)
        r = r.view(-1, 64, 3, 3)
        r = F.relu(self.rec_bn1(self.deconv1(r)), inplace=True)
        r = F.relu(self.rec_bn2(self.deconv2(r)), inplace=True)
        recon = self.deconv3(r)  # linear output

        return cls_out, dom_out, recon
