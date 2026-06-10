"""
Shared model definitions — imported by main.py (smoke test) and mil_tool.ipynb (Colab).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = {
    'target_class' : 9,
    'bag_size'     : 8,
    'pos_fraction' : 0.5,
    'num_bags'     : 2000,
    'grid'         : 4,
    'feature_dim'  : 256,
    'hidden_dim'   : 128,
    'batch_size'   : 16,
    'epochs'       : 40,
    'lr'           : 1e-3,
    'weight_decay' : 1e-4,
    'train_ratio'  : 0.8,
    'seed'         : 42,
    'device'       : 'cuda' if torch.cuda.is_available() else 'cpu',
}


class PatchExtractor:
    def __init__(self, grid):
        self.grid = grid

    def __call__(self, img):
        C, H, W = img.shape
        ph, pw = H // self.grid, W // self.grid
        patches = [
            img[:, i*ph:(i+1)*ph, j*pw:(j+1)*pw]
            for i in range(self.grid)
            for j in range(self.grid)
        ]
        return torch.stack(patches)


class PatchEncoder(nn.Module):
    def __init__(self, in_ch=3, feat_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),    nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),   nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, feat_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class GatedAttentionMIL(nn.Module):
    """
    Gated Attention MIL (Ilse et al. 2018).
    Gated attention (tanh × sigmoid) is more robust to similar-looking instances
    than standard attention: both branches must agree for high weight.
    L2 normalization of patch features further reduces similarity confusion.
    """
    def __init__(self, feat_dim=256, hidden_dim=128):
        super().__init__()
        self.encoder = PatchEncoder(feat_dim=feat_dim)

        self.attn_V = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(hidden_dim, 1, bias=False)

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patches):
        feats = self.encoder(patches)
        feats = F.normalize(feats, dim=-1)

        A = self.attn_w(self.attn_V(feats) * self.attn_U(feats))
        A = F.softmax(A, dim=0)

        bag_repr = (A * feats).sum(dim=0)
        logit    = self.classifier(bag_repr)
        return logit.squeeze(), A.squeeze(-1)
