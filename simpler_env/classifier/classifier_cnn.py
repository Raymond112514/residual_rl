import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNEncoder(nn.Module):
    def __init__(self, feature_dim: int = 512, in_channels: int = 3, device: str = "cuda", freeze: bool = False):
        super().__init__()
        self.device = torch.device(device)
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(256, feature_dim, bias=True)
        self.feature_dim = feature_dim
        self.to(self.device)
        if freeze:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.max() > 1.0:
            x = x / 255.0
        x = x.to(self.device)
        feats = self.cnn(x)
        feats = self.pool(feats).flatten(1)
        feats = self.proj(feats)
        feats = F.normalize(feats, dim=1)
        return feats

class Classifier(nn.Module):
    def __init__(self,
                 encoder_type: str = "resnet",
                 obs_dim=520,
                 action_dim=32,
                 hidden_dim=256,
                 num_layers=2,
                 lr=1e-5,
                 classifier_type="default"):
        super(Classifier, self).__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.classifier_type = classifier_type
        self.encoder = CNNEncoder()

        self.net = nn.ModuleList()
        self.net.append(nn.Linear(512 + action_dim, hidden_dim))
        self.net.append(nn.ReLU())
        for _ in range(num_layers):
            self.net.append(nn.Linear(hidden_dim, hidden_dim))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(hidden_dim, 1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, pixel, action):
        embedding = self.encoder(pixel)
        print(embedding.shape)
        print(action.shape)
        x = torch.cat([embedding, action], dim=1)
        print(x.shape)
        for layer in self.net:
            x = layer(x)
        return x

    def update(self, pixel, action, label):
        self.train()
        logits = self.forward(pixel, action).squeeze(-1)
        labels = label.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def loss(self, pixel, action, label):
        self.eval()
        logits = self.forward(pixel, action).squeeze(-1)
        labels = label.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        self.train()
        return loss
      
    def rewards(self, pixel, action):
        self.eval()
        logits = self.forward(pixel, action).squeeze(-1)
        logits = torch.clamp(logits, -20, 20)
        return logits
      
if __name__ == "__main__":
    classifier = Classifier(obs_dim=(3, 256, 256), action_dim=7).to("cuda")
    pixel = torch.randn(1, 3, 256, 256).to("cuda")
    action = torch.randn(1, 7).to("cuda")
    print(classifier(pixel, action))