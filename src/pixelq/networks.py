import torch
from torch import nn


class QNetwork(nn.Module):
    """Nature-DQN convolutional torso with an optional dueling head (Wang et al., 2016)."""

    def __init__(self, n_actions: int, dueling: bool = True, in_channels: int = 4) -> None:
        super().__init__()
        self.dueling = dueling
        self.torso = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.value = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, 1)) if dueling else None
        self.adv = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, n_actions))

    def forward(self, obs_uint8: torch.Tensor) -> torch.Tensor:
        h = self.torso(obs_uint8.float() / 255.0)
        a = self.adv(h)
        if not self.dueling:
            return a
        return self.value(h) + a - a.mean(dim=1, keepdim=True)
