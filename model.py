"""Shared image views and ResNet-18 classifier."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.encoder.maxpool = nn.Identity()
        self.encoder.fc = nn.Identity()
        self.head = nn.Linear(512, k)
        self.projector = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))

    def forward(self, x, features=False, project=False):
        h = self.encoder(x)
        logits = self.head(h)
        if features:
            return logits, F.normalize(h)
        if project:
            return logits, self.projector(h)
        return logits


def view(x, strength=0.0, seed=None):
    x = x.float() / 255
    if x.ndim == 3:
        x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    else:
        x = x.permute(0, 3, 1, 2)
    if x.shape[-2:] != (32, 32):
        x = F.interpolate(x, (32, 32), mode="bilinear", align_corners=False)
    if strength:
        shape = (len(x), 1, 1, 1)
        gen = None if seed is None else torch.Generator(device=x.device).manual_seed(seed)
        cpu_gen = None if seed is None else torch.Generator().manual_seed(seed)
        rand = lambda: torch.rand(shape, device=x.device, generator=gen) * 2 - 1
        mean = x.mean((2, 3), keepdim=True)
        x = ((x - mean) * (1 + strength * rand()) + mean) * (1 + strength * rand())
        offset = max(1, round(20 * strength))
        dx, dy = torch.randint(-offset, offset + 1, (2,), device="cpu", generator=cpu_gen).tolist()
        x = F.pad(x, (offset,) * 4, mode="reflect")[:, :, offset + dy:offset + dy + 32,
                                                   offset + dx:offset + dx + 32]
        x = x.clamp(0, 1)
    return ((x - 0.5) / 0.5).contiguous(memory_format=torch.channels_last)


def contrastive(a, b, temperature):
    z = F.normalize(torch.cat((a, b)).float())
    logits = z @ z.T / temperature
    logits.fill_diagonal_(-torch.inf)
    return F.cross_entropy(logits, (torch.arange(len(z), device=z.device) + len(a)) % len(z))


def snapshot(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def average(states, sizes):
    total = sum(sizes)
    return {key: sum(s[key] * (n / total) for s, n in zip(states, sizes))
            if torch.is_floating_point(value) else value
            for key, value in states[0].items()}
