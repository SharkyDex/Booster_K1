"""The ResNet baseline: the floor every VLA has to beat.

    image(s) -> ResNet18 trunk -> FiLM conditioned on the instruction -> 1x1 reduce -> flatten (keeps WHERE things
    are, which is what steering needs) -> MLP -> chunk x (vx, wz, stop logit)

Language arrives as two ids, color and shape, each with its own embedding. That is more help than a VLA gets (it
reads raw text), so the baseline's test_combo score measures visual grounding alone. If a VLA only ties it, the
language model is not adding anything on this task.

Choices to know about:
  * input is the stored 192x256 image as is (no resize), uint8 in, normalised inside the model
  * augmentation is brightness / contrast / noise only: never hue, because color is the label. Its range is kept
    modest so test_bg (lighting outside the training range) stays a real test
  * `history` > 1 feeds the previous frames (0.2 s apart) through the same trunk and concatenates the features
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_api import CHUNK, COLOR_IDS, SHAPE_IDS, Policy, PolicyOut, decode_action, parse_instruction

_RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"  # torchvision's ImageNet weights


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(out)) + idt)


class ResNet18Trunk(nn.Module):
    """ResNet18 without the classifier. Parameter names match torchvision.models.resnet18, so its pretrained
    weights load directly (and so no torchvision install is needed, which matters inside booster_deploy's venv)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(_Block(64, 64, 1), _Block(64, 64, 1))
        self.layer2 = nn.Sequential(_Block(64, 128, 2), _Block(128, 128, 1))
        self.layer3 = nn.Sequential(_Block(128, 256, 2), _Block(256, 256, 1))
        self.layer4 = nn.Sequential(_Block(256, 512, 2), _Block(512, 512, 1))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


def load_imagenet_weights(trunk: ResNet18Trunk) -> bool:
    try:
        sd = torch.hub.load_state_dict_from_url(_RESNET18_URL, map_location="cpu", progress=True)
        trunk.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
        return True
    except Exception as e:  # offline machine: say so instead of silently training from scratch
        print(f"[baseline] could not load pretrained ResNet18 weights ({type(e).__name__}: {e}); using random init")
        return False


class ResNetFiLM(nn.Module):
    def __init__(self, history: int = 1, chunk: int = CHUNK, pretrained: bool = True, lang_dim: int = 64,
                 hidden: int = 512, img_hw: tuple = (192, 256)):
        super().__init__()
        self.history, self.chunk, self.img_hw = history, chunk, tuple(img_hw)
        r = ResNet18Trunk()
        if pretrained:
            load_imagenet_weights(r)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.color_emb = nn.Embedding(len(COLOR_IDS), lang_dim)
        self.shape_emb = nn.Embedding(len(SHAPE_IDS), lang_dim)
        self.film = nn.Sequential(nn.Linear(2 * lang_dim, 256), nn.ReLU(), nn.Linear(256, 2 * 512))
        nn.init.zeros_(self.film[-1].weight)  # start as plain ResNet features, let language in through training
        nn.init.zeros_(self.film[-1].bias)
        self.reduce = nn.Conv2d(512, 32, 1)
        with torch.no_grad():
            fh, fw = self.backbone(torch.zeros(1, 3, *self.img_hw)).shape[-2:]
        per_frame = 32 * fh * fw
        self.head = nn.Sequential(nn.Linear(history * per_frame + 2 * lang_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, chunk * 3))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.aug = False

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, K, 3, H, W) in [0, 1]. One brightness / contrast setting per sample, shared by its history frames."""
        B = x.shape[0]
        c = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, 1, device=x.device)
        b = (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5) * 0.2
        return ((x - 0.5) * c + 0.5 + b + 0.01 * torch.randn_like(x)).clamp(0, 1)

    def forward(self, img: torch.Tensor, color: torch.Tensor, shape: torch.Tensor):
        """img (B, K, 3, H, W) uint8; color, shape (B,) long. Returns vx_n (B, chunk), wz_n, stop_logit."""
        B, K = img.shape[:2]
        x = img.float() / 255.0
        if self.training and self.aug:
            x = self._augment(x)
        x = x.flatten(0, 1)
        x = (x - self.mean) / self.std
        f = self.backbone(x)
        lang = torch.cat([self.color_emb(color), self.shape_emb(shape)], 1)
        gamma, beta = self.film(lang).chunk(2, 1)
        gamma, beta = gamma.repeat_interleave(K, 0)[:, :, None, None], beta.repeat_interleave(K, 0)[:, :, None, None]
        f = F.relu(f * (1 + gamma) + beta)
        f = F.relu(self.reduce(f)).flatten(1).reshape(B, -1)
        out = self.head(torch.cat([f, lang], 1)).view(B, self.chunk, 3)
        return out[..., 0], out[..., 1], out[..., 2]


def loss_fn(vx, wz, stop_logit, act, stop):
    """act (B, chunk, 2) normalised labels, stop (B, chunk) in {0, 1}."""
    l_vx = F.smooth_l1_loss(vx, act[..., 0], beta=0.1)
    l_wz = F.smooth_l1_loss(wz, act[..., 1], beta=0.1)
    l_stop = F.binary_cross_entropy_with_logits(stop_logit, stop)
    return l_vx + l_wz + 0.5 * l_stop, {"vx": l_vx.item(), "wz": l_wz.item(), "stop": l_stop.item()}


class BaselinePolicy(Policy):
    name = "resnet_film"

    def __init__(self, ckpt: str, device: str | None = None):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = ResNetFiLM(history=cfg["history"], chunk=cfg["chunk"], pretrained=False, img_hw=tuple(cfg["img_hw"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.hist = deque(maxlen=cfg["history"])

    def reset(self) -> None:
        self.hist.clear()

    @torch.no_grad()
    def act(self, rgb: np.ndarray, instruction: str) -> PolicyOut:
        color, shape = parse_instruction(instruction)
        frame = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)  # np.array copies: the input may be read-only
        if not self.hist:  # same padding as FrameDataset: early frames repeat frame 0
            self.hist.extend([frame] * self.hist.maxlen)
        else:
            self.hist.append(frame)
        img = torch.stack(list(self.hist))[None].to(self.device)
        vx, wz, sl = self.model(img, torch.tensor([color], device=self.device), torch.tensor([shape], device=self.device))
        v, w = decode_action(vx[0].float().cpu().numpy(), wz[0].float().cpu().numpy())
        return PolicyOut(np.stack([v, w], 1), torch.sigmoid(sl[0]).float().cpu().numpy())
