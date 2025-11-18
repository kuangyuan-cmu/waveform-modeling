"""PyTorch Lightning module that wraps the SaShiMi backbone for AudioSet training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import pytorch_lightning as pl
import torch
from torch import nn

from src.models.backbones.sashimi import Sashimi


@dataclass
class OptimizerConfig:
    lr: float = 4e-4
    betas: Tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.01


@dataclass
class SashimiBackboneConfig:
    d_model: int = 64
    n_layers: int = 8
    pool: Sequence[int] = field(default_factory=lambda: (4, 4))
    expand: int = 2
    ff: int = 2
    dropout: float = 0.0
    bidirectional: bool = False
    unet: bool = False


class TokenAccuracy:
    def __call__(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = logits.argmax(dim=-1)
        mask = targets != -100
        correct = ((preds == targets) & mask).sum()
        total = mask.sum()
        return correct.float() / total.clamp_min(1)


class SashimiLightningModule(pl.LightningModule):
    """Lightning wrapper following the SaShiMi encoder-backbone-decoder recipe."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        optimizer: OptimizerConfig = OptimizerConfig(),
        backbone: SashimiBackboneConfig = SashimiBackboneConfig(),
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["optimizer", "backbone"])
        self.optimizer_cfg = optimizer
        self.backbone_cfg = backbone

        self.embedding = nn.Embedding(vocab_size, backbone.d_model)
        self.backbone = Sashimi(
            d_model=backbone.d_model,
            n_layers=backbone.n_layers,
            pool=backbone.pool,
            expand=backbone.expand,
            ff=backbone.ff,
            dropout=backbone.dropout,
            bidirectional=backbone.bidirectional,
            unet=backbone.unet,
        )
        self.decoder = nn.Linear(backbone.d_model, vocab_size)

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=label_smoothing)
        self.acc = TokenAccuracy()

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens)

    def backbone_forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        features, _ = self.backbone(embeddings)
        return features

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return self.decoder(features)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.encode(tokens)
        x = self.backbone_forward(x)
        logits = self.decode(x)
        return logits

    def _step(self, batch: Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]], stage: str):
        x, y, _info = batch
        target = y.squeeze(-1).long()
        logits = self(x)
        loss = self.loss_fn(logits.view(-1, logits.size(-1)), target.view(-1))
        acc = self.acc(logits, target)
        ppl = torch.exp(loss) if loss.isfinite() else torch.tensor(float("inf"), device=loss.device)
        self.log(f"{stage}/loss", loss, prog_bar=(stage == "train"), sync_dist=True)
        self.log(f"{stage}/accuracy", acc, prog_bar=False, sync_dist=True)
        self.log(f"{stage}/perplexity", ppl, prog_bar=False, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        cfg = self.optimizer_cfg
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=cfg.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
        )
        return optimizer


