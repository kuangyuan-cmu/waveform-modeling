"""AudioSet streaming dataset + Lightning DataModule for SaShiMi training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader, IterableDataset

import pytorch_lightning as pl

import datasets as hf_datasets


def minmax_scale(tensor: torch.Tensor, range_min: float = -1.0, range_max: float = 1.0):
    min_val = torch.amin(tensor, dim=(1, 2), keepdim=True)
    max_val = torch.amax(tensor, dim=(1, 2), keepdim=True)
    return range_min + (range_max - range_min) * (tensor - min_val) / (max_val - min_val + 1e-6)


def quantize(samples: torch.Tensor, bits: int = 8, epsilon: float = 0.01):
    q_levels = 1 << bits
    samples = samples * (q_levels - epsilon)
    samples = samples + epsilon / 2
    return samples.long()


def linear_encode(samples: torch.Tensor, bits: int = 8):
    samples = samples.clone()
    samples = minmax_scale(samples)
    return quantize(samples, bits=bits)


def mu_law_encode(audio: torch.Tensor, bits: int = 8):
    mu = torch.tensor((1 << bits) - 1, device=audio.device, dtype=audio.dtype)
    audio = minmax_scale(audio, range_min=-1, range_max=1)
    numerator = torch.log1p(mu * torch.abs(audio + 1e-8))
    denominator = torch.log1p(mu)
    encoded = torch.sign(audio) * (numerator / denominator)
    encoded = (encoded + 1) / 2
    return quantize(encoded, bits=bits)


def q_zero(bits: int = 8):
    return 1 << (bits - 1)


# Disable verbose Hugging Face streaming progress bars
hf_datasets.disable_progress_bar()


def _select_quantizer(name: str):
    name = name.lower()
    if name in {"mu", "mu-law", "mulaw"}:
        return mu_law_encode
    if name in {"linear", "lin"}:
        return linear_encode
    raise ValueError(f"Unsupported quantization type: {name}")


class AudioSetIterable(IterableDataset):
    """Stream AudioSet clips from Hugging Face and emit quantized AR training pairs."""

    def __init__(
        self,
        split_config: str = "balanced",
        subset: str = "train",
        *,
        sample_rate: int = 16000,
        sample_len: int = 160000,
        bits: int = 8,
        quantization: str = "mu-law",
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.split_config = split_config
        self.subset = subset
        self.sample_rate = sample_rate
        self.sample_len = sample_len
        self.chunk_samples = sample_len
        self.bits = bits
        self.quantizer = _select_quantizer(quantization)
        self.cache_dir = cache_dir
        self.zero = q_zero(bits)

    def _preprocess_clip(self, waveform: torch.Tensor) -> torch.Tensor:
        """Trim/pad and normalize waveform to [-1, 1]."""
        if waveform.numel() == 0:
            return waveform
        if waveform.shape[0] > self.sample_len:
            waveform = waveform[: self.sample_len]
        elif waveform.shape[0] < self.sample_len:
            waveform = F.pad(waveform, (0, self.chunk_samples - waveform.shape[0]))
        max_val = waveform.abs().max()
        if max_val > 1e-8:
            waveform = waveform / max_val
        return waveform

    def _encode_sequence(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize the full sequence and build autoregressive x/y targets."""
        seq = waveform.unsqueeze(0).unsqueeze(-1)  # (1, L, 1)
        qseq = self.quantizer(seq, bits=self.bits).squeeze(0)  # (L, 1)
        y = qseq
        x = torch.roll(qseq, shifts=1, dims=0)
        x[0] = x[0].new_full(x[0].shape, self.zero)
        x = x.squeeze(-1)
        return x, y

    def __iter__(self):
        dataset = load_dataset(
            "agkphysics/AudioSet",
            self.split_config,
            streaming=True,
            cache_dir=self.cache_dir,
        )[self.subset]
        dataset = dataset.cast_column("audio", Audio(sampling_rate=self.sample_rate))

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dataset = dataset.shard(num_shards=worker_info.num_workers, index=worker_info.id)

        for item in dataset:
            try:
                audio_array = item["audio"]["array"]
                waveform = torch.as_tensor(audio_array, dtype=torch.float32)
                if waveform.dim() > 1:
                    waveform = waveform.mean(dim=0)
                waveform = self._preprocess_clip(waveform)
                x, y = self._encode_sequence(waveform)
                yield x, y, {"length": len(x)}
            except Exception as exc:  # pragma: no cover - safety for streaming
                print(f"[AudioSetIterable] Skipping clip due to error: {exc}")
                continue


@dataclass
class AudioSetDataConfig:
    split: str = "balanced"
    sample_rate: int = 16000
    sample_len: int = 160000
    bits: int = 8
    quantization: str = "mu-law"
    cache_dir: Optional[str] = None
    train_subset: str = "train"
    val_subset: str = "test"
    test_subset: str = "test"


class AudioSetDataModule(pl.LightningDataModule):
    """Lightweight Lightning-style DataModule for AudioSet streaming."""

    def __init__(
        self,
        config: AudioSetDataConfig,
        *,
        batch_size: int = 1,
        num_workers: int = 0,
        pin_memory: bool = False,
        prefetch_factor: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.zero = q_zero(config.bits)
        self._datasets: Dict[str, AudioSetIterable] = {}

    def setup(self, stage: Optional[str] = None) -> None:
        cfg = self.config
        if stage in (None, "fit"):
            self._datasets["train"] = AudioSetIterable(
                split_config=cfg.split,
                subset=cfg.train_subset,
                sample_rate=cfg.sample_rate,
                sample_len=cfg.sample_len,
                bits=cfg.bits,
                quantization=cfg.quantization,
                cache_dir=cfg.cache_dir,
            )
        if stage in (None, "fit", "validate"):
            self._datasets["val"] = AudioSetIterable(
                split_config=cfg.split,
                subset=cfg.val_subset,
                sample_rate=cfg.sample_rate,
                sample_len=cfg.sample_len,
                bits=cfg.bits,
                quantization=cfg.quantization,
                cache_dir=cfg.cache_dir,
            )
        if stage in (None, "test", "predict"):
            self._datasets["test"] = AudioSetIterable(
                split_config=cfg.split,
                subset=cfg.test_subset,
                sample_rate=cfg.sample_rate,
                sample_len=cfg.sample_len,
                bits=cfg.bits,
                quantization=cfg.quantization,
                cache_dir=cfg.cache_dir,
            )

    def _collate(self, batch):
        xs, ys, infos = zip(*batch)
        lengths = torch.tensor([info["length"] for info in infos], dtype=torch.long)
        x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=self.zero)
        y = torch.nn.utils.rnn.pad_sequence(
            ys,
            batch_first=True,
            padding_value=-100,
        )
        return x, y, {"lengths": lengths}

    def _dataloader(self, split: str):
        dataset = self._datasets.get(split)
        if dataset is None:
            raise RuntimeError(f"Dataset for split '{split}' has not been set up.")
        dataloader_kwargs = dict(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate,
        )
        if self.prefetch_factor is not None and self.num_workers > 0:
            dataloader_kwargs["prefetch_factor"] = self.prefetch_factor
        return DataLoader(**dataloader_kwargs)

    def train_dataloader(self):
        return self._dataloader("train")

    def val_dataloader(self):
        return self._dataloader("val")

    def test_dataloader(self):
        return self._dataloader("test")


