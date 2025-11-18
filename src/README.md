# AudioSet SaShiMi Training

This folder contains a lightweight PyTorch Lightning stack that scales the SaShiMi paper's YouTubeMix recipe to the streaming [AudioSet](https://huggingface.co/datasets/agkphysics/AudioSet) corpus.

## Components
- `data/audioset.py` streams AudioSet from Hugging Face, applies the SaShiMi mu-law preprocessing, and exposes a Lightning-style `AudioSetDataModule`.
- `models/backbones/` contains local copies of the SaShiMi backbone and S4 layer used by the training module.
- `models/sashimi_module.py` wraps the backbone with token embeddings, a linear decoder, and autoregressive loss/metrics.
- `configs/sashimi_audioset.yaml` holds defaults for dataset settings (split: balanced/unbalanced/full), model hyperparameters, optimizer, trainer, and checkpoint/logging knobs.
- `train_audioset.py` wires everything together, sets up W&B logging/checkpointing, and launches `pl.Trainer`.

## Environment setup
```bash
cd /home/jovyan/workspace/waveform-modeling
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you already have a PyTorch build installed (e.g., with CUDA), run `pip install -r requirements.txt --no-deps` to avoid overwriting it.

## Structured kernels (optional but recommended)
The CUDA Cauchy/Vandermonde kernels from the original S4 repo are now copied into `extensions/kernels` so they can be rebuilt without digging through `resources/`.

Compile them once (requires a working CUDA toolkit):
```bash
cd /home/jovyan/workspace/waveform-modeling/extensions/kernels
python setup.py install
```
After the build succeeds, launching `python -m src.train_audioset ...` from the repo root will automatically pick up the accelerated kernels.

## Usage
```bash
cd /home/jovyan/workspace/waveform-modeling
python -m src.train_audioset --config src/configs/sashimi_audioset.yaml
```

Override key options either by editing the YAML or passing Lightning flags via environment variables. Common tweaks:
- Switch dataset split: set `dataset.split` to `balanced`, `unbalanced`, or `full`.
- Change sample length: edit `dataset.sample_len` (defaults mirror the YouTubeMix receptive field).
- Adjust logging: set `logging.wandb.mode` to `offline` or `disabled` when running without network access.

Resume training from a checkpoint:
```bash
python -m src.train_audioset --resume_from checkpoints/last.ckpt
```

After training, optionally run evaluation on the validation/test splits by setting `run_test: true` in the YAML.


