"""Config-driven fine-tuning of a timm backbone on Food-101.

Features: AdamW + warmup/cosine LR, label smoothing, mixed precision (fp16 on CUDA,
bf16 autocast on CPU), optional backbone freezing for the first N epochs, early
stopping on validation accuracy, best/last checkpoints, CSV metrics + matplotlib
curves, and optional Weights & Biases logging (``--wandb``).

    python -m src.train --config configs/baseline_subset.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from src.data import build_loaders, manifest_path
from src.models import count_params, create_model, save_checkpoint, set_backbone_trainable

ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_ctx(device: torch.device, enabled: bool):
    """fp16 autocast on CUDA, bf16 on CPU; no-op when disabled/unsupported."""
    if not enabled or device.type == "mps":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def lr_lambda(warmup_steps: int, total_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device: torch.device, amp: bool, criterion=None) -> dict[str, float]:
    model.eval()
    n, loss_sum, top1, top5 = 0, 0.0, 0, 0
    cl = next(model.parameters()).is_contiguous(memory_format=torch.channels_last) and device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if cl:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast_ctx(device, amp):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        k = min(5, logits.shape[1])
        topk = logits.topk(k, dim=1).indices
        top1 += (topk[:, 0] == y).sum().item()
        top5 += (topk == y[:, None]).any(dim=1).sum().item()
        n += len(y)
    return {"loss": loss_sum / max(n, 1), "acc": top1 / max(n, 1), "top5": top5 / max(n, 1)}


def plot_history(csv_path: Path, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], "o-", label="train")
    ax[0].plot(ep, [float(r["val_loss"]) for r in rows], "o-", label="val")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(ep, [float(r["train_acc"]) for r in rows], "o-", label="train top-1")
    ax[1].plot(ep, [float(r["val_acc"]) for r in rows], "o-", label="val top-1")
    ax[1].plot(ep, [float(r["val_top5"]) for r in rows], "o--", label="val top-5")
    ax[1].set(title="Accuracy", xlabel="epoch", ylim=(0, 1))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


class EMA:
    """A running average of the weights: usually a little more accurate and steadier than the last step's weights,
    most of all with noisy labels. Validated and saved instead of the raw weights when ``train.ema`` is set."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay, self.steps = decay, 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))   # short memory at the start
        for a, b in zip(self.model.state_dict().values(), model.state_dict().values()):
            a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)


def mix_batch(x: torch.Tensor, y: torch.Tensor, mixup: float, cutmix: float, prob: float):
    """Blend each photo with another one of the batch (mixup) or paste a piece of it in (cutmix): stops the model from
    memorising single photos, also wrongly labelled ones. Returns x, second labels, share of the first label."""
    if np.random.rand() >= prob or not (mixup or cutmix):
        return x, y, 1.0
    perm = torch.randperm(len(y), device=y.device)
    if cutmix and (not mixup or np.random.rand() < 0.5):
        lam = float(np.random.beta(cutmix, cutmix))
        h, w = x.shape[2:]
        ch, cw = int(h * (1 - lam) ** 0.5), int(w * (1 - lam) ** 0.5)
        top, left = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
        x = x.clone()
        x[:, :, top:top + ch, left:left + cw] = x[perm, :, top:top + ch, left:left + cw]
        return x, y[perm], 1 - ch * cw / (h * w)
    lam = float(np.random.beta(mixup, mixup))
    return x.lerp(x[perm], 1 - lam), y[perm], lam


def ensure_splits(cfg: dict[str, Any]) -> None:
    """Create the config's train/val/test manifests if they don't exist yet (data must be exported)."""
    if all(manifest_path(cfg, s).exists() for s in ("train", "val", "test")):
        return
    from data.prepare_food101 import splits_from_config  # local import: only needed once

    splits_from_config(cfg["data"])


def train(cfg: dict[str, Any], out_dir: Path, use_wandb: bool = False) -> dict[str, Any]:
    tcfg, mcfg = cfg["train"], cfg["model"]
    ensure_splits(cfg)
    seed_everything(tcfg.get("seed", 42))
    device = get_device()
    amp = bool(tcfg.get("amp", True))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    loaders, classes = build_loaders(cfg)
    model = create_model(mcfg["backbone"], len(classes), mcfg.get("pretrained", True), mcfg.get("drop_rate", 0.0))
    if mcfg.get("init_from"):  # continue from an earlier model: known dishes keep their weights, new ones start fresh
        from src.models import warm_start

        ws = warm_start(model, ROOT / mcfg["init_from"], classes)
        print(f"warm start from {mcfg['init_from']}: {ws['known']}/{len(classes)} dishes already known")
    model.to(device)
    channels_last = device.type == "cuda" and tcfg.get("channels_last", True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # fixed 224 px input: let cuDNN pick the fastest convolution kernels
        if channels_last:  # NHWC is the fast layout for fp16 convolutions on NVIDIA tensor cores
            model.to(memory_format=torch.channels_last)
    print(f"device={device} backbone={mcfg['backbone']} params={count_params(model)/1e6:.2f}M "
          f"classes={len(classes)} train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}")

    ema = EMA(model, tcfg["ema"]) if tcfg.get("ema") else None
    net = model   # what runs the training step; ``model`` is always the plain model that gets saved
    if device.type == "cuda" and torch.cuda.device_count() > 1 and tcfg.get("multi_gpu", True):
        net = nn.DataParallel(model)
        print(f"using {torch.cuda.device_count()} GPUs")

    criterion = nn.CrossEntropyLoss(label_smoothing=tcfg.get("label_smoothing", 0.0))
    # no weight decay on norms/biases
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.get("weight_decay", 0.05)}, {"params": no_decay, "weight_decay": 0.0}],
        lr=tcfg["lr"],
    )
    steps_per_epoch = len(loaders["train"])
    epochs = tcfg["epochs"]
    warmup = int(steps_per_epoch * tcfg.get("warmup_epochs", 0))
    plan = {"lr": lr_lambda(warmup, steps_per_epoch * epochs)}
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: plan["lr"](step))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    run = None
    if use_wandb:
        import wandb

        run = wandb.init(project="nutrisnap", name=cfg.get("experiment"), config=cfg)

    log_path = out_dir / "metrics.csv"
    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_top5", "epoch_time_s"]
    best_acc, best_epoch, bad_epochs, start_epoch = -1.0, -1, 0, 1
    resume_path, last_path = out_dir / "resume.pt", out_dir / "last.pt"
    last = (torch.load(last_path, map_location=device, weights_only=False)
            if last_path.exists() and not (out_dir / "summary.json").exists() else None)
    if last is not None and last.get("classes") != classes:
        print("found a stopped run with different dishes: starting fresh")
        last = None
    if last is not None and last.get("epoch", 0) >= epochs:
        last = None  # all epochs done (stopped during calibration): just train again
    if last is not None:
        # a stopped run: continue after its last finished epoch. Delete this folder to start from scratch instead.
        model.load_state_dict(last["state_dict"])
        done = last["epoch"]
        if resume_path.exists():  # optimizer, LR schedule, AMP scaler and best score exactly as they were
            st = torch.load(resume_path, map_location=device, weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            best_acc, best_epoch, bad_epochs = st["best_acc"], st["best_epoch"], st["bad_epochs"]
            if st.get("epochs", epochs) != epochs:   # shortened by max_hours in the stopped run: same plan
                epochs = st["epochs"]
                plan["lr"] = lr_lambda(warmup, steps_per_epoch * epochs)
            if ema and st.get("ema"):   # last.pt holds the averaged weights; training goes on from the raw ones
                model.load_state_dict(st["raw"])
                ema.model.load_state_dict(st["ema"])
                ema.steps = st["ema_steps"]
        else:  # a run from before resume.pt existed: same weights and LR schedule, fresh optimizer moments
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # "scheduler.step() before optimizer.step()": intended here
                for _ in range(done * steps_per_epoch):
                    scheduler.step()
            best = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False) if (out_dir / "best.pt").exists() else {}
            best_acc, best_epoch = float(best.get("val_acc", -1.0)), int(best.get("epoch", -1))
            bad_epochs = done - best_epoch if best_epoch > 0 else 0
        start_epoch = done + 1
        print(f"resuming after epoch {done} of {epochs} (best val acc so far {best_acc:.3f} at epoch {best_epoch})", flush=True)
    else:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(fields)

    freeze_epochs = tcfg.get("freeze_backbone_epochs", 0)
    freeze_stages = tcfg.get("freeze_stages", 0)
    mix = (tcfg.get("mixup", 0.0), tcfg.get("cutmix", 0.0), tcfg.get("mix_prob", 0.0))
    started, epoch = time.time(), start_epoch - 1
    while epoch < epochs:
        epoch += 1
        set_backbone_trainable(model, epoch > freeze_epochs)
        model.train()
        if freeze_stages:
            from src.models import freeze_early_stages

            frozen = freeze_early_stages(model, freeze_stages)
            if epoch == start_epoch:
                print(f"frozen early layers: stem + {freeze_stages} stages ({frozen / 1e6:.1f}M parameters)")
        t0, seen = time.time(), 0
        correct = torch.zeros((), device=device, dtype=torch.long)  # running sums stay on the GPU:
        loss_sum = torch.zeros((), device=device)                   # no CPU-GPU sync on every step
        for step, (x, y) in enumerate(loaders["train"]):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            x, y2, lam = mix_batch(x, y, *mix) if mix[2] else (x, y, 1.0)
            with autocast_ctx(device, amp):
                logits = net(x)
                loss = criterion(logits.float(), y)
                if lam < 1:
                    loss = lam * loss + (1 - lam) * criterion(logits.float(), y2)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema:
                ema.update(model)
            loss_sum += loss.detach() * len(y)
            correct += (logits.argmax(1) == y).sum()
            seen += len(y)
            if step % 50 == 0:
                print(f"  ep{epoch} step {step}/{steps_per_epoch} loss {loss.item():.3f}", flush=True)
        loss_sum, correct = loss_sum.item(), correct.item()

        final = ema.model if ema else model   # the weights that are checked and saved
        val = evaluate_loader(final, loaders["val"], device, amp, criterion)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
            "val_top5": val["top5"],
            "epoch_time_s": time.time() - t0,
        }
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in fields])
        print(f"epoch {epoch}: train_loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | "
              f"val_loss {val['loss']:.3f} acc {val['acc']:.3f} top5 {val['top5']:.3f} | {row['epoch_time_s']:.0f}s",
              flush=True)
        if run:
            run.log(row)

        save_checkpoint(out_dir / "last.pt", final, classes, cfg, epoch=epoch, val_acc=val["acc"])
        if val["acc"] > best_acc:
            best_acc, best_epoch, bad_epochs = val["acc"], epoch, 0
            save_checkpoint(out_dir / "best.pt", final, classes, cfg, epoch=epoch, val_acc=val["acc"])
        else:
            bad_epochs += 1
        torch.save({"epoch": epoch, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "best_acc": best_acc, "best_epoch": best_epoch,
                    "bad_epochs": bad_epochs, "epochs": epochs,
                    **({"raw": model.state_dict(), "ema": ema.model.state_dict(), "ema_steps": ema.steps} if ema else {})},
                   resume_path)
        if bad_epochs >= tcfg.get("patience", 5):
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
            break
        if tcfg.get("max_hours") and epoch == start_epoch:
            # a free cloud GPU stops after a fixed time: plan as many epochs as fit, so the learning rate still comes
            # down to zero and the test and export steps still get their turn
            fit = epoch + int((tcfg["max_hours"] * 3600 - (time.time() - started)) / row["epoch_time_s"])
            if fit < epochs:
                epochs = max(fit, epoch + 1)
                plan["lr"] = lr_lambda(warmup, steps_per_epoch * epochs)
                print(f"one epoch takes {row['epoch_time_s'] / 60:.0f} min: planning {epochs} epochs to fit in "
                      f"{tcfg['max_hours']} hours", flush=True)

    plot_history(log_path, out_dir / "curves.png")
    from src.calibrate import calibrate_checkpoint  # local import: calibrate imports from this module

    calib = calibrate_checkpoint(out_dir / "best.pt", num_workers=tcfg.get("num_workers", 4) // 2)
    summary = {"experiment": cfg.get("experiment"), "best_val_acc": best_acc, "best_epoch": best_epoch,
               "params": count_params(model), "num_classes": len(classes), **calib}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if run:
        run.finish()
    return summary


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides (value parsed as YAML), e.g. ``train.batch_size=128``."""
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        value = yaml.safe_load(raw)
        if isinstance(value, str):  # YAML 1.1 reads "3e-4" (no dot) as a string
            try:
                value = float(value)
            except ValueError:
                pass
        node[leaf] = value
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: checkpoints/<experiment>")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="config overrides, e.g. --set train.num_workers=2 train.epochs=3")
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.set)
    out = args.out or ROOT / "checkpoints" / cfg["experiment"]
    print(json.dumps(train(cfg, out, args.wandb), indent=2))


if __name__ == "__main__":
    main()
