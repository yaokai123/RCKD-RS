"""Train the RCKD student with a frozen DCAE teacher."""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from codec import ScaleHyperpriorsAutoEncoder, read_weights
from distillation import RCKD, kd_weight


class Patches(Dataset):
    def __init__(self, folder, training):
        self.training = training
        self.paths = sorted(
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        )
        if not self.paths:
            raise ValueError(f"No images in {folder}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            w, h = image.size
            if min(w, h) < 256:
                raise ValueError(f"Image smaller than 256x256: {self.paths[index]}")
            left = random.randint(0, w - 256) if self.training else (w - 256) // 2
            top = random.randint(0, h - 256) if self.training else (h - 256) // 2
            return TF.to_tensor(image.crop((left, top, left + 256, top + 256)).convert("RGB"))


def build_teacher(root, checkpoint):
    if root:
        sys.path.insert(0, str(root.resolve()))
    from models.dcae import DCAE

    teacher = DCAE(M=320)
    state, _ = read_weights(checkpoint)
    teacher.load_state_dict(state, strict=True)
    return teacher.eval().requires_grad_(False)


def optimizers(model, lr=1e-4, aux_lr=1e-3):
    main, quantiles = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (quantiles if name.endswith(".quantiles") else main).append(param)
    return torch.optim.Adam(main, lr=lr), torch.optim.Adam(quantiles, lr=aux_lr)


def train_step(model, x, lmbda, beta, optimizer, aux_optimizer):
    optimizer.zero_grad(set_to_none=True)
    aux_optimizer.zero_grad(set_to_none=True)
    loss, rd, kd = model(x, lmbda, beta)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training objective")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        optimizer.param_groups[0]["params"], 1.0, error_if_nonfinite=True
    )
    optimizer.step()

    aux_optimizer.zero_grad(set_to_none=True)
    aux = model.student.aux_loss()
    if not torch.isfinite(aux):
        raise FloatingPointError("Non-finite entropy bottleneck loss")
    aux.backward()
    for p in aux_optimizer.param_groups[0]["params"]:
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise FloatingPointError("Invalid entropy quantile gradient")
    aux_optimizer.step()
    return loss.item(), rd.item(), kd.item()


@torch.inference_mode()
def validate(student, loader, device):
    student.eval()
    psnr, rate = 0.0, 0.0
    for x in loader:
        x = x.to(device)
        out = student(x)
        mse = (x - out["x_hat"]).square().mean().item()
        psnr -= 10 * math.log10(max(mse, 1e-12))
        rate -= sum(v.log2().sum().item() for v in out["likelihoods"].values()) / (
            x.size(-2) * x.size(-1)
        )
    if not math.isfinite(psnr + rate):
        raise FloatingPointError("Non-finite validation metrics")
    return psnr / len(loader), rate / len(loader)


def save_student(student, target, epoch, lmbda, psnr):
    state = student.state_dict()
    for name, value in state.items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Refusing to save invalid parameter {name}")
    tmp = target.with_suffix(".tmp")
    torch.save({"state_dict": state, "epoch": epoch, "lambda": lmbda, "psnr": psnr}, tmp)
    tmp.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-d", "--dataset", type=Path, required=True)
    p.add_argument("--teacher-root", type=Path, help="Directory containing models/dcae.py")
    p.add_argument("--teacher-ckpt", type=Path, required=True)
    p.add_argument("--lambda", dest="lmbda", type=float, required=True)
    p.add_argument("--val-split", default="val")
    p.add_argument("-e", "--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--aux-lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--save-path", type=Path, required=True)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lmbda < math.inf:
        p.error("Epochs, batch size and lambda must be positive")
    if args.save_path.exists() and any(args.save_path.iterdir()):
        p.error("Choose a new or empty save directory to protect earlier runs")
    device = torch.device("cuda" if args.cuda else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train = DataLoader(
        Patches(args.dataset / "train", True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    val = DataLoader(
        Patches(args.dataset / args.val_split, False), batch_size=1, num_workers=args.workers
    )
    teacher = build_teacher(args.teacher_root, args.teacher_ckpt)
    student = ScaleHyperpriorsAutoEncoder(N=192, M=320)
    model = RCKD(student, teacher).to(device)
    opts = optimizers(model, args.lr, args.aux_lr)
    args.save_path.mkdir(parents=True, exist_ok=True)
    best = -math.inf
    with (args.save_path / "history.csv").open("x", newline="", encoding="utf-8") as f:
        history = csv.writer(f)
        history.writerow(
            ["epoch", "beta_kd", "temperature", "validation_psnr", "validation_estimated_bpp"]
        )
        for epoch in range(args.epochs):
            model.train()
            beta = kd_weight(epoch, args.epochs)
            for step, x in enumerate(train):
                loss, rd, kd = train_step(model, x.to(device), args.lmbda, beta, *opts)
                if step % 100 == 0:
                    print(
                        f"Epoch {epoch+1} step {step}/{len(train)} loss={loss:.4f} RD={rd:.4f} KD={kd:.4f}"
                    )
            psnr, rate = validate(student, val, device)
            temp = model.dpd.temperature.item()
            print(
                f"Validation PSNR={psnr:.3f} estimated bpp={rate:.5f} beta={beta:.5f} T={temp:.5f}"
            )
            save_student(student, args.save_path / "last.pth", epoch + 1, args.lmbda, psnr)
            if psnr > best:
                save_student(student, args.save_path / "best.pth", epoch + 1, args.lmbda, psnr)
                best = psnr
            history.writerow([epoch + 1, beta, temp, psnr, rate])
            f.flush()


if __name__ == "__main__":
    main()
