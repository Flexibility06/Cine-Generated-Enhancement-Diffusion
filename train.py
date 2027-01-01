"""Train the conditional diffusion model on one prepared tensor bundle."""

import argparse
import math
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from diffusion.schedule import linear_betas
from diffusion.training import lr_factor, training_loss
from losses.diffusion_loss import DiffusionLoss
from models.cgebackbone import CGEBackbone
from tensor_io import CONFIGS, read_config, read_tensors


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIGS / "training.yaml")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Checkpoint directory"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="Total updates, including any resumed updates",
    )
    parser.add_argument("--batch-size", type=int, help="Samples per process")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--save-every", type=int)
    return parser.parse_args()


def plain_config(value):
    if isinstance(value, argparse.Namespace):
        return {key: plain_config(v) for key, v in vars(value).items()}
    return value


def batches(count, size, rank, world, seed, first, end):
    """Draw the same permutation on each worker, with equal rank lengths."""
    width = size * world
    per_epoch = math.ceil(count / width)
    epoch, offset = divmod(first, per_epoch)
    while epoch * per_epoch < end:
        permutation = torch.randperm(
            count, generator=torch.Generator().manual_seed(seed + epoch)
        )
        if count % world:
            permutation = torch.cat((permutation, permutation[: world - count % world]))
        for number in range(offset, per_epoch):
            if epoch * per_epoch + number >= end:
                return
            yield permutation[number * width + rank : (number + 1) * width : world]
        epoch, offset = epoch + 1, 0


def save_snapshot(
    destination, model, optimizer, scaler, criterion, settings, completed, rank, world
):
    # Gather only numeric buffers, preserving each worker's loss scales.
    states = [{} for _ in range(world)]
    for key, tensor in criterion.normalizer.state_dict().items():
        if world > 1:
            values = [torch.empty_like(tensor) for _ in range(world)]
            dist.all_gather(values, tensor.contiguous())
        else:
            values = [tensor]
        for state, value in zip(states, values):
            state[key] = value.cpu()
    if rank == 0:
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            step=completed,
            scaler=scaler.state_dict(),
            normalizers=states,
            settings=settings,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Publish complete checkpoints only. A prior snapshot is never overwritten.
        with tempfile.NamedTemporaryFile(dir=destination.parent) as tmp:
            torch.save(state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, destination)
        print(f"Saved {destination.name}", flush=True)
    if world > 1:
        dist.barrier()


def run(args, rank, world, device):
    config = read_config(args.config)
    opts = config.training
    opt = config.optim
    for key in ("batch_size", "seed"):
        if getattr(args, key) is not None:
            setattr(opts, key, getattr(args, key))
    interval = opts.snapshot_freq if args.save_every is None else args.save_every
    if min(opts.batch_size, interval, args.steps) < 1 or args.steps > opts.n_iters:
        raise ValueError("Check batch size, save interval and total step count")
    if opts.amp and device.type != "cuda":
        raise ValueError("Mixed precision training requires CUDA")
    data = read_tensors(args.input, training=True)
    count = len(data["psir_image"])
    if count < world:
        raise ValueError("Provide at least one sample per worker")
    settings = dict(config=plain_config(config), world_size=world, count=count)
    torch.manual_seed(opts.seed)
    model = CGEBackbone(config).to(device)
    criterion = DiffusionLoss(config.loss).to(device).train()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=opt.lr,
        betas=tuple(opt.betas),
        weight_decay=opt.weight_decay,
        eps=opt.eps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=opts.amp)
    first = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError(
                "Resume requires matching configuration, sample count and worker count"
            )
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        criterion.normalizer.load_state_dict(state["normalizers"][rank], strict=True)
        first = state["step"]
        del state
        if first >= args.steps:
            raise ValueError("The total step count must exceed the saved step")
    train_model = model
    if world > 1:
        train_model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )
    betas = linear_betas(config.diffusion, device)
    indices = batches(count, opts.batch_size, rank, world, opts.seed, first, args.steps)
    for step, idx in enumerate(indices, start=first):
        # Step-specific streams make dropout, diffusion noise and MI sampling resumable.
        torch.manual_seed(opts.seed + (step + 1) * world + rank)
        batch = {k: v.index_select(0, idx).to(device) for k, v in data.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=opts.amp):
            total, terms = training_loss(train_model, criterion, batch, betas)
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), opt.grad_clip, error_if_nonfinite=True
        )
        rate = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        # The reference runner updates the schedule after each optimizer step.
        optimizer.param_groups[0]["lr"] = opt.lr * lr_factor(step, config.scheduler)
        done = step + 1
        if rank == 0 and (step == first or done % 100 == 0 or done == args.steps):
            report = " ".join(f"{k}={v.item():.6g}" for k, v in terms.items())
            print(
                f"step={done} lr={rate:.6g} loss={total.item():.6g} grad_norm={norm.item():.6g} {report}",
                flush=True,
            )
        if done % interval == 0 or done == args.steps:
            save_snapshot(
                args.output / f"step_{done:08d}.pt",
                model,
                optimizer,
                scaler,
                criterion,
                settings,
                done,
                rank,
                world,
            )


def main():
    args = parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
