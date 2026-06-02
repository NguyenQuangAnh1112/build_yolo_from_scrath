import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from build_yolo.data.voc_yolo import PascalVocYoloDataset
from build_yolo.loss import YOLOLoss
from build_yolo.model import YOLOv1
from build_yolo.utils import auto_device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(name, model, lr, weight_decay):
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    if name == "adam":
        use_fused = next(model.parameters()).is_cuda
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            fused=use_fused,
            foreach=False if not use_fused else None,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def setup_distributed(requested_device):
    if "LOCAL_RANK" not in os.environ:
        return False, 0, 0, 1, auto_device(requested_device)

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if requested_device != "cuda" and requested_device != "auto":
        raise ValueError("Distributed training expects --device cuda or --device auto")
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return True, local_rank, rank, world_size, torch.device("cuda", local_rank)


def cleanup_distributed(is_distributed):
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def maybe_parallel_model(model, device, use_multi_gpu, is_distributed, local_rank):
    if is_distributed:
        return DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )

    if device.type != "cuda":
        return model

    gpu_count = torch.cuda.device_count()
    print(f"cuda_device_count: {gpu_count}")
    if use_multi_gpu and gpu_count > 1:
        print(f"using DataParallel on {gpu_count} GPUs")
        return torch.nn.DataParallel(model)
    return model


def model_state_dict(model):
    if isinstance(model, (torch.nn.DataParallel, DistributedDataParallel)):
        return model.module.state_dict()
    return model.state_dict()


def reduce_epoch_loss(local_loss_sum, local_num_batches, device, is_distributed):
    if not is_distributed:
        return local_loss_sum / max(1, local_num_batches)

    values = torch.tensor(
        [local_loss_sum, float(local_num_batches)],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return (values[0] / values[1].clamp(min=1)).item()


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, args, rank, is_distributed):
    model.train()
    running_loss = 0.0
    local_num_batches = 0

    for batch_idx, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(images)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch={epoch}, batch={batch_idx}")

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running_loss += loss.item()
        local_num_batches += 1
        if is_main_process(rank) and (batch_idx % args.log_every == 0 or batch_idx == 1):
            avg_loss = running_loss / batch_idx
            print(
                f"epoch={epoch} batch={batch_idx}/{len(loader)} "
                f"loss={loss.item():.4f} avg_loss={avg_loss:.4f}"
            )

        if args.max_batches and batch_idx >= args.max_batches:
            break

    return reduce_epoch_loss(running_loss, local_num_batches, device, is_distributed)


def run_training(args):
    if args.image_size != 448:
        raise ValueError("The current model FC layer expects image_size=448.")
    if args.B != 2:
        raise ValueError("The current loss implementation expects B=2.")

    set_seed(args.seed)
    is_distributed, local_rank, rank, world_size, device = setup_distributed(args.device)
    try:
        if is_main_process(rank):
            print(f"device: {device}")
            if is_distributed:
                print(f"distributed: world_size={world_size}")

        dataset = PascalVocYoloDataset(
            data_dir=args.data_dir,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            label_dir=args.label_dir,
            image_size=args.image_size,
            S=args.S,
            C=args.C,
        )
        if args.limit is not None and args.limit > 0 and args.limit < len(dataset):
            dataset = Subset(dataset, range(args.limit))

        sampler = DistributedSampler(dataset, shuffle=True) if is_distributed else None
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        if is_main_process(rank):
            print(f"dataset: {args.data_dir}")
            print(f"examples: {len(dataset)} batches_per_process: {len(loader)}")
            print(f"batch_size_per_process: {args.batch_size}")
            print(f"effective_batch_size: {args.batch_size * world_size}")

        model = YOLOv1(split_size=args.S, num_boxes=args.B, num_classes=args.C).to(device)
        model = maybe_parallel_model(model, device, args.multi_gpu, is_distributed, local_rank)
        criterion = YOLOLoss(
            S=args.S,
            B=args.B,
            C=args.C,
            lambda_box=args.lambda_box,
            lambda_obj=args.lambda_obj,
            lambda_noobj=args.lambda_noobj,
            lambda_class=args.lambda_class,
        )
        optimizer = build_optimizer(args.optimizer, model, args.lr, args.weight_decay)

        for epoch in range(1, args.epochs + 1):
            if sampler is not None:
                sampler.set_epoch(epoch)
            avg_loss = train_one_epoch(
                model, loader, criterion, optimizer, device, epoch, args, rank, is_distributed
            )
            if is_main_process(rank):
                print(f"epoch={epoch} done avg_loss={avg_loss:.4f}")

        if args.save_path and is_main_process(rank):
            save_path = Path(args.save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model_state_dict(model), save_path)
            print(f"saved checkpoint: {save_path}")
    finally:
        cleanup_distributed(is_distributed)

