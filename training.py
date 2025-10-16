import os
import sys
import time

import paddle
from utils import AverageMeter, calculate_accuracy


def train_epoch(
    epoch,
    data_loader,
    model,
    criterion,
    optimizer,
    device,
    current_lr,
    epoch_logger,
    batch_logger,
    tb_writer=None,
    distributed=False,
):
    print("train at epoch {}".format(epoch))
    model.train()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    accuracies = AverageMeter()
    end_time = time.time()
    for i, (inputs, targets) in enumerate(data_loader):
        data_time.update(time.time() - end_time)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        acc = calculate_accuracy(outputs, targets)
        losses.update(loss.item(), inputs.size(0))
        accuracies.update(acc, inputs.size(0))
        optimizer.clear_gradients(set_to_zero=False)
        loss.backward()
        optimizer.step()
        batch_time.update(time.time() - end_time)
        end_time = time.time()
        if batch_logger is not None:
            batch_logger.log(
                {
                    "epoch": epoch,
                    "batch": i + 1,
                    "iter": (epoch - 1) * len(data_loader) + (i + 1),
                    "loss": losses.val,
                    "acc": accuracies.val,
                    "lr": current_lr,
                }
            )
        print(
            "Epoch: [{0}][{1}/{2}]\tTime {batch_time.val:.3f} ({batch_time.avg:.3f})\tData {data_time.val:.3f} ({data_time.avg:.3f})\tLoss {loss.val:.4f} ({loss.avg:.4f})\tAcc {acc.val:.3f} ({acc.avg:.3f})".format(
                epoch,
                i + 1,
                len(data_loader),
                batch_time=batch_time,
                data_time=data_time,
                loss=losses,
                acc=accuracies,
            )
        )
    if distributed:
        loss_sum = paddle.tensor([losses.sum], dtype=paddle.float32, device=device)
        loss_count = paddle.tensor([losses.count], dtype=paddle.float32, device=device)
        acc_sum = paddle.tensor([accuracies.sum], dtype=paddle.float32, device=device)
        acc_count = paddle.tensor(
            [accuracies.count], dtype=paddle.float32, device=device
        )
        paddle.distributed.all_reduce(
            tensor=loss_sum, op=paddle.distributed.ReduceOp.SUM
        )
        paddle.distributed.all_reduce(
            tensor=loss_count, op=paddle.distributed.ReduceOp.SUM
        )
        paddle.distributed.all_reduce(
            tensor=acc_sum, op=paddle.distributed.ReduceOp.SUM
        )
        paddle.distributed.all_reduce(
            tensor=acc_count, op=paddle.distributed.ReduceOp.SUM
        )
        losses.avg = loss_sum.item() / loss_count.item()
        accuracies.avg = acc_sum.item() / acc_count.item()
    if epoch_logger is not None:
        epoch_logger.log(
            {
                "epoch": epoch,
                "loss": losses.avg,
                "acc": accuracies.avg,
                "lr": current_lr,
            }
        )
    if tb_writer is not None:
        tb_writer.add_scalar("train/loss", losses.avg, epoch)
        tb_writer.add_scalar("train/acc", accuracies.avg, epoch)
        tb_writer.add_scalar("train/lr", accuracies.avg, epoch)
