import os
import random
import argparse
import numpy as np
import bonito
import bonito.transformer
import toml
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from .model import Model
from abc import ABC, abstractmethod
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from bonito.schedule import linear_warmup_cosine_decay
from .dataset import SimulationDataset
from tqdm import tqdm


class BaseCaller(ABC):
    @abstractmethod
    def load_model(self, model_directory) -> nn.Module:
        pass

    @abstractmethod
    def basecalling_loss(self, model, x, targets, target_lengths):
        pass


class ONTBasecaller(BaseCaller):
    def __init__(self):
        super().__init__()

    def load_model(self, model_directory):
        config_file = os.path.join(model_directory, "config.toml")
        model_file = os.path.join(model_directory, "weights_1.tar")
        config = toml.load(config_file)
        model = bonito.transformer.Model(config)
        state_dict = torch.load(model_file, map_location='cpu')
        model.load_state_dict(state_dict)
        return model

    def basecalling_loss(self, model, x, targets, target_lengths):
        model.eval()
        if len(x.size()) == 2:
            x = x.unsqueeze(dim=1)
        for conv_idx in range(5):
            x = model.encoder.conv[conv_idx](x)
        x = model.encoder.conv[5](x)
        for layer_idx in range(18):
            x = model.encoder.transformer_encoder[layer_idx](x)
        x = model.encoder.upsample(x)
        scores = model.encoder.crf(x)
        scores = scores.to(torch.float32)
        ctc_loss = model.seqdist.ctc_loss(
            scores, targets, target_lengths,
            loss_clip=None, reduction='mean', normalise_scores=True,
        )
        return ctc_loss


class Trainer(nn.Module):
    def __init__(self, caller_name, calling_model_directory):
        super().__init__()
        self.model = Model(dim=512, enc_layers=12)
        self.caller: BaseCaller = globals()[caller_name]()
        self.calling_model = self.caller.load_model(calling_model_directory)
        for param in self.calling_model.parameters():
            param.requires_grad = False

    @staticmethod
    def get_targets(norm_signals, align_paths, new_seq_lengths):
        B, T = align_paths.shape
        device = norm_signals.device
        mean_targets = torch.zeros(B, T, 1, device=device)
        noise_targets = torch.zeros(B, T, 1, device=device)
        for b in range(B):
            T_b = new_seq_lengths[b].item()
            dwells = align_paths[b, :T_b]
            total_len = dwells.sum().item()
            if total_len == 0 or total_len > norm_signals.size(1):
                continue
            sig = norm_signals[b, :total_len]
            dwells_f = dwells.float()
            seg_ids = torch.repeat_interleave(
                torch.arange(T_b, device=device), dwells,
            )
            seg_sum = torch.zeros(T_b, device=device, dtype=sig.dtype)
            seg_sum.scatter_add_(0, seg_ids, sig)
            seg_mean = seg_sum / dwells_f.clamp(min=1)
            expanded_mean = seg_mean[seg_ids]
            sq_diff = (sig - expanded_mean) ** 2
            seg_sq_sum = torch.zeros(T_b, device=device, dtype=sig.dtype)
            seg_sq_sum.scatter_add_(0, seg_ids, sq_diff)
            seg_std = (seg_sq_sum / (dwells_f - 1).clamp(min=1)).sqrt()
            seg_std = torch.where(dwells_f > 1, seg_std, torch.zeros_like(seg_std))
            mean_targets[b, :T_b, 0] = seg_mean
            noise_targets[b, :T_b, 0] = seg_std
        return mean_targets, noise_targets

    @staticmethod
    def construct_parametric_signal(mean_pred, noise_pred, align_paths, new_seq_lengths):
        B = mean_pred.size(0)
        device = mean_pred.device
        mean_flat = mean_pred.squeeze(-1)
        noise_flat = noise_pred.squeeze(-1)
        reco_signals = []
        for b in range(B):
            T_b = new_seq_lengths[b]
            dwells = align_paths[b, :T_b]
            expanded_mean = torch.repeat_interleave(mean_flat[b, :T_b], dwells)
            expanded_noise = torch.repeat_interleave(noise_flat[b, :T_b], dwells)
            signal = expanded_mean + expanded_noise * torch.randn_like(expanded_mean)
            reco_signals.append(signal)
        return torch.stack(reco_signals)

    def forward(self, norm_signals, align_seqs, new_seq_lengths, align_paths, step):
        loss_term = {}
        B = norm_signals.size(0)
        device = norm_signals.device

        max_seq_length = int(torch.max(new_seq_lengths).item())
        new_seqs = torch.zeros([B, max_seq_length], device=device, dtype=torch.long)
        new_align_paths = torch.zeros([B, max_seq_length], device=device, dtype=torch.long)
        for b in range(B):
            new_seqs[b, :new_seq_lengths[b]] = align_seqs[b, :new_seq_lengths[b]]
            new_align_paths[b, :new_seq_lengths[b]] = align_paths[b, :new_seq_lengths[b]]

        seq_mask = torch.zeros([B, new_seqs.size(1), new_seqs.size(1)], dtype=torch.bool, device=device)
        for b in range(B):
            seq_mask[b, :new_seq_lengths[b], :new_seq_lengths[b]] = True

        seq_embs = self.model.seq_encoder.forward(targets=new_seqs, mask=seq_mask)
        mean_pred = self.model.mean_predictor(seq_embs)
        noise_pred = self.model.noise_predictor(seq_embs)
        norm_reco_signal = self.construct_parametric_signal(
            mean_pred, noise_pred, new_align_paths, new_seq_lengths,
        )

        mean_targets, noise_targets = self.get_targets(norm_signals, new_align_paths, new_seq_lengths)
        pos_mask = torch.zeros(B, max_seq_length, 1, device=device)
        for b in range(B):
            pos_mask[b, :new_seq_lengths[b], 0] = 1.0
        mean_loss = (((mean_pred - mean_targets) ** 2) * pos_mask).sum() / pos_mask.sum()
        loss_term['mean_level_mse_loss'] = mean_loss
        noise_loss = (((noise_pred - noise_targets) ** 2) * pos_mask).sum() / pos_mask.sum()
        loss_term['noise_mse_loss'] = noise_loss

        loss_term['basecalling_loss'] = self.caller.basecalling_loss(
            self.calling_model,
            norm_reco_signal,
            align_seqs,
            new_seq_lengths,
        )

        loss = loss_term['mean_level_mse_loss'] + loss_term['noise_mse_loss'] + loss_term['basecalling_loss']
        return loss, loss_term


def save_checkpoint(model, optimizer, scheduler, scaler, working_directory, epoch, step=None):
    model.eval()
    directory = os.path.join(working_directory, 'weights')
    if not os.path.exists(directory):
        os.makedirs(directory)
    if step is None:
        torch.save(model.module.model.state_dict(), os.path.join(directory, 'epoch_{}.checkpoint.pth'.format(epoch + 1)))
    else:
        torch.save(model.module.model.state_dict(), os.path.join(directory, 'step_{}.checkpoint.pth'.format(step + 1)))


def to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.cuda(device, non_blocking=True)

    elif isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}

    elif isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)

    else:
        return batch


def forward_batch(model, batch, step):
    if isinstance(batch, dict):
        return model(**batch, step=step)

    elif isinstance(batch, (list, tuple)):
        return model(*batch, step=step)

    else:
        return model(batch, step=step)


def main_worker(gpu, args):
    args.batch_size = args.batch_size // args.ngpus
    args.rank = gpu
    dist.init_process_group(backend='nccl', init_method="tcp://127.0.0.1:12345", world_size=args.ngpus, rank=args.rank)
    print('GPU rank{} use batch size {}'.format(args.rank, args.batch_size))

    torch.cuda.set_device(gpu)
    torch.backends.cudnn.benchmark = True
    if args.seed is not None:
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    train_dataset = SimulationDataset(args.dataset)
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=args.ngpus, rank=args.rank, drop_last=True)
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.batch_size,
                                               shuffle=False,
                                               drop_last=True,
                                               num_workers=args.num_workers,
                                               pin_memory=True,
                                               sampler=train_sampler,
                                               )
    if gpu == 0:
        print('train dataset size {}'.format(len(train_dataset)))

    logger = None
    if args.rank == 0:
        logger_path = os.path.join(args.output, 'log')
        if not os.path.exists(logger_path):
            os.makedirs(logger_path)
        logger = SummaryWriter(logger_path)

    model = Trainer(args.caller_name, args.calling_model)
    model = model.cuda(gpu)
    model = DDP(model, device_ids=[args.rank], find_unused_parameters=False)

    optimizer = torch.optim.AdamW(
        params=filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler_fn = linear_warmup_cosine_decay(warmup_steps=500)
    scheduler = scheduler_fn(optimizer, train_loader, args.epochs, 0)
    scaler = torch.GradScaler('cuda', enabled=True)

    for epoch in range(0, args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        total_loss = 0
        step_count = 0

        for step, batched_data in tqdm(enumerate(train_loader), total=len(train_loader), desc='Epoch {}'.format(epoch)):
            global_step = epoch * len(train_loader) + step

            optimizer.zero_grad()
            batched_data = to_device(batched_data, device=gpu)
            with torch.autocast('cuda', enabled=True, dtype=torch.float16):
                loss, loss_term = forward_batch(model=model, batch=batched_data, step=global_step)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=1.0).item()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            step_count += 1

            if logger is not None and (global_step + 1) % args.log_freq == 0:
                logger.add_scalar('train/loss', loss.item(), global_step + 1)
                for loss_term_name, loss_term_val in loss_term.items():
                    if loss_term_val is not None:
                        logger.add_scalar(f'train/{loss_term_name}', loss_term_val.item(), global_step + 1)

                logger.add_scalar('train/grad_norm', grad_norm, global_step + 1)
                logger.add_scalar('train/scaler_factor', scaler.get_scale(), global_step + 1)
                logger.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step + 1)

            if args.save_every_steps is not None and (global_step + 1) % args.save_every_steps == 0:
                if args.rank == 0:
                    save_checkpoint(model, optimizer, scheduler, scaler, args.output, epoch, global_step)
                model.train()

        print('GPU_{} epoch_{} train_loss = {}'.format(args.rank, epoch + 1, total_loss / step_count))
        if args.rank == 0:
            save_checkpoint(model, optimizer, scheduler, scaler, args.output, epoch)

    if args.rank == 0:
        logger.close()

    dist.destroy_process_group()


def cli_main():
    """CLI entry point for train (called by __main__.py or standalone)."""
    parser = argparse.ArgumentParser(
        prog="python -m nano_signal_simulator train",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, help="Training dataset directory", required=True)
    parser.add_argument("--output", type=str, help="Output directory for logger and weights", required=True)
    parser.add_argument("--preset", type=str, choices=["dna_r1041", "rna004"], default=None, help="Supported sequencing preset")
    parser.add_argument("--calling_model", type=str, default=None, help="Directory of basecalling model", )
    parser.add_argument("--caller_name", type=str, default="ONTBasecaller", help="Class name of implemented basecaller")
    parser.add_argument("--batch-size", type=int, default=64, help='Total batch size')
    parser.add_argument("--epochs", type=int, default=1, help='Number of epochs')
    parser.add_argument("--lr", type=float, default=0.0002, help='Learning rate')
    parser.add_argument('--save_every_steps', type=int, default=None, help='Save checkpoint every steps')
    parser.add_argument('--log_freq', type=int, default=1, help='Logging step frequency')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of workers')
    parser.add_argument("--seed", type=int, default=42, help='Seed')
    parser.add_argument("--ngpus", type=int, default=1, help='Number of GPUs used')
    args_ = parser.parse_args()

    if args_.calling_model is None and args_.preset is None:
        raise RuntimeError("Please specify either --preset or --calling_model")

    if args_.calling_model is None and args_.preset is not None:
        bonito_root_dir = os.path.abspath(os.path.dirname(bonito.__file__))
        args_.calling_model = {
            "dna_r1041": os.path.join(bonito_root_dir, "models/dna_r10.4.1_e8.2_400bps_sup@v5.0.0"),
            "rna004": os.path.join(bonito_root_dir, "models/rna004_130bps_sup@v5.0.0"),
        }[args_.preset]
        if not os.path.exists(args_.calling_model):
            raise FileNotFoundError(
                "Please run ```bonito download --models``` to download the basecalling model before running the training script"
            )

    if not os.path.exists(args_.output):
        os.makedirs(args_.output)

    torch.backends.cudnn.benchmark = True
    if args_.seed is not None:
        os.environ['PYTHONHASHSEED'] = str(args_.seed)

    if args_.ngpus > torch.cuda.device_count():
        parser.error('--ngpus must be <= {}'.format(torch.cuda.device_count()))
    print('Current Node use {} gpus'.format(args_.ngpus))

    mp.spawn(main_worker, nprocs=args_.ngpus, args=(args_,))


if __name__ == "__main__":
    cli_main()


