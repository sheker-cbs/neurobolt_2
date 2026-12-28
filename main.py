"""
NeuroBOLT: Resting-state EEG-to-fMRI Synthesis with Multi-dimensional Feature Mapping
By Yamin Li

NeuroBOLT is built upon the LaBraM, BIOT, BEiT-v2, timm, DeiT, and DINO codebases,
we extend our gratitude to the authors for their contributions:

- https://github.com/935963004/LaBraM
- https://github.com/ycq091044/BIOT
- https://github.com/microsoft/unilm/tree/master/beitv2
- https://github.com/rwightman/pytorch-image-models/tree/master/timm
- https://github.com/facebookresearch/deit/
- https://github.com/facebookresearch/dino

Script purpose
--------------
This script trains one NeuroBOLT model per subject on the Algermissen EEG/fMRI
dataset (intra-subject / "intrascan"). Configuration is set on an
`argparse.Namespace` in-place (no CLI parsing). Subject selection uses
`NEUROBOLT_SUBJECT`, else `NEUROBOLT_SUBJECTS`, else `SLURM_ARRAY_TASK_ID`
(see `select_subjects`). `NEUROBOLT_CAMPAIGN_DIR`, when set, is the folder
runs are written under. Each job writes a unique folder under `runs/`.
"""

import argparse
import copy  # CHANGE: copy best weights when accuracy tweaks are on
import datetime
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from timm.models import create_model

# Resolve sibling modules (engine, runtime, arch, …) regardless of cwd.
code_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(code_path)

from optim_factory import create_optimizer, LayerDecayValueAssigner
from engine import train_one_epoch, evaluate
from runtime import NativeScalerWithGradNormCount as NativeScaler
import runtime as utils
from dataset_maker import get_datasets

# ---------------------------------------------------------------------------
# Training mode: baseline (arch) vs attention (models + new_layers)
# ---------------------------------------------------------------------------
# Override with env (must match run_neuro.sh):
#   NEUROBOLT_TRAINING_MODE=baseline|attention
# Default below is used when the env var is unset.
_DEFAULT_TRAINING_MODE = 'baseline'  # 'baseline' | 'attention'
_mode_env = os.environ.get('NEUROBOLT_TRAINING_MODE', '').strip().lower()
if not _mode_env:
    TRAINING_MODE = _DEFAULT_TRAINING_MODE
elif _mode_env in ('attention', 'attn'):
    TRAINING_MODE = 'attention'
elif _mode_env in ('baseline', 'base'):
    TRAINING_MODE = 'baseline'
else:
    raise ValueError(
        f"NEUROBOLT_TRAINING_MODE={_mode_env!r}; use 'baseline' or 'attention'")

# Separate artifact roots under checkpoint_path:
#   log_baseline/  — sum/mean MSS (import arch.model)
#   log_attn/      — Band/Channel attention MSS (import models.model)
LOG_FOLDER = 'log_attn' if TRAINING_MODE == 'attention' else 'log_baseline'

if TRAINING_MODE == 'attention':
    import models.model  # registers neurobolt_default (attention MSS)
else:
    import arch.model  # registers neurobolt_default (baseline MSS)

print(f"Training mode: {TRAINING_MODE}  (artifacts under …/{LOG_FOLDER}/)")

# ---------------------------------------------------------------------------
# Filesystem locations
# ---------------------------------------------------------------------------
labram_ckpt_path = "/data/p_03183/personal_workspaces/sheker/NeuroBOLT/checkpoints/labram-base.pth"
checkpoint_path = "/data/p_03183/personal_workspaces/sheker/NeuroBOLT/checkpoints"

ALGERMISSEN_DATA_ROOT = "/data/p_03183/data/pav_algermissen/derived/py_imported/per_block/for_neurobolt/"
ALGERMISSEN_SKIP = {"sub-004", "sub-015", "sub-025"}

# Mode-specific root: {checkpoint_path}/log_baseline or …/log_attn
mode_checkpoint_root = str(Path(checkpoint_path) / LOG_FOLDER)

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
args = argparse.Namespace()

args.training_mode = TRAINING_MODE
args.log_folder = LOG_FOLDER
args.finetune = labram_ckpt_path
args.dataset_root = ALGERMISSEN_DATA_ROOT
# Overwritten per subject/job by prepare_run_dirs() to
#   {checkpoint_path}/{log_baseline|log_attn}/runs/{YYYY-MM-DD_HH:MM:SS}_j{JOB}[_a{ARRAY}]_{mode}_{subject}/
#   and .../tb/ for TensorBoard.
args.output_dir = mode_checkpoint_root
args.log_dir = str(Path(mode_checkpoint_root) / 'tb')
args.dataname = 'sub-001'

args.lr = 1e-4
args.batch_size = 8
args.epochs = 20
args.drop = 0.3
args.weight_decay = 0.01

args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"                       using device: {args.device}")

args.model = 'neurobolt_default'
args.update_freq = 2
args.qkv_bias = False
args.rel_pos_bias = False
args.abs_pos_emb = True
args.layer_scale_init_value = 0.1
args.input_size = 200
args.attn_drop_rate = 0.0
args.drop_path = 0.1
args.model_ema = False  # kept so runtime.auto_load_model / save_model see the flag
args.opt = 'adamw'
args.opt_eps = 1e-8
args.opt_betas = None
args.clip_grad = None
args.weight_decay_end = None
args.layer_decay = 0.65
args.warmup_lr = 1e-6
args.min_lr = 1e-6
args.warmup_epochs = 5
args.warmup_steps = -1
args.model_key = 'model|module'
args.model_prefix = ''
args.model_filter_name = 'gzp'
args.init_scale = 0.001
args.use_mean_pooling = True
args.disable_weight_decay_on_rel_pos_bias = False
args.seed = 12345
args.resume = ''
args.auto_resume = False
args.save_ckpt = True
args.start_epoch = 0
args.dist_eval = True
args.num_workers = 1
args.pin_mem = True
args.world_size = 1
args.local_rank = -1
args.dist_on_itp = False
args.dist_url = 'env://'

args.nb_roi = 1
args.labels_roi = 'VS'
args.TR = 1.4
args.window_sec = 16
args.model_hz = 200
args.ch_names = []  # filled from Algermissen npz in get_dataset / main


# --- CHANGE: accuracy path. Off unless NEUROBOLT_ACCURACY_TWEAKS=1.
# Original run stays above: 20 epochs, warmup 5, plain MSELoss in main().
class MSECorrLoss(torch.nn.Module):
    """Mean squared error plus a penalty on low Pearson correlation.

    Validation and test are scored by correlation. MSE on z-scored targets can
    drop by shrinking predictions toward 0 without lining the traces up.
    `corr_weight == 0` is plain MSE, which is what the original path uses.
    """

    def __init__(self, corr_weight=0.5):
        super().__init__()
        self.mse = torch.nn.MSELoss()
        self.corr_weight = corr_weight

    def forward(self, pred, target):
        mse = self.mse(pred, target)
        if self.corr_weight == 0:
            return mse
        predicted = pred.float().reshape(-1)
        actual = target.float().reshape(-1)
        predicted = predicted - predicted.mean()
        actual = actual - actual.mean()
        denom = predicted.norm() * actual.norm()
        corr = (predicted * actual).sum() / denom.clamp_min(1e-8)
        return mse + self.corr_weight * (1.0 - corr)

    def extra_repr(self):
        return f"corr_weight={self.corr_weight}"


def _env_on(name, default='0'):
    raw = os.environ.get(name, default).strip().lower()
    return raw in {'1', 'true', 'yes', 'on'}


# Accuracy path is off unless NEUROBOLT_ACCURACY_TWEAKS=1, so an existing
# 20-epoch MSE job is unchanged. The original settings stay on `args` above.
args.accuracy_tweaks = _env_on('NEUROBOLT_ACCURACY_TWEAKS', default='0')
args.corr_loss_weight = 0.0
args.early_stop_patience = 0
args.match_band_sum_scale = False
if args.accuracy_tweaks:
    # Shared: the logged run did not move until warmup finished, then
    # validation correlation peaked and training correlation kept climbing.
    # Two warmup epochs still starts the step size at 0. Clip keeps the
    # correlation term from producing a single huge step on an 8-window batch.
    args.warmup_epochs = 2
    args.clip_grad = 5.0
    if TRAINING_MODE == 'attention':
        # Band/channel scorers are not in the LaBraM checkpoint, so they need
        # longer than the baseline sum/mean pool. A smaller correlation weight
        # keeps those new scores from being driven by a noisy batch correlation.
        args.epochs = 15
        args.corr_loss_weight = 0.3
        args.early_stop_patience = 4
        args.match_band_sum_scale = True
    else:
        # On the shared baseline curve, validation correlation was highest at
        # epochs 6-8 and then fell. Eight epochs covers that peak once warmup
        # is shortened from 5 to 2.
        args.epochs = 8
        args.corr_loss_weight = 0.5
        args.early_stop_patience = 3
    print(
        f"Accuracy tweaks ON ({TRAINING_MODE}): epochs={args.epochs}, "
        f"warmup_epochs={args.warmup_epochs}, clip_grad={args.clip_grad}, "
        f"corr_loss_weight={args.corr_loss_weight}, "
        f"early_stop_patience={args.early_stop_patience}, "
        f"match_band_sum_scale={args.match_band_sum_scale}")
else:
    print(
        f"Accuracy tweaks OFF ({TRAINING_MODE}): epochs={args.epochs}, "
        f"warmup_epochs={args.warmup_epochs}, MSE loss, "
        f"checkpoint only if test correlation > 0")
# --- END CHANGE: accuracy path config


def list_algermissen_subjects(dataset_root, skip=None):
    """Sorted unique subject IDs from `{subject}_block*.npz`, minus skip set."""
    if skip is None:
        skip = ALGERMISSEN_SKIP
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Algermissen npz directory not found: {dataset_root}")
    subjects = sorted({
        p.name.split('_block')[0] for p in root.glob('*_block*.npz')
    })
    return [s for s in subjects if s not in skip]


def select_subjects(subjects):
    """Subjects for this job.

    Priority: NEUROBOLT_SUBJECT (one id), then NEUROBOLT_SUBJECTS (comma
    separated, the batch-file path), then SLURM_ARRAY_TASK_ID (0-based index
    into `subjects`, already skip-filtered). Otherwise every subject.
    """
    known = set(subjects)
    env_sub = os.environ.get('NEUROBOLT_SUBJECT', '').strip()
    if env_sub:
        if env_sub not in known:
            raise ValueError(
                f"NEUROBOLT_SUBJECT={env_sub!r} not in subject list: {subjects}")
        return [env_sub]
    env_subs = os.environ.get('NEUROBOLT_SUBJECTS', '').strip()
    if env_subs:
        chosen = []
        seen = set()
        for part in env_subs.split(','):
            name = part.strip()
            if not name or name in seen:
                continue
            if name not in known:
                raise ValueError(
                    f"NEUROBOLT_SUBJECTS entry {name!r} not in subject list: "
                    f"{subjects}")
            seen.add(name)
            chosen.append(name)
        if not chosen:
            raise ValueError(
                f"NEUROBOLT_SUBJECTS={env_subs!r} has no subject ids")
        return chosen
    array_id = os.environ.get('SLURM_ARRAY_TASK_ID', '').strip()
    if array_id != '':
        i = int(array_id)
        if i < 0 or i >= len(subjects):
            raise IndexError(
                f"SLURM_ARRAY_TASK_ID={i} out of range for {len(subjects)} "
                f"subjects: {subjects}")
        return [subjects[i]]
    return subjects


def prepare_run_dirs(args, subject, checkpoint_root):
    """Per-job run folder: log.txt, run_meta.json, tb/, checkpoints, plots.

    Layout (mode = baseline → log_baseline, attention → log_attn):
      {checkpoint_path}/{log_baseline|log_attn}/runs/
          {YYYY-MM-DD_HH:MM:SS}_j{JOB}_a{ARRAY}_{mode}_{subject}/
        log.txt, run_meta.json, predictions_vs_true_epoch*.png, tb/,
        attention_weights.jsonl and attention_weights_*_epoch*.npz (attention),
        {dataname}-VS_smooth_16s-.../   (from runtime.save_model)
    Off SLURM, JOB is `local` and `_a{ARRAY}` is omitted.
    `checkpoint_root` is the mode folder, or NEUROBOLT_CAMPAIGN_DIR when set.
    """
    ts = datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    job_id = os.environ.get('SLURM_JOB_ID', 'local')
    array_id = os.environ.get('SLURM_ARRAY_TASK_ID', '').strip()
    mode = getattr(args, 'training_mode', 'baseline')
    mode_tag = 'attn' if mode == 'attention' else 'baseline'
    if array_id:
        run_name = f'{ts}_j{job_id}_a{array_id}_{mode_tag}_{subject}'
    else:
        run_name = f'{ts}_j{job_id}_{mode_tag}_{subject}'
    run_dir = Path(checkpoint_root) / 'runs' / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'tb').mkdir(exist_ok=True)
    args.output_dir = str(run_dir)
    args.log_dir = str(run_dir / 'tb')
    meta = {
        'subject': subject,
        'training_mode': mode,
        'log_folder': getattr(args, 'log_folder', None),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'slurm_array_job_id': os.environ.get('SLURM_ARRAY_JOB_ID'),
        'slurm_array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID'),
        'model': args.model,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        # CHANGE: record the accuracy-path settings next to the original epochs
        'warmup_epochs': args.warmup_epochs,
        'accuracy_tweaks': bool(getattr(args, 'accuracy_tweaks', False)),
        'corr_loss_weight': getattr(args, 'corr_loss_weight', 0.0),
        'early_stop_patience': getattr(args, 'early_stop_patience', 0),
        'match_band_sum_scale': bool(getattr(args, 'match_band_sum_scale', False)),
        'timestamp': ts,
        'run_name': run_name,
    }
    with open(run_dir / 'run_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
        f.write('\n')
    with open(run_dir / 'log.txt', 'w', encoding='utf-8') as f:
        pass
    print(f'Run directory: {run_dir}')
    return run_dir


def get_models(args):
    """Instantiate neurobolt_default via timm's create_model registry."""
    model_kwargs = dict(
        EEG_channel=len(args.ch_names),
        num_roi=args.nb_roi,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        attn_drop_rate=args.attn_drop_rate,
        drop_block_rate=None,
        use_mean_pooling=args.use_mean_pooling,
        init_scale=args.init_scale,
        use_rel_pos_bias=args.rel_pos_bias,
        use_abs_pos_emb=args.abs_pos_emb,
        init_values=args.layer_scale_init_value,
        qkv_bias=args.qkv_bias,
    )
    eeg_length = getattr(args, "EEG_length", None)
    if eeg_length is not None:
        model_kwargs["EEG_length"] = eeg_length
    return create_model(args.model, **model_kwargs)


def get_dataset(args):
    """Load Algermissen train/test/val TensorDatasets for one subject."""
    metrics = ["mse", "corr"]
    train_dataset, test_dataset, val_dataset, ch_names = \
        get_datasets.prepare_algermissen_onesub_dataloader(
            args.dataset_root,
            args.dataname,
            model_hz=args.model_hz,
            window_sec=args.window_sec,
            tr=args.TR,
        )
    return train_dataset, test_dataset, val_dataset, ch_names, metrics, None


# --- CHANGE: plot helper used only by the accuracy path
def _save_prediction_figure(args, epoch, val_stats, test_stats):
    """Same validation/test overlay the original loop writes on a new best."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    if isinstance(val_stats['true'], list):
        val_true = torch.cat(val_stats['true'], dim=0).cpu().numpy()
        val_pred = torch.cat(val_stats['predictions'], dim=0).cpu().numpy()
        test_true = torch.cat(test_stats['true'], dim=0).cpu().numpy()
        test_pred = torch.cat(test_stats['predictions'], dim=0).cpu().numpy()
    else:
        val_true = val_stats['true']
        val_pred = val_stats['predictions']
        test_true = test_stats['true']
        test_pred = test_stats['predictions']

    val_true = np.squeeze(val_true)
    val_pred = np.squeeze(val_pred)
    test_true = np.squeeze(test_true)
    test_pred = np.squeeze(test_pred)

    ax1.plot(val_true, 'b-', label='True', alpha=0.7)
    ax1.plot(val_pred, 'r-', label='Predicted', alpha=0.7)
    ax1.set_title('Final Validation Set Predictions')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Value')
    ax1.legend()
    ax1.text(0.02, 0.98, f"Correlation: {val_stats['corr']:.3f}",
             transform=ax1.transAxes, verticalalignment='top')

    ax2.plot(test_true, 'b-', label='True', alpha=0.7)
    ax2.plot(test_pred, 'r-', label='Predicted', alpha=0.7)
    ax2.set_title('Final Test Set Predictions')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Value')
    ax2.legend()
    ax2.text(0.02, 0.98, f"Correlation: {test_stats['corr']:.3f}",
             transform=ax2.transAxes, verticalalignment='top')

    plt.tight_layout()
    save_path = os.path.join(args.output_dir, f'predictions_vs_true_epoch{epoch}.png')
    plt.savefig(save_path)
    plt.close()
# --- END CHANGE: plot helper


# --- CHANGE: attention mode logs the pooling weights BandAttention and
# ChannelAttention already compute. A nearly uniform mean means those layers
# are not selecting a band or a channel, and attention is acting like a
# scaled version of the baseline sum/mean pool.
def _norm_entropy(weights):
    """1.0 = uniform weights, 0.0 = all mass on one entry."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w = np.clip(w, 1e-12, None)
    w = w / w.sum()
    return float(-(w * np.log(w)).sum() / np.log(len(w)))


def _band_labels(n_bands, scale1=100):
    """STFT sizes used by MSSEncoder: scale1 * 2**n."""
    return [f"nfft{scale1 * (2 ** i)}" for i in range(n_bands)]


def _log_attention_weights(args, epoch, split, stats, ch_names, log_writer=None):
    """Print and save mean band/channel weights for one eval split.

    No-op in baseline mode, where evaluate() does not return these arrays.
    """
    if 'channel_weights' not in stats or 'band_weights' not in stats:
        return None
    channel_w = np.asarray(stats['channel_weights'], dtype=np.float64)
    band_w = np.asarray(stats['band_weights'], dtype=np.float64)  # (channels, bands)
    band_mean = band_w.mean(axis=0)
    n_channels = channel_w.shape[0]
    n_bands = band_mean.shape[0]
    channel_uniform = 1.0 / n_channels
    band_uniform = 1.0 / n_bands
    channel_entropy = _norm_entropy(channel_w)
    band_entropy = _norm_entropy(band_mean)
    labels = _band_labels(n_bands)
    names = list(ch_names) if ch_names is not None else [f"ch{i}" for i in range(n_channels)]
    if len(names) != n_channels:
        names = [f"ch{i}" for i in range(n_channels)]

    band_txt = " ".join(
        f"{lab}={band_mean[i]:.3f}" for i, lab in enumerate(labels))
    top = np.argsort(channel_w)[::-1][:5]
    top_txt = " ".join(f"{names[i]}={channel_w[i]:.3f}" for i in top)
    print(
        f"Attention weights ({split}, epoch {epoch}, "
        f"{stats.get('n_weight_windows', '?')} windows):")
    print(
        f"  bands: {band_txt}  uniform={band_uniform:.3f}  "
        f"norm_entropy={band_entropy:.3f}  max={band_mean.max():.3f}")
    print(
        f"  channels: top {top_txt}  uniform={channel_uniform:.3f}  "
        f"norm_entropy={channel_entropy:.3f}  max={channel_w.max():.3f}")
    print(
        "  norm_entropy near 1.0 means the weights are nearly uniform, "
        "so attention is not selecting a band or a channel.")

    summary = {
        'epoch': epoch,
        'split': split,
        'n_windows': int(stats.get('n_weight_windows', 0)),
        'band_labels': labels,
        'band_mean': [float(x) for x in band_mean],
        'band_uniform': band_uniform,
        'band_norm_entropy': band_entropy,
        'band_max': float(band_mean.max()),
        'channel_names': names,
        'channel_mean': [float(x) for x in channel_w],
        'channel_uniform': channel_uniform,
        'channel_norm_entropy': channel_entropy,
        'channel_max': float(channel_w.max()),
        'band_mean_per_channel': band_w.tolist(),
    }
    if args.output_dir and utils.is_main_process():
        path = os.path.join(args.output_dir, "attention_weights.jsonl")
        with open(path, mode="a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        np.savez(
            os.path.join(args.output_dir, f"attention_weights_{split}_epoch{epoch}.npz"),
            channel_weights=channel_w,
            band_weights=band_w,
            band_mean=band_mean,
            channel_names=np.asarray(names),
            band_labels=np.asarray(labels),
        )
    if log_writer is not None:
        log_writer.update(band_norm_entropy=band_entropy, head=f"attn_{split}", step=epoch)
        log_writer.update(channel_norm_entropy=channel_entropy, head=f"attn_{split}", step=epoch)
        log_writer.update(band_max=float(band_mean.max()), head=f"attn_{split}", step=epoch)
        log_writer.update(channel_max=float(channel_w.max()), head=f"attn_{split}", step=epoch)
        for i, lab in enumerate(labels):
            log_writer.update(**{lab: float(band_mean[i])}, head=f"attn_{split}_band", step=epoch)
    return summary
# --- END CHANGE: attention weight log


def main(args):
    """Run one full training job (all epochs) for a single subject."""
    if torch.cuda.device_count() > 1:
        args.distributed = True
        args.world_size = torch.cuda.device_count()
        args.dist_url = 'env://'
        args.dist_backend = 'nccl'
        utils.init_distributed_mode(args)
    else:
        args.distributed = False
        args.gpu = 0
        args.rank = 0
        args.world_size = 1
        print('Not using distributed mode')

    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    dataset_train, dataset_test, dataset_val, ch_names, metrics, spec_chan_ind = get_dataset(args)
    ch_names = [c.upper() for c in ch_names]
    args.ch_names = ch_names

    print("\nDataset shapes:")
    print(f"Train dataset - EEG: {dataset_train.tensors[0].shape}, fMRI: {dataset_train.tensors[1].shape}")
    print(f"Test dataset  - EEG: {dataset_test.tensors[0].shape}, fMRI: {dataset_test.tensors[1].shape}")
    print(f"Val dataset   - EEG: {dataset_val.tensors[0].shape}, fMRI: {dataset_val.tensors[1].shape}")

    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train = %s" % str(sampler_train))
    if args.dist_eval:
        if len(dataset_val) % num_tasks != 0:
            print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                  'This will slightly alter validation results as extra duplicate entries are added to achieve '
                  'equal num of samples per-process.')
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        sampler_test = torch.utils.data.DistributedSampler(
            dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    # Eval must not use the full split as one batch. Attention scores are
    # [B, heads, tokens, tokens]; a ~200-window split is ~9 GiB for that
    # matrix alone, and softmax allocates a second copy. Chunked eval still
    # reports correlation on the concatenated predictions (engine.evaluate).
    eval_batch_size = args.batch_size
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=eval_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=eval_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    model = get_models(args)
    # --- CHANGE: attention only, and only when accuracy tweaks are on.
    # Rescale band pooling so uniform weights match the baseline sum.
    if getattr(args, 'match_band_sum_scale', False):
        band_attn = getattr(getattr(model, 'mss_module', None), 'band_attn', None)
        if band_attn is not None:
            band_attn.match_sum_scale = True
            print("Band attention scale: uniform weights reproduce the baseline sum")
    # --- END CHANGE: band sum scale
    # Restore head_act (previously commented out here). VS prediction is MSE
    # regression, so Identity — not sigmoid/softmax. Live NeuroBOLTransformer
    # did not define the attr, which raised AttributeError in forward.
    model.head_act = torch.nn.Identity()

    patch_size = model.patch_size
    print("Patch size = %s" % str(patch_size))
    args.window_size = (1, args.input_size // patch_size)
    args.patch_size = patch_size

    if args.finetune:
        if args.finetune.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.finetune, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.finetune, map_location='cpu', weights_only=False)

        print("Load ckpt from %s" % args.finetune)
        checkpoint_model = None
        for model_key in args.model_key.split('|'):
            if model_key in checkpoint:
                checkpoint_model = checkpoint[model_key]
                print("Load state_dict by model_key = %s" % model_key)
                break
        if checkpoint_model is None:
            checkpoint_model = checkpoint
        if (checkpoint_model is not None) and (args.model_filter_name != ''):
            all_keys = list(checkpoint_model.keys())
            new_dict = OrderedDict()
            for key in all_keys:
                if key.startswith('student.'):
                    new_dict[key[8:]] = checkpoint_model[key]
            checkpoint_model = new_dict

        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        all_keys = list(checkpoint_model.keys())
        for key in all_keys:
            if "relative_position_index" in key:
                checkpoint_model.pop(key)
        utils.load_state_dict(model, checkpoint_model, prefix=args.model_prefix)

    model.to(device)

    model_ema = None
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params:', n_parameters)

    total_batch_size = args.batch_size * args.update_freq * utils.get_world_size()
    num_training_steps_per_epoch = len(dataset_train) // total_batch_size
    print("LR = %.8f" % args.lr)
    print("Batch size = %d" % total_batch_size)
    print("Update frequent = %d" % args.update_freq)
    print("Number of training examples = %d" % len(dataset_train))
    print("Number of training training per epoch = %d" % num_training_steps_per_epoch)

    if args.layer_decay < 1.0:
        num_layers = model_without_ddp.get_num_layers()
        assigner = LayerDecayValueAssigner(
            list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)))
    else:
        assigner = None

    if assigner is not None:
        print("Assigned values = %s" % str(assigner.values))

    skip_weight_decay_list = model.no_weight_decay()

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    optimizer = create_optimizer(
        args, model_without_ddp, skip_list=skip_weight_decay_list,
        get_num_layer=assigner.get_layer_id if assigner is not None else None,
        get_layer_scale=assigner.get_scale if assigner is not None else None)
    loss_scaler = NativeScaler()

    print("Use step level LR scheduler!")
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )
    if args.weight_decay_end is None:
        args.weight_decay_end = args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, num_training_steps_per_epoch)
    print("Max WD = %.7f, Min WD = %.7f" % (max(wd_schedule_values), min(wd_schedule_values)))

    # --- CHANGE: train loss. else is the original MSELoss.
    if args.accuracy_tweaks:
        criterion = MSECorrLoss(corr_weight=args.corr_loss_weight)
        print(
            "Train loss is MSE + corr_weight * (1 - batch correlation). "
            "Val and test loss stay plain MSE.")
    else:
        criterion = torch.nn.MSELoss()
    # --- END CHANGE: train loss
    print("criterion = %s" % str(criterion))

    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp,
        optimizer=optimizer, loss_scaler=loss_scaler, model_ema=model_ema)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_corr_test = 0.0  # original path
    min_mse = 10  # original path
    # --- CHANGE: accuracy path tracks validation correlation, not min val MSE
    best_val_corr = -np.inf
    best_epoch = -1
    test_corr_at_best = float('nan')
    epochs_without_improve = 0
    best_state = None
    # --- END CHANGE: accuracy-path trackers
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch * args.update_freq)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer,
            device, epoch, loss_scaler, args.clip_grad, model_ema,
            log_writer=log_writer, start_steps=epoch * num_training_steps_per_epoch,
            lr_schedule_values=lr_schedule_values, wd_schedule_values=wd_schedule_values,
            num_training_steps_per_epoch=num_training_steps_per_epoch, update_freq=args.update_freq,
            ch_names=ch_names, is_binary=args.nb_roi == 1, spec_chan=spec_chan_ind
        )

        val_stats = evaluate(data_loader_val, model, device, header='Val:', ch_names=ch_names, metrics=metrics,
                             is_binary=args.nb_roi == 1)
        print(f"Correlation of the network on the {len(dataset_val)} val EEG: {val_stats['corr']:.2f}")
        test_stats = evaluate(data_loader_test, model, device, header='Test:', ch_names=ch_names, metrics=metrics,
                              is_binary=args.nb_roi == 1)
        print(f"Correlation of the network on the {len(dataset_test)} test EEG: {test_stats['corr']:.2f}")
        # CHANGE: attention mode only. Baseline evaluate() returns no weights.
        val_attn = _log_attention_weights(
            args, epoch, 'val', val_stats, ch_names, log_writer=log_writer)
        test_attn = _log_attention_weights(
            args, epoch, 'test', test_stats, ch_names, log_writer=log_writer)
        train_corr = train_stats["corr"]
        val_mse = val_stats["mse"]
        val_corr = val_stats["corr"]
        test_mse = test_stats["mse"]
        test_corr = test_stats["corr"]
        epochname = (
            f"{epoch}-trcorr{train_corr:.2f}-valmse{val_mse:.4f}"
            f"-valcorr{val_corr:.4f}-testmse{test_mse:.4f}-testcorr{test_corr:.4f}"
        )
        # --- CHANGE: accuracy path saves the best validation correlation.
        # Test correlation is logged and does not decide the checkpoint.
        if args.accuracy_tweaks:
            improved = np.isfinite(val_corr) and val_corr > best_val_corr
            if improved:
                best_val_corr = val_corr
                best_epoch = epoch
                test_corr_at_best = test_corr
                epochs_without_improve = 0
                best_state = copy.deepcopy(model_without_ddp.state_dict())
                if utils.get_rank() == 0:
                    _save_prediction_figure(args, epoch, val_stats, test_stats)
                if args.output_dir and args.save_ckpt:
                    utils.save_model(
                        args=args, model=model, model_without_ddp=model_without_ddp,
                        optimizer=optimizer, loss_scaler=loss_scaler,
                        epoch=epochname, model_ema=model_ema)
            elif epoch >= args.warmup_epochs:
                epochs_without_improve += 1
            print(
                f"Best val corr: {best_val_corr:.2f} at epoch {best_epoch}, "
                f"test corr at that epoch: {test_corr_at_best:.2f}")
        # --- END CHANGE: accuracy-path checkpoint
        # --- original path: best val MSE, save only if test correlation > 0
        elif min_mse > val_stats["mse"]:
            min_mse = val_stats["mse"]
            max_corr_test = test_stats["corr"]

            if utils.get_rank() == 0:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
                if isinstance(val_stats['true'], list):
                    val_true = torch.cat(val_stats['true'], dim=0).cpu().numpy()
                    val_pred = torch.cat(val_stats['predictions'], dim=0).cpu().numpy()
                    test_true = torch.cat(test_stats['true'], dim=0).cpu().numpy()
                    test_pred = torch.cat(test_stats['predictions'], dim=0).cpu().numpy()
                else:
                    val_true = val_stats['true']
                    val_pred = val_stats['predictions']
                    test_true = test_stats['true']
                    test_pred = test_stats['predictions']

                val_true = np.squeeze(val_true)
                val_pred = np.squeeze(val_pred)
                test_true = np.squeeze(test_true)
                test_pred = np.squeeze(test_pred)

                ax1.plot(val_true, 'b-', label='True', alpha=0.7)
                ax1.plot(val_pred, 'r-', label='Predicted', alpha=0.7)
                ax1.set_title('Final Validation Set Predictions')
                ax1.set_xlabel('Time Points')
                ax1.set_ylabel('Value')
                ax1.legend()
                val_corr = val_stats['corr']
                ax1.text(0.02, 0.98, f'Correlation: {val_corr:.3f}',
                         transform=ax1.transAxes, verticalalignment='top')

                ax2.plot(test_true, 'b-', label='True', alpha=0.7)
                ax2.plot(test_pred, 'r-', label='Predicted', alpha=0.7)
                ax2.set_title('Final Test Set Predictions')
                ax2.set_xlabel('Time Points')
                ax2.set_ylabel('Value')
                ax2.legend()
                test_corr = test_stats['corr']
                ax2.text(0.02, 0.98, f'Correlation: {test_corr:.3f}',
                         transform=ax2.transAxes, verticalalignment='top')

                plt.tight_layout()
                save_path = os.path.join(args.output_dir, f'predictions_vs_true_epoch{epoch}.png')
                plt.savefig(save_path)
                plt.close()

            if args.output_dir and args.save_ckpt and test_corr > 0:
                utils.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch=epochname, model_ema=model_ema)
        # --- END original path

        if not args.accuracy_tweaks:
            print(f'Min mse val: {min_mse:.2f}, max corr test: {max_corr_test:.2f}')
        if log_writer is not None:
            for key, value in val_stats.items():
                if key == 'corr':
                    log_writer.update(correlation=float(value), head="val", step=epoch)
                elif key == 'mse':
                    log_writer.update(MSE=float(value), head="val", step=epoch)
                elif key == 'loss':
                    log_writer.update(loss=float(value), head="val", step=epoch)
            for key, value in test_stats.items():
                if key == 'corr':
                    log_writer.update(correlation=float(value), head="test", step=epoch)
                elif key == 'mse':
                    log_writer.update(MSE=float(value), head="test", step=epoch)
                elif key == 'loss':
                    log_writer.update(loss=float(value), head="test", step=epoch)

        scalar_keys = ['mse', 'corr', 'loss']
        log_stats = {
            **{f'train_{k}': float(v) for k, v in train_stats.items()},
            **{f'val_{k}': float(v) for k, v in val_stats.items() if k in scalar_keys},
            **{f'test_{k}': float(v) for k, v in test_stats.items() if k in scalar_keys},
            'epoch': epoch,
            'n_parameters': n_parameters
        }
        # CHANGE: keep the uniformity scores in log.txt. Full weight vectors
        # are in attention_weights.jsonl.
        if val_attn is not None:
            log_stats['val_band_norm_entropy'] = val_attn['band_norm_entropy']
            log_stats['val_channel_norm_entropy'] = val_attn['channel_norm_entropy']
            log_stats['val_band_max'] = val_attn['band_max']
            log_stats['val_channel_max'] = val_attn['channel_max']
        if test_attn is not None:
            log_stats['test_band_norm_entropy'] = test_attn['band_norm_entropy']
            log_stats['test_channel_norm_entropy'] = test_attn['channel_norm_entropy']
            log_stats['test_band_max'] = test_attn['band_max']
            log_stats['test_channel_max'] = test_attn['channel_max']

        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

        # --- CHANGE: stop after warmup if val correlation has stalled, then
        # reload that epoch so the final eval is not the last epoch.
        if (args.accuracy_tweaks and args.early_stop_patience > 0
                and epoch >= args.warmup_epochs
                and epochs_without_improve >= args.early_stop_patience):
            print(
                f"Early stop at epoch {epoch}: validation correlation did not "
                f"improve for {args.early_stop_patience} epochs after warmup")
            break

    if args.accuracy_tweaks and best_state is not None:
        model_without_ddp.load_state_dict(best_state)
        print(
            f"Restored epoch {best_epoch} "
            f"(val corr {best_val_corr:.2f}) for the final evaluation")
    # --- END CHANGE: early stop and restore

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    print("Final evaluation and plotting...")
    final_val = evaluate(data_loader_val, model, device, header='Val:', ch_names=ch_names,
                         metrics=metrics, is_binary=args.nb_roi == 1)
    final_test = evaluate(data_loader_test, model, device, header='Test:', ch_names=ch_names,
                          metrics=metrics, is_binary=args.nb_roi == 1)
    # CHANGE: weights of the model used for the final evaluation. On the
    # accuracy path this is the restored best-validation epoch, not the last one.
    final_epoch = best_epoch if (args.accuracy_tweaks and best_state is not None) else (args.epochs - 1)
    _log_attention_weights(args, final_epoch, 'val_final', final_val, ch_names, log_writer=log_writer)
    _log_attention_weights(args, final_epoch, 'test_final', final_test, ch_names, log_writer=log_writer)


if __name__ == '__main__':
    # submit_sub.sh sets NEUROBOLT_CAMPAIGN_DIR to
    # {checkpoints}/{log_baseline|log_attn}/{YYYY-MM-DD_HH:MM:SS}.
    # Without it, runs land directly under the mode folder.
    campaign = os.environ.get('NEUROBOLT_CAMPAIGN_DIR', '').strip()
    checkpoint_root = campaign or mode_checkpoint_root
    Path(checkpoint_root).mkdir(parents=True, exist_ok=True)
    print(f"Artifact root ({TRAINING_MODE}): {checkpoint_root}")

    all_subjects = list_algermissen_subjects(
        args.dataset_root, skip=ALGERMISSEN_SKIP)
    subjects = select_subjects(all_subjects)
    print(f"Algermissen subject list ({len(all_subjects)}): {all_subjects}")
    print(f"This job will train: {subjects}")
    for i, s in enumerate(all_subjects):
        print(f"  array task {i} -> {s}")

    skip_completed = _env_on('NEUROBOLT_SKIP_COMPLETED')
    for subject in subjects:
        if skip_completed:
            hits = list(Path(checkpoint_root).glob(
                f"runs/*_{subject}/{subject}-VS_smooth_16s-*/checkpoint-epoch*.pth"))
            if hits:
                print(f"Skipping {subject}: found {hits[0]}")
                continue
        print(
            f"\n{'='*60}\n"
            f"Starting NeuroBOLT ({TRAINING_MODE}) training for {subject}\n"
            f"{'='*60}\n")
        args.dataname = subject
        prepare_run_dirs(args, subject, checkpoint_root)
        main(args)
        print(f"Completed training for {subject}")
    print("\nAll subjects completed!")
