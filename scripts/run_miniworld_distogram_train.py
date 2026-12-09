"""Training script for categorical and EDM distogram MiniWorld variants.

Usage:
    torchrun --nproc_per_node=1 scripts/run_miniworld_distogram_train.py train \
        --config configs/miniworld/config_distogram_swa_af3_mix_local.yaml
"""

from __future__ import annotations

import copy
import logging
import os
import random
import time
from itertools import product
from pathlib import Path
from typing import Annotated, Union

import click
import numpy as np
import torch
import wandb
from hydra import compose, initialize_config_dir
from lightning import Fabric
from omegaconf import OmegaConf
from pydantic import BaseModel, Discriminator, Tag

from miniworld.configs import (
    BioMolDBConfig,
    CropConfig,
    MSAConfig,
    SamplerConfig,
    TemplateConfig,
    TokenizerConfig,
)
from miniworld.data.dataloader import BioMolDBV2Config
from miniworld.data.dataloader.dataloader import BioMolData
from miniworld.data.features.batch import Batch
from miniworld.models.distogram_only import Client, MiniSWAModel, Model
from miniworld.training.callbacks import Callback
from miniworld.utils import get_step_decay_scheduler_with_warmup, new_wandb_run_id
from miniworld.utils.script_utils import MetricsAggregator

_ModelType = Union[Model, MiniSWAModel]


_V2_DB_KEYS = frozenset(
    {"pdb", "distillation_sources", "items_path", "resources_path", "source_weights"},
)


def _define_loss_metrics() -> None:
    """Bind the step- and epoch-resolution loss curves to their own x-axes so wandb
    renders two clean panels: ``distogram_loss_step`` vs ``global_step`` (per opt-step,
    noisy) and ``distogram_loss_epoch`` vs ``epoch`` (per-epoch mean, smooth). Without
    this both land on wandb's internal step counter and read as one jagged overlay."""
    wandb.define_metric("global_step")
    wandb.define_metric("epoch")
    wandb.define_metric("train/distogram_loss_step", step_metric="global_step")
    wandb.define_metric("train/distogram_loss_epoch", step_metric="epoch")
    wandb.define_metric("train/epoch_time", step_metric="epoch")


def _db_config_variant(value: object) -> str:
    """Discriminate legacy BioMolDBConfig vs multi-source BioMolDBV2Config."""
    if isinstance(value, BioMolDBV2Config):
        return "v2"
    if isinstance(value, BioMolDBConfig):
        return "v1"
    # Duck-typing: dict / OmegaConf DictConfig both support ``key in value``.
    try:
        keys = set(value.keys())  # type: ignore[attr-defined]
    except (TypeError, AttributeError):
        return "v1"
    return "v2" if _V2_DB_KEYS & keys else "v1"


def _model_config_variant(value: object) -> str:
    """Discriminate plain distogram Model vs MiniSWAModel by presence of atom_swa."""
    if isinstance(value, MiniSWAModel.Config):
        return "mini_swa"
    if isinstance(value, Model.Config):
        return "model"
    try:
        has_atom_swa = "atom_swa" in value  # type: ignore[operator]
    except (TypeError, AttributeError):
        has_atom_swa = False
    return "mini_swa" if has_atom_swa else "model"


torch.set_float32_matmul_precision("medium")
torch.autograd.set_detect_anomaly(False)


class DataConfig(BaseModel):
    """Configuration for data loading."""

    train_db: Annotated[
        Union[
            Annotated[BioMolDBConfig, Tag("v1")],
            Annotated[BioMolDBV2Config, Tag("v2")],
        ],
        Discriminator(_db_config_variant),
    ]
    crop: CropConfig
    msa: MSAConfig
    tokenizer: TokenizerConfig
    sampler: SamplerConfig


class Config(BaseModel):
    """Overall configuration."""

    data: DataConfig
    train: Client.TrainConfig
    model: Annotated[
        Union[
            Annotated[Model.Config, Tag("model")],
            Annotated[MiniSWAModel.Config, Tag("mini_swa")],
        ],
        Discriminator(_model_config_variant),
    ]
    loss: Client.LossConfig


def _fabric_from_torchrun(
    find_unused_parameters: bool = True, **fabric_kwargs
) -> Fabric:
    """Create Fabric with node/device counts inherited from torchrun."""
    # DDP collective-sequence consistency: with the default
    # find_unused_parameters=False, data-dependent gradient flow makes a rank's
    # backward fire a different number of grad-allreduce buckets than its peers,
    # desyncing the NCCL collective sequence -> hang at the first opt-step's sync
    # backward (reproduced at nproc>=4 with real data; synthetic/nproc<=2 got
    # lucky). find_unused_parameters=True forces DDP to traverse the autograd
    # graph each step and fire every bucket, keeping the collective count
    # identical across ranks. The extra traversal is negligible vs the trunk.
    # Set via cfg.train.ddp_find_unused (default True; disable for single-GPU/debug).
    if find_unused_parameters and "strategy" not in fabric_kwargs:
        from lightning.fabric.strategies import DDPStrategy

        fabric_kwargs["strategy"] = DDPStrategy(find_unused_parameters=True)

    world_size = os.environ.get("WORLD_SIZE")
    local_world_size = os.environ.get("LOCAL_WORLD_SIZE")
    if world_size is None or local_world_size is None:
        return Fabric(**fabric_kwargs)

    devices = int(local_world_size)
    num_nodes = int(world_size) // devices
    return Fabric(devices=devices, num_nodes=num_nodes, **fabric_kwargs)


def _ceil_to_multiple(value: int, multiple: int | None) -> int:
    """Round a value up to the nearest bucket multiple."""
    if multiple is None or multiple <= 0:
        return value
    return ((value + multiple - 1) // multiple) * multiple


def _bucket_values(max_value: int, multiple: int | None) -> list[int]:
    """Enumerate every padded bucket size used by training."""
    if multiple is None or multiple <= 0:
        return [max_value]
    bucket_max = _ceil_to_multiple(max_value, multiple)
    return list(range(multiple, bucket_max + 1, multiple))


def _find_recycle_model(module: torch.nn.Module) -> _ModelType:
    """Unwrap Fabric/compile wrappers to reach the raw distogram model.

    Returns either the plain ``Model`` (pair-only trimul distogram) or
    ``MiniSWAModel`` (ESMFold2 SWA/3D-RoPE variant) — both expose ``rng`` and
    ``_forced_n_recycle`` for the recycle-loop hooks used downstream.
    """
    current: object = module
    visited: set[int] = set()

    while isinstance(current, torch.nn.Module):
        visited.add(id(current))
        if isinstance(current, (Model, MiniSWAModel)):
            return current

        for attr in ("module", "_forward_module", "_orig_mod", "model"):
            child = getattr(current, attr, None)
            if isinstance(child, torch.nn.Module) and id(child) not in visited:
                current = child
                break
        else:
            break

    msg = f"Could not unwrap raw distogram model from {type(module).__name__}."
    raise RuntimeError(msg)


def _capture_rng_state(model: _ModelType) -> dict[str, object]:
    """Capture RNG state so warmup does not perturb the real training run."""
    state: dict[str, object] = {
        "torch": torch.random.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "model_rng": copy.deepcopy(model.rng.bit_generator.state),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(model: _ModelType, state: dict[str, object]) -> None:
    """Restore RNG state after the synthetic warmup pass."""
    torch.random.set_rng_state(state["torch"])  # pyright: ignore[reportArgumentType]
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])  # pyright: ignore[reportArgumentType]
    np.random.set_state(state["numpy"])  # pyright: ignore[reportArgumentType]
    random.setstate(state["python"])  # pyright: ignore[reportArgumentType]
    model.rng.bit_generator.state = copy.deepcopy(state["model_rng"])


def _build_precompile_batch(  # noqa: PLR0915
    *,
    device: torch.device,
    msa_depth: int,
    n_tokens: int,
    n_atoms: int,
    n_templates: int,
    num_res_class: int,
) -> Batch:
    """Create a dense synthetic batch that exercises the normal train path."""
    batch = Batch.empty(
        n_temp=n_templates,
        msa_depth=msa_depth,
        n_tokens=n_tokens,
        n_atoms=n_atoms,
    ).to(device=device)

    token_idx = torch.arange(n_tokens, device=device, dtype=torch.long)
    atom_idx = torch.arange(n_atoms, device=device, dtype=torch.long)
    atom_to_token = torch.div(
        atom_idx * n_tokens,
        n_atoms,
        rounding_mode="floor",
    ).clamp(max=n_tokens - 1)
    seq_token_type = token_idx.remainder(num_res_class)

    atom_pos = torch.stack(
        [
            atom_to_token.float() * 3.0,
            atom_idx.remainder(17).float() * 0.35,
            atom_idx.div(17, rounding_mode="floor").float() * 0.15,
        ],
        dim=-1,
    ).to(torch.float32)
    token_pos = torch.stack(
        [
            token_idx.float() * 3.0,
            token_idx.remainder(11).float() * 0.4,
            token_idx.div(11, rounding_mode="floor").float() * 0.2,
        ],
        dim=-1,
    ).to(torch.float32)

    batch.name = [f"precompile_m{msa_depth}_t{n_tokens}_a{n_atoms}"]
    batch.sequence.token_type.copy_(seq_token_type.unsqueeze(0))

    batch.structure.atom_pos.copy_(atom_pos.unsqueeze(0))
    batch.structure.atom_pos_mask.fill_(True)  # noqa: FBT003
    batch.structure.atom_mask.fill_(True)  # noqa: FBT003
    batch.structure.token_mask.fill_(True)  # noqa: FBT003
    # One representative atom per token (its first): the CB distogram target reads
    # atom_is_rep, which Batch.empty leaves all False -- a zero loss and zero gradients.
    rep = torch.ones_like(atom_to_token, dtype=torch.bool)
    rep[1:] = atom_to_token[1:] != atom_to_token[:-1]
    batch.structure.atom_is_rep = rep.unsqueeze(0)
    if n_tokens > 1:
        batch.structure.token_bond = torch.stack(
            [
                torch.arange(n_tokens - 1, device=device, dtype=torch.long),
                torch.arange(1, n_tokens, device=device, dtype=torch.long),
            ],
            dim=-1,
        ).unsqueeze(0)

    batch.reference.pos.copy_(atom_pos.unsqueeze(0))
    batch.reference.mask.fill_(1.0)
    batch.reference.element.copy_(
        (6 + atom_idx.remainder(3)).to(torch.float32).unsqueeze(0),
    )
    batch.reference.charge.copy_(
        ((atom_idx.remainder(5).float() - 2.0) * 0.1).unsqueeze(0),
    )
    batch.reference.space_uid.zero_()

    batch.scheme.token_residue_idx.copy_(token_idx.unsqueeze(0))
    batch.scheme.token_idx.copy_(token_idx.unsqueeze(0))
    batch.scheme.token_asym_id.zero_()
    batch.scheme.token_entity_id.zero_()
    batch.scheme.token_sym_id.zero_()
    batch.scheme.atom_to_token_idx_map.copy_(atom_to_token.unsqueeze(0))
    batch.scheme.atom_to_chain_id.zero_()

    msa_row_offset = torch.arange(msa_depth, device=device, dtype=torch.long).unsqueeze(
        1
    )
    msa_sequences = (seq_token_type.unsqueeze(0) + msa_row_offset).remainder(20)
    batch.msa.aligned_sequences.copy_(msa_sequences.unsqueeze(0))
    # Real pipeline emits msa.mask as float32 (pipeline/msa.py); Batch.empty makes it
    # bool. Match real's dtype so the compiled graph (guarded on msa.mask dtype) from
    # warmup is reused at train time instead of recompiling on the first real batch.
    batch.msa.mask = torch.ones_like(batch.msa.mask, dtype=torch.float32)
    # Real batch's msa.has_deletion arrives as int32 (dynamo guard "actual Int");
    # match it so the compiled graph from warmup is reused instead of recompiling.
    batch.msa.has_deletion = torch.zeros_like(batch.msa.has_deletion, dtype=torch.int32)
    msa_deletion = (
        torch.linspace(
            0.0,
            1.0,
            msa_depth,
            device=device,
            dtype=torch.float32,
        )
        .unsqueeze(1)
        .expand(-1, n_tokens)
    )
    # Real deletion_value is float64 (msa.py: 2*arctan(x/3)/pi in numpy double); match it.
    batch.msa.deletion_value = msa_deletion.unsqueeze(0).to(torch.float64)
    batch.msa.profile.copy_(
        torch.nn.functional.one_hot(
            seq_token_type,
            num_classes=num_res_class,
        )
        .to(torch.float32)
        .unsqueeze(0),
    )
    batch.msa.deletion_mean.copy_(msa_deletion.mean(dim=0, keepdim=True))

    template_offsets = torch.linspace(
        0.0,
        0.3,
        n_templates,
        device=device,
        dtype=torch.float32,
    )
    cb_xyz = token_pos.unsqueeze(0).repeat(n_templates, 1, 1)
    cb_xyz[:, :, 1] += template_offsets[:, None]
    bb_offsets = torch.tensor(
        [
            [-0.55, 0.10, 0.00],
            [0.00, 0.00, 0.00],
            [0.65, -0.10, 0.00],
        ],
        device=device,
        dtype=torch.float32,
    )
    bb_xyz = token_pos.unsqueeze(0).unsqueeze(-2) + bb_offsets.view(1, 1, 3, 3)
    bb_xyz = bb_xyz.repeat(n_templates, 1, 1, 1)
    bb_xyz[:, :, :, 1] += template_offsets[:, None, None]

    batch.template.mask.fill_(True)  # noqa: FBT003
    batch.template.ids.zero_()
    batch.template.res_type.copy_(
        seq_token_type.unsqueeze(0).repeat(n_templates, 1).unsqueeze(0),
    )
    batch.template.cb_xyz.copy_(cb_xyz.unsqueeze(0))
    batch.template.cb_mask.fill_(True)  # noqa: FBT003
    batch.template.bb_xyz.copy_(bb_xyz.unsqueeze(0))
    batch.template.bb_mask.fill_(True)  # noqa: FBT003

    batch.chain.entity_type.fill_(1)
    return batch


def _warmup_bucket_shapes(client: Client, cfg: Config) -> None:
    """Exhaustively warm up all bucket/recycle combinations before training."""
    raw_model = _find_recycle_model(client.model)
    rng_state = _capture_rng_state(raw_model)
    was_training = client.model.training
    param_snapshot = {
        name: p.detach().to("cpu", copy=True) for name, p in raw_model.named_parameters()
    }

    def _to_cpu_copy(obj):  # noqa: ANN001, ANN202
        if isinstance(obj, torch.Tensor):
            return obj.detach().to("cpu", copy=True)
        if isinstance(obj, dict):
            return {k: _to_cpu_copy(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(_to_cpu_copy(v) for v in obj)
        return copy.deepcopy(obj)

    # Snapshot so the warmup's synthetic optimizer.step() doesn't pollute resumed
    # Adam moments (otherwise resume shows a loss spike on the first steps).
    optimizer_state_snapshot = _to_cpu_copy(client.optimizer.state_dict())

    msa_buckets = _bucket_values(
        cfg.data.msa.max_msa_depth,
        cfg.train.bucket_msa_multiple,
    )
    token_buckets = _bucket_values(
        cfg.data.crop.max_tokens,
        cfg.train.bucket_token_multiple,
    )
    atom_buckets = _bucket_values(
        cfg.data.crop.max_atoms,
        cfg.train.bucket_atom_multiple,
    )
    n_templates = TemplateConfig().n_templates

    # Compile the SAME path real training uses. Real forward takes the
    # ``_forced_n_recycle is None`` + ``self.training`` branch and draws n_recycle
    # from ``self.rng`` (values 1..n_recycle_max). If warmup instead sets
    # ``_forced_n_recycle`` (the other branch) it compiles a graph guarded on that
    # attribute, which the first real batch (None) invalidates -> full recompile of
    # the trunk, once per recycle count. So here we keep _forced_n_recycle=None, run
    # in train mode, and drive each recycle count via a stub rng — warming exactly
    # the graphs (per recycle count) that real training will hit.
    recycle_values = list(range(1, raw_model.n_recycle_max + 1))
    orig_rng = raw_model.rng

    def _rng_yielding(target: int) -> np.random.Generator:
        """A REAL numpy Generator (same type real training uses, so no rng-type guard
        recompile) reseeded so its first ``integers(1, n_recycle_max+1)`` == target."""
        hi = raw_model.n_recycle_max + 1
        for seed in range(10000):
            gen = np.random.default_rng(seed)
            if int(gen.integers(1, hi)) == target:
                return np.random.default_rng(seed)  # fresh, unadvanced
        return np.random.default_rng()  # fallback (shouldn't happen)

    total_bucket_shapes = len(msa_buckets) * len(token_buckets) * len(atom_buckets)
    total_variants = total_bucket_shapes * len(recycle_values)

    client.fabric.barrier()
    if client.device.type == "cuda":
        torch.cuda.synchronize(client.device)
    start_time = time.perf_counter()
    if client.is_global_zero:
        client.logger.info(
            (
                "Starting synthetic bucket warmup: %d shapes x %d recycle counts "
                "= %d forward/backward passes"
            ),
            total_bucket_shapes,
            len(recycle_values),
            total_variants,
        )

    try:
        client.model.train()
        client.optimizer.zero_grad(set_to_none=True)

        for warmup_idx, ((msa_depth, n_tokens, n_atoms), rc) in enumerate(
            product(
                product(
                    reversed(msa_buckets),
                    reversed(token_buckets),
                    reversed(atom_buckets),
                ),
                recycle_values,
            ),
            start=1,
        ):
            batch = _build_precompile_batch(
                device=client.device,
                msa_depth=msa_depth,
                n_tokens=n_tokens,
                n_atoms=n_atoms,
                n_templates=n_templates,
                num_res_class=cfg.model.shared.num_res_class,
            )
            # Real-training branch: _forced_n_recycle None + train mode; drive the
            # recycle count via the stub rng so this compiles the graph real batches reuse.
            raw_model._forced_n_recycle = None  # noqa: SLF001
            raw_model.rng = _rng_yielding(rc)
            # Mirror the real grad-accumulation step so BOTH backward graphs compile:
            # a no-sync microbatch (DDP allreduce disabled, as for the 63 accumulation
            # microbatches) and a sync one (the accumulation-boundary allreduce). This,
            # plus the recycle loop's no_grad(non-final cycle)/grad(final) transitions,
            # covers the grad_mode / requires_grad guard variants the first real opt-step
            # would otherwise recompile on.
            for sync_enabled in (True, False):
                with client.fabric.no_backward_sync(
                    client.model,  # pyright: ignore[reportArgumentType]
                    enabled=sync_enabled,
                ):
                    client.training_step(batch)
            # Run the FULL optimizer step every recycle count (not just once): the first
            # real opt-step otherwise does first-time work here (fused optimizer / compiled
            # step / DDP grad reduction over the stepped params) that stalls it. Warming it
            # per recycle count pre-compiles/pre-initializes that boundary.
            client.optimizer.step()
            client.optimizer.zero_grad(set_to_none=True)

            if client.is_global_zero and (
                warmup_idx in {1, total_variants} or warmup_idx % 4 == 0
            ):
                client.logger.info(
                    ("Bucket warmup %d/%d: msa=%d tokens=%d atoms=%d recycle=%d"),
                    warmup_idx,
                    total_variants,
                    msa_depth,
                    n_tokens,
                    n_atoms,
                    rc,
                )
    finally:
        raw_model._forced_n_recycle = None  # noqa: SLF001
        raw_model.rng = orig_rng  # restore the real Generator before RNG-state restore
        client.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for name, p in raw_model.named_parameters():
                p.copy_(param_snapshot[name].to(p.device, non_blocking=True))
        client.optimizer.load_state_dict(optimizer_state_snapshot)
        _restore_rng_state(raw_model, rng_state)
        client.model.train(was_training)

    client.fabric.barrier()
    if client.device.type == "cuda":
        torch.cuda.synchronize(client.device)
    if client.is_global_zero:
        client.logger.info(
            "Finished synthetic bucket warmup in %.1fs",
            time.perf_counter() - start_time,
        )


class VerboseCallback(Callback):
    """Log batch shape and memory usage per batch."""

    def on_train_batch_start(self, client, batch, batch_idx):  # noqa: ANN001
        client.logger.info(
            (
                "rank=%d batch=%d %s | n_tokens=%d n_atoms=%d "
                "n_msa_valid=%d n_msa_bucket=%d "
                "n_template_valid=%d n_template_bucket=%d | mem=%.2fGB"
            ),
            client.fabric.global_rank,
            batch_idx,
            str(batch.name[0]),
            batch.token_length,
            batch.atom_length,
            batch.msa_count,
            batch.msa_depth,
            batch.template_count,
            batch.template_number,
            torch.cuda.max_memory_allocated() / 1024**3,
        )


class _DummySampler:
    """Minimal sampler stand-in for the synthetic loader: honors the ``set_epoch``
    call the training loop makes, nothing else."""

    def set_epoch(self, epoch: int) -> None:  # noqa: ARG002
        return


class _SyntheticDataLoader:
    """Drop-in for the real DDP dataloader that yields a single static synthetic
    ``Batch`` (built once at the max bucket shape) ``length`` times per epoch.

    Everything downstream — ``training_epoch`` (``batch.to(device)``, grad-accum,
    optimizer step, CUDA-graph-capture callbacks) and ``training_step`` (loss +
    backward) — runs the EXACT real train path; only the data source is fake. The
    fixed max-bucket shape matches the config's pad-to-max buckets, so the single
    static shape needed for full-graph capture is preserved.
    """

    def __init__(self, batch: Batch, length: int) -> None:
        self._batch = batch
        self._length = length
        self.sampler = _DummySampler()

    def __len__(self) -> int:
        return self._length

    def __iter__(self):  # noqa: ANN204
        for _ in range(self._length):
            yield self._batch

    def set_epoch(self, epoch: int) -> None:  # noqa: ARG002 -- dataset.set_epoch stand-in
        return


def _run_cudagraph_path(cfg: Config, job_name: str | None, ckpt: Path | None) -> None:
    """Set up run dir / logging / wandb, then hand off to the CUDA-graph trainer.

    Used for the fixed-recycle path (no Fabric): sibling module cudagraph_trainer
    owns the manual-DDP + torch.cuda.CUDAGraph loop.
    """
    from cudagraph_trainer import log as cg_log
    from cudagraph_trainer import train_cudagraph

    rank = int(os.environ.get("RANK", "0"))
    if not job_name:
        job_name = cfg.train.comment
    run_sub_dir = (
        Path(cfg.train.run_dir)
        / time.strftime("%Y-%m-%d")
        / f"{time.strftime('%H%M%S')}_{job_name}"
    )
    cg_log.setLevel(logging.INFO)
    if rank == 0:
        run_sub_dir.mkdir(parents=True, exist_ok=True)
        fmt = logging.Formatter(
            f"[%(asctime)s][rank={rank}][%(name)s][%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(run_sub_dir / "train.log")
        fh.setFormatter(fmt)
        cg_log.addHandler(fh)
        cg_log.addHandler(logging.StreamHandler())
        config_dict = cfg.model_dump(mode="json")
        OmegaConf.save(OmegaConf.create(config_dict), run_sub_dir / "config.yaml")
        if cfg.train.use_wandb:
            wandb_id_file = Path(cfg.train.run_dir) / "wandb_run_id.txt"
            if wandb_id_file.exists():
                wandb_id = wandb_id_file.read_text().strip()
            else:
                wandb_id = new_wandb_run_id()
                wandb_id_file.parent.mkdir(parents=True, exist_ok=True)
                wandb_id_file.write_text(wandb_id)
            wandb.init(
                project=cfg.train.wandb_project,
                name=job_name,
                id=wandb_id,
                resume="allow",
                config=config_dict,
            )
            _define_loss_metrics()
    cg_log.info(
        "[dispatch] n_recycle_max=%s -> CUDA-graph + manual-DDP trainer (fixed recycle)",
        getattr(getattr(cfg.model, "trunk", None), "n_recycle_max", "?"),
    )
    train_cudagraph(cfg, job_name, run_sub_dir, ckpt)


@click.group()
def cli():
    pass


@cli.command()
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="config file",
)
@click.option(
    "--ckpt",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="checkpoint file",
)
@click.option(
    "--job-name",
    type=str,
    help="Job name",
)
@click.option(
    "--ckpt-strict/--no-ckpt-strict",
    default=True,
    show_default=True,
    help="Whether checkpoint loading requires an exact model/optimizer match.",
)
@click.argument("overrides", type=str, nargs=-1)
def train(  # noqa: PLR0912, PLR0915
    config: Path,
    ckpt: Path | None,
    job_name: str | None,
    ckpt_strict: bool,
    overrides: tuple[str, ...],
):
    with initialize_config_dir(str(config.parent.absolute()), version_base=None):
        cfg = compose(config_name=config.name, overrides=list(overrides))
    cfg = Config.model_validate(cfg)
    from miniworld.training.engine_backend import apply_run_options

    apply_run_options(cfg.train)
    if cfg.train.forbid_triton:
        from miniworld.training import no_triton

        no_triton.install()

    # ---- Trainer dispatch --------------------------------------------------
    # Fixed recycle (n_recycle_max == 1) -> standard torch.cuda.CUDAGraph capture
    # + manual DDP (scripts/cudagraph_trainer.py): the whole fwd+loss+bwd replays
    # as ONE graph -> reduced per-kernel CPU launch overhead. Backend-specific
    # measurements: docs/miniworld-training-cudagraph-ab.md.
    # Random recycle defaults to Fabric. Explicit random_cudagraph continuation
    # captures one graph per recycle count and chooses between them outside CUDA.
    # force_trainer: auto | cudagraph (legacy fixed path) | random_cudagraph | fabric.
    n_recycle_max = getattr(getattr(cfg.model, "trunk", None), "n_recycle_max", None)
    _force = cfg.train.force_trainer
    is_distogram_diffusion = (
        getattr(getattr(cfg.model, "trunk", None), "diffusion", None) is not None
    )
    if is_distogram_diffusion:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if _force != "fabric":
            # Diffusion captures one trunk pass. The shared trainer supports both
            # fresh initialization and full-state resume; the legacy CE path is
            # never used for this objective.
            from random_recycle_graph_trainer import train as train_diffusion_graph

            train_diffusion_graph(
                cfg, ckpt, cfg.train.resume_run_subdir, job_name=job_name
            )
            return
    if _force == "random_cudagraph":
        # One CUDA graph per recycle count. Continuing a run needs both --ckpt and train.resume_run_subdir (the run/log
        # identity is preserved); neither starts a fresh run.
        from random_recycle_graph_trainer import train as train_random_graph

        existing_run = cfg.train.resume_run_subdir
        if (ckpt is None) != (not existing_run):
            raise ValueError(
                "random_cudagraph: pass both --ckpt and train.resume_run_subdir to continue a run, or neither to start one"
            )
        train_random_graph(
            cfg, ckpt, Path(existing_run) if existing_run else None, job_name=job_name
        )
        return
    use_cudagraph = _force == "cudagraph" or (_force == "auto" and n_recycle_max == 1)
    if use_cudagraph:
        _run_cudagraph_path(cfg, job_name, ckpt)
        return

    fabric = _fabric_from_torchrun(find_unused_parameters=cfg.train.ddp_find_unused)
    fabric.launch()
    if cfg.train.seed is not None:
        fabric.seed_everything(cfg.train.seed)

    date_dir = Path(cfg.train.run_dir) / time.strftime("%Y-%m-%d")
    run_name = time.strftime("%H%M%S")
    if not job_name:
        job_name = cfg.train.comment

    run_name += f"_{job_name}"
    run_sub_dir = date_dir / run_name
    run_sub_dir.mkdir(parents=True, exist_ok=True)

    client = Client(
        Client.Config(
            train=cfg.train,
            model=cfg.model,
            loss=cfg.loss,
        ),
    )

    formatter = logging.Formatter(
        fmt=(
            f"[%(asctime)s][rank={fabric.global_rank}]"
            "[%(name)s][%(levelname)s] %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log_path = run_sub_dir / "train.log"
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    client.logger.addHandler(file_handler)

    client.logger.info(
        "[dispatch] n_recycle_max=%s -> Fabric + plain-compile trainer",
        n_recycle_max,
    )

    if cfg.train.verbose:
        client.add_callback(VerboseCallback())

    if cfg.train.compile:
        torch._dynamo.config.cache_size_limit = 128  # noqa: SLF001
        torch._dynamo.config.accumulated_cache_size_limit = 512  # noqa: SLF001
        # nn.Module integer attributes (e.g. _forced_n_recycle) are treated as static
        # guards by default -> a value change recompiles. Relax so those ints don't
        # force recompiles (see recycle-count warmup in _warmup_bucket_shapes).
        if hasattr(torch._dynamo.config, "allow_unspec_int_on_nn_module"):  # noqa: SLF001
            torch._dynamo.config.allow_unspec_int_on_nn_module = True  # noqa: SLF001
        # Default: plain fused compile (proven stable — multi-epoch runs OK).
        # reduce-overhead (inductor CUDA-graph trees) CRASHES on this model under
        # DDP: "accessing tensor output of CUDAGraphs that has been overwritten"
        # (heads.py distogram_head output reused across replays). NOT the default.
        # cfg.train.compile_mode="reduce-overhead" opts back in for experiments.
        _cmode = cfg.train.compile_mode or ""
        if _cmode:
            client.model.compile(mode=_cmode, dynamic=False)
            client.logger.info("Compiled model (mode=%s)", _cmode)
        else:
            client.model.compile(dynamic=False)
            client.logger.info("Compiled model")

    if cfg.train.seed is not None:
        # The weights above came out identical on every rank from the shared seed; training draws (dropout masks, MSA
        # row subsets) are per rank from here. Before v2.3.0 every rank kept the shared stream and applied the same masks.
        torch.manual_seed(cfg.train.seed + fabric.global_rank)

    config_dict = cfg.model_dump(mode="json")
    msg = f"config:\n{OmegaConf.to_yaml(OmegaConf.create(config_dict))}"
    client.logger.debug(msg)
    if fabric.is_global_zero:
        OmegaConf.save(OmegaConf.create(config_dict), run_sub_dir / "config.yaml")
        if cfg.train.use_wandb:
            # Stable run id kept at the run_dir root (survives autoscaler
            # preempt/resubmit, which makes a fresh timestamped run_sub_dir each
            # launch) so preemptions append to ONE wandb run instead of forking a
            # new fragmented curve every restart.
            wandb_id_file = Path(cfg.train.run_dir) / "wandb_run_id.txt"
            if wandb_id_file.exists():
                wandb_id = wandb_id_file.read_text().strip()
            else:
                wandb_id = new_wandb_run_id()
                wandb_id_file.parent.mkdir(parents=True, exist_ok=True)
                wandb_id_file.write_text(wandb_id)
            wandb.init(
                project=cfg.train.wandb_project,
                name=job_name,
                id=wandb_id,
                resume="allow",
                config=config_dict,
            )
            _define_loss_metrics()

    if cfg.train.optimizer is None or cfg.train.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(
            client.model.parameters(),
            cfg.train.max_lr,
        )
    elif cfg.train.optimizer == "Adam":
        optimizer = torch.optim.Adam(
            client.model.parameters(),
            cfg.train.max_lr,
            betas=(0.9, 0.95),
        )
    else:
        msg = f"Unsupported optimizer: {cfg.train.optimizer}"
        raise ValueError(msg)
    scheduler = get_step_decay_scheduler_with_warmup(
        optimizer=optimizer,
        warmup_steps=cfg.train.warmup_steps,
        decay_steps=cfg.train.decay_steps,
        decay_factor=cfg.train.decay_factor,
    )

    client.setup(
        fabric=fabric,
        optimizer=optimizer,
        scheduler=scheduler,
        gradient_accumulation_steps=cfg.train.grad_accum_steps,
        gradient_clip_norm=cfg.train.grad_clip_max_norm,
    )

    if ckpt:
        state_dict = torch.load(ckpt, map_location="cpu")
        client.load_state_dict(state_dict, strict=ckpt_strict)

    # Memory-PROFILE mode (guarded, off by default). train.mem_profile=true registers forward
    # hooks on the top-level trunk modules and logs each one's retained-activation delta and
    # cumulative allocation AS IT RUNS (so numbers survive an OOM later in the pass), to show
    # where the 768-token footprint goes (atom vs template vs MSA vs pairformer).
    if cfg.train.mem_profile:
        _raw = _find_recycle_model(client.model)
        _targets = {
            "atom_input_embedder": getattr(_raw, "input_feature_embedder", None),
            "template_embedder": getattr(_raw, "temp_embedder", None),
            "msa_module": getattr(_raw, "msa_module", None),
            "pairformer_blocks": getattr(_raw, "pairformer_blocks", None),
            "distogram_head": getattr(_raw, "distogram_head", None),
        }
        _GB = 1024**3

        def _mk_hooks(nm, mod):  # noqa: ANN001, ANN202
            def _pre(m, inp):  # noqa: ANN001, ANN202
                m._memprof_before = torch.cuda.memory_allocated()

            def _post(m, inp, out):  # noqa: ANN001, ANN202
                after = torch.cuda.memory_allocated()
                client.logger.info(
                    "[memprof] %-20s delta=%+.2fGB exit_alloc=%.2fGB reserved=%.2fGB",
                    nm,
                    (after - getattr(m, "_memprof_before", after)) / _GB,
                    after / _GB,
                    torch.cuda.memory_reserved() / _GB,
                )

            mod.register_forward_pre_hook(_pre)
            mod.register_forward_hook(_post)

        for _nm, _mod in _targets.items():
            if _mod is not None:
                _mk_hooks(_nm, _mod)
        client.logger.info(
            "[memprof] hooks on: %s (grad-ckpt pf=%s msa=%s)",
            [k for k, v in _targets.items() if v is not None],
            getattr(
                getattr(cfg.model.trunk, "pairformer", None),
                "n_checkpoint_segments",
                None,
            ),
            getattr(
                getattr(cfg.model.trunk, "msa_module", None),
                "n_checkpoint_segments",
                None,
            ),
        )
        _warmup_bucket_shapes(client, cfg)
        client.logger.info(
            "[memprof] DONE. peak_allocated=%.2fGB peak_reserved=%.2fGB",
            torch.cuda.max_memory_allocated() / _GB,
            torch.cuda.max_memory_reserved() / _GB,
        )
        return

    # Autotune cache-BUILD mode (guarded, off by default). With train.capture_cache=true (and
    # FOLDJET_ENGINE_RUN_AUTOTUNE=1 to unlock the full grid), install the capture hook so the
    # warmup fwd/bwd sweep records the winning triton config per (op,dtype,bucket) — with
    # the fork+SIGKILL compile-timeout guard so monster configs can't stall — then flush
    # the cache and exit WITHOUT training. Used to pre-fill the 768-token (2x crop) shapes.
    _capture_cache = cfg.train.capture_cache
    if _capture_cache:
        raise NotImplementedError("foldjet_engine.autotune (Triton autotune capture / compile-timeout guard) does not exist in foldjet-engine (miniworld-engine 3.x)")

        capture.install()
        client.logger.info(
            "[capture] autotune capture installed (build mode) — warmup will fill the cache",
        )

    _warmup_bucket_shapes(client, cfg)

    if _capture_cache:
        raise NotImplementedError("foldjet_engine.autotune (Triton autotune capture / compile-timeout guard) does not exist in foldjet-engine (miniworld-engine 3.x)")

        capture.flush(top_k=5)
        client.logger.info(
            "[capture] flushed autotune cache; exiting (cache-build mode)"
        )
        return

    world_size = fabric.world_size
    train_num_item = cfg.train.train_item // world_size

    if cfg.train.synth_data:
        # Real training path, synthetic data source: swap the BioMolDB dataloader
        # for a static synthetic Batch at the config's max bucket shape. Loss/backward/
        # grad-accum/optimizer/capture callbacks are all unchanged.
        client.logger.info(
            "train.synth_data: using synthetic dataloader (real train path, fake data)",
        )
        synth_batch = _build_precompile_batch(
            device=client.device,
            msa_depth=cfg.data.msa.max_msa_depth,
            n_tokens=cfg.data.crop.max_tokens,
            n_atoms=cfg.data.crop.max_atoms,
            n_templates=TemplateConfig().n_templates,
            num_res_class=cfg.model.shared.num_res_class,
        )
        train_dataset = _SyntheticDataLoader(synth_batch, train_num_item)
        train_dataloader = train_dataset
    else:
        train_data_config = BioMolData.BioMolConfig(
            crop_config=cfg.data.crop,
            msa_config=cfg.data.msa,
            DB_config=cfg.data.train_db,
            sampler_config=cfg.data.sampler,
            tokenizer_config=cfg.data.tokenizer,
        )
        train_dataset = BioMolData(train_data_config)
        train_dataloader = train_dataset.create_ddp_dataloader(
            world_size=world_size,
            rank=fabric.global_rank,
            seed=cfg.train.seed,
            drop_last=True,
            batch_size=cfg.train.num_batch,
            num_workers=cfg.train.num_workers,
            prefetch_factor=cfg.train.prefetch_factor,
            # Sampler draws only what the training loop consumes per rank per
            # epoch, not the full catalog — critical on multi-source manifests
            # where the catalog is millions of items.
            num_samples_per_rank=train_num_item,
            # Keep workers alive across epochs: with spawn context + many workers,
            # respawning every epoch costs ~13 min of cold pipeline fill. Safe here
            # because per-sample crop RNG is unseeded (epoch-independent) and the
            # atom-level tokenizer is deterministic, so frozen worker epoch state
            # does not change data generation.
            persistent_workers=cfg.train.num_workers > 0,
            shuffle=True,
            bucket_msa_multiple=cfg.train.bucket_msa_multiple,
            bucket_token_multiple=cfg.train.bucket_token_multiple,
            bucket_atom_multiple=cfg.train.bucket_atom_multiple,
            # Pad the template dim to a fixed n_templates so every batch has the
            # SAME template count. Otherwise it defaults to the raw per-item count
            # (1..n_templates) -> a new tensor shape per batch -> torch.compile
            # recompiles the whole trunk each time (the synthetic warmup already
            # fixes it at n_templates, so real batches otherwise recompile forever).
            bucket_template_multiple=TemplateConfig().n_templates,
        )

    train_aggregator = MetricsAggregator(client, "train", use_wandb=cfg.train.use_wandb)
    checkpoint_dir = run_sub_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    client.logger.info("Start training")

    while client.epoch < cfg.train.num_epoch:
        client.logger.info("Training Epoch %d", client.epoch)
        train_dataloader.sampler.set_epoch(client.epoch)  # pyright: ignore[reportAttributeAccessIssue]
        train_dataset.set_epoch(client.epoch)

        for step, result in enumerate(client.training_epoch(train_dataloader)):
            train_aggregator.log_step(result)
            if step == train_num_item - 1:
                break
        train_aggregator.log_epoch()

        checkpoint_path = checkpoint_dir / "last.pt"
        client.save_checkpoint(checkpoint_path)
        if client.epoch % cfg.train.save_freq == 0:
            checkpoint_path = checkpoint_dir / f"epoch={client.epoch:04d}.pt"
            client.save_checkpoint(checkpoint_path)


if __name__ == "__main__":
    # set mp start method
    torch.multiprocessing.set_start_method("spawn", force=True)
    cli()
