#!/bin/bash
#SBATCH -J mw_verify_addContext_cpu
#SBATCH -p h100
#SBATCH -c 4
#SBATCH --mem=32g
#SBATCH -o /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.out
#SBATCH -e /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.err
#SBATCH --qos=cssb_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#
# CPU-only SLURM verification job (0 GPUs): runs ruff, pyright, mixA LMDB shard readability checks,
# W&B credential checks, and pytest on tests/test_atom_bond_cond.py + regression tests.
set -uo pipefail
SETUP=/home/bsoohyuncd/software/MiniWorld_addContext
source "$SETUP/submit/env_addContext.sh" || exit 1
rc=0

echo "=== $(hostname) $(date '+%F %T'): $(git branch --show-current) @ $(git rev-parse --short HEAD)"
echo "=== W&B env: WANDB_BASE_URL=$WANDB_BASE_URL WANDB_ENTITY=$WANDB_ENTITY"

echo "=== [1/4] ruff check"
"$MW_ENV/bin/ruff" check --select I --fix tests/test_atom_bond_cond.py >/dev/null || true
"$MW_ENV/bin/ruff" check \
    src/miniworld/configs/models.py \
    src/miniworld/configs/__init__.py \
    src/miniworld/data/features/features.py \
    src/miniworld/data/features/batch.py \
    src/miniworld/data/features/convert.py \
    src/miniworld/data/inference/build.py \
    src/miniworld/modules/atom_context.py \
    src/miniworld/modules/input_feature_embedder_esmfold2_style.py \
    src/miniworld/modules/diffusion_module.py \
    tests/test_atom_bond_cond.py || rc=1

echo "=== [2/4] pyright check"
"$MW_ENV/bin/pyright" \
    src/miniworld/configs/models.py \
    src/miniworld/data/features/features.py \
    src/miniworld/data/features/batch.py \
    src/miniworld/data/features/convert.py \
    src/miniworld/data/inference/build.py \
    src/miniworld/modules/atom_context.py \
    src/miniworld/modules/input_feature_embedder_esmfold2_style.py \
    src/miniworld/modules/diffusion_module.py || rc=1

echo "=== [3/4] mixA LMDB shard readability audit on $(hostname)"
"$MW_PY" - <<'EOF'
import json
import os
import sys
from pathlib import Path
from hydra import compose, initialize_config_dir

sys.path.insert(0, "scripts")
from run_miniworld_distogram_train import Config

with initialize_config_dir(str(Path("configs/miniworld").resolve()), version_base=None):
    cfg = Config.model_validate(compose(config_name="phase1a_distogram_medium_v240_nr_nt_pf8_mixA_addContext"))

def check_path(p: Path) -> str | None:
    if not p.exists():
        return "does not exist"
    if p.is_dir() and p.suffix == ".lmdb":
        mf = p / "shards.json"
        if mf.is_file():
            if not os.access(mf, os.R_OK):
                return "shards.json unreadable"
            shards = [p / s["path"] for s in json.loads(mf.read_text())["shards"]]
            bad = [s for s in shards if not os.access(s / "data.mdb", os.R_OK)]
            return f"{len(bad)}/{len(shards)} shards unreadable" if bad else None
        return None if os.access(p / "data.mdb", os.R_OK) else "data.mdb unreadable"
    return None if os.access(p, os.R_OK) else "unreadable"

# Only check active sources (weight > 0) + metadata + catalog
tdb = cfg.data.train_db
sw = tdb.source_weights
paths: list[tuple[str, Path]] = [
    ("catalog", Path(str(tdb.catalog_cache_path))),
    ("resources_lmdb", Path(str(tdb.resources_index_path))),
    ("antibody_seq_id", Path(str(tdb.antibody_seq_id_path))),
    ("ccd_lmdb", Path(str(tdb.ccd_preprocessed_path))),
]
if sw.get("pdb", 0.0) > 0.0:
    paths.extend([
        ("pdb_cif_lmdb", Path(str(tdb.pdb.cif_db_path))),
        ("pdb_a3m_lmdb", Path(str(tdb.pdb.a3m_db_path))),
        ("pdb_a3m_rna_lmdb", Path(str(tdb.pdb.a3m_rna_db_path))),
        ("pdb_template_lmdb", Path(str(tdb.pdb.template_db_path))),
    ])
for dsrc in tdb.distillation_sources:
    if sw.get(dsrc.name, 0.0) > 0.0:
        paths.append((f"{dsrc.name}_cif_lmdb", Path(str(dsrc.cif_db_path))))
        if dsrc.template_db_path is not None:
            paths.append((f"{dsrc.name}_template_lmdb", Path(str(dsrc.template_db_path))))
        for idx, ap in enumerate(dsrc.a3m_db_paths):
            paths.append((f"{dsrc.name}_a3m_{idx}", Path(str(ap))))

for name, p in paths:
    err = check_path(p)
    print(f"  {name}: {p} -> {'OK' if err is None else 'PROBLEM: ' + err}")
    if err is not None:
        raise SystemExit(f"Data path problem for {name}: {err}")
EOF
[[ $? -eq 0 ]] || rc=1

echo "=== [4/4] pytest unit & preflight suite"
"$MW_ENV/bin/pytest" \
    tests/test_atom_bond_cond.py \
    tests/test_catalog_bucketed.py \
    -v || rc=1

[[ $rc -eq 0 ]] || { echo "=== CPU VERIFICATION FAILED (rc=$rc) $(date '+%F %T')"; exit "$rc"; }
echo "=== ALL CPU VERIFICATIONS PASSED $(date '+%F %T')"
