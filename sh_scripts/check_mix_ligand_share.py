"""Exact share of training draws per sampler bucket change, from two catalogs of the same train_item table (asked 2026-12-10: raise
protein-ligand to 35 % of the training draws, as mix D).

The pdb rows of a catalog store sampler.<bucket> / clusters_of_the_bucket / rows_of_the_cluster, so between a reference catalog (main's sampler,
protein_ligand 25) and the new one (protein_ligand 200) the protein-ligand rows have weight ratio 8 and every other row ratio 1. That identifies
the protein-ligand rows exactly. The new catalog's weights are then source-balanced as the trainer does (configured_source_weights +
source_balanced_weights_from_sources) and summed per source and for the protein-ligand rows. Exit 1 if the ratios are not only {1, 8}
or the protein-ligand share is outside --want +- 1 %.  CPU, reads only.

    $MW_PY sh_scripts/check_mix_ligand_share.py --ref OLD.arrow --config <name> --want 35 -- <overrides of the new run...>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa


def read(path: str) -> pd.DataFrame:
    with pa.memory_map(path, "r") as src:
        return pa.ipc.open_file(src).read_all().select(["source", "weight"]).to_pandas()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="catalog built with main's sampler (protein_ligand 25)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--want", type=float, default=35.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    repo = Path.cwd()
    sys.path.insert(0, str(repo / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_distogram_train import Config

    from miniworld.data.dataloader.sources import configured_source_weights, source_balanced_weights_from_sources

    with initialize_config_dir(str(repo / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(compose(config_name=a.config, overrides=a.overrides))
    db = cfg.data.train_db
    ratio_want = cfg.data.sampler.protein_ligand / 25.0
    new, ref = read(str(db.catalog_cache_path)), read(a.ref)
    print(f"new {db.catalog_cache_path}: {len(new):,} rows; ref {a.ref}: {len(ref):,} rows; sampler {cfg.data.sampler.model_dump()}")
    if len(new) != len(ref) or not (new.source.values == ref.source.values).all():
        print("FAIL: the two catalogs do not have the same rows")
        return 1
    r = new.weight.values / ref.weight.values
    lig = np.isclose(r, ratio_want, rtol=1e-6)
    other = np.isclose(r, 1.0, rtol=1e-6)
    print(f"weight ratio new/ref: {int(lig.sum()):,} rows x{ratio_want:g} (protein-ligand), {int(other.sum()):,} rows x1, "
          f"{int((~lig & ~other).sum()):,} other")
    if (~lig & ~other).any() or (lig & (new.source.values != "pdb")).any():
        print("FAIL: unexpected weight ratios")
        return 1
    sw = configured_source_weights(db)
    out = {}
    for tag, df in (("new", new), ("ref", ref)):
        w = np.asarray(source_balanced_weights_from_sources(list(df.source), list(df.weight), sw, db.default_source_weight))
        w = w / w.sum()
        out[tag] = {**{f"source {k}": v for k, v in pd.Series(w).groupby(df.source.values).sum().items()},
                    "Protein(L)-Ligand rows": w[lig].sum()}
    tab = pd.DataFrame(out) * 100
    print("\nshare of training draws (%)")
    print(tab.to_string(float_format=lambda v: f"{v:7.2f}"))
    share = tab.loc["Protein(L)-Ligand rows", "new"]
    ok = abs(share - a.want) <= 1.0
    print(f"\nprotein-ligand share {share:.2f} % (want {a.want:g} +- 1): {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
