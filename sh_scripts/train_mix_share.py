"""Share of training draws per source and interface type (asked 2026-12-10: "how much of protein-ligand examples consist of training samples?").

Composes a training config, reads its item catalog (Arrow, raw weights) and applies the trainer's own source balancing
(miniworld.data.dataloader.sources: configured_source_weights + source_balanced_weights_from_sources) to get each item's draw
probability. Prints the share of draws per (source, weight_group), i.e. per interface bucket of the pdb items
(Protein(L)-Ligand, Protein(L)-Protein(L), ...) and per distillation source, for:
  * "fixed":  every source loads (the distfix train_item table, this run);
  * "broken": the two protein-monomer distillation sources removed and the rest renormalised -- what the earlier runs trained on,
              where every draw from those sources failed (chain '1' vs 'A') and was redrawn from the whole distribution.
The interface bucket is the item that was DRAWN; a crop around another item can still contain ligands (not counted here).
CPU, reads only.   $MW_PY sh_scripts/train_mix_share.py --config <name> -- <overrides...>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

BROKEN = {"protein_monomer", "short_protein_monomer"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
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
    path = db.catalog_cache_path
    with pa.memory_map(str(path), "r") as src:
        t = pa.ipc.open_file(src).read_all().select(["source", "weight_group", "weight", "item_kind"])
    df = t.to_pandas()
    sw = configured_source_weights(db)
    print(f"catalog {path}: {len(df):,} items; source weights {sw}; default {db.default_source_weight}")
    print(f"sampler: {cfg.data.sampler.model_dump()}")
    res = {}
    for tag, drop in (("fixed", set()), ("broken", BROKEN)):
        keep = ~df.source.isin(drop)
        w = np.zeros(len(df))
        w[keep.values] = source_balanced_weights_from_sources(
            list(df.source[keep]), list(df.weight[keep]), sw, db.default_source_weight
        )
        w = w / w.sum()
        res[tag] = pd.Series(w).groupby([df.source, df.weight_group.fillna("-")]).sum()
    out = pd.DataFrame(res).fillna(0) * 100
    out["items"] = df.groupby(["source", df.weight_group.fillna("-")]).size()
    out = out.sort_values("fixed", ascending=False)
    pd.set_option("display.width", 200)
    print("\nshare of training draws (%), by source and interface bucket of the drawn item")
    print(out.to_string(float_format=lambda v: f"{v:8.3f}"))
    lig = out.index.get_level_values(1).str.contains("Ligand", case=False)
    print(f"\nall *-Ligand buckets: fixed {out.fixed[lig].sum():.2f}%  broken {out.broken[lig].sum():.2f}%")
    pl = out.index.get_level_values(1).str.contains("Protein\\(L\\)-Ligand", regex=True)
    print(f"Protein(L)-Ligand only: fixed {out.fixed[pl].sum():.2f}%  broken {out.broken[pl].sum():.2f}%")
    print(f"per source: fixed {out.groupby(level=0).fixed.sum().round(2).to_dict()}")
    print(f"per source: broken {out.groupby(level=0).broken.sum().round(2).to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
