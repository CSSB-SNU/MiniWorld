#!/bin/bash
# Copy the small metadata the loader reads to THIS node's /local_data1 (run on each node, e.g. via sbatch --nodelist): resources index, antibody list,
# CCD lmdb, train_item table. Verifies every file by cmp against the /home original. Idempotent; never touches existing files with other names.
set -euo pipefail
H=/home/psk6950/data
L=/local_data1/psk6950
mkdir -p $L/BioMolDB_20261014/metadata $L/CCD
cp -r $H/BioMolDB_20261014/metadata/resources.lmdb $L/BioMolDB_20261014/metadata/
cp $H/BioMolDB_20261014/metadata/ab_seq_id_train_20210930.tsv $L/BioMolDB_20261014/metadata/
cp $H/filtering/edge_node/train_item_20210930_distfix.tsv $L/BioMolDB_20261014/metadata/
cp -r $H/CCD/preprocessed_CCD.lmdb $L/CCD/
for f in BioMolDB_20261014/metadata/resources.lmdb/data.mdb BioMolDB_20261014/metadata/resources.lmdb/lock.mdb BioMolDB_20261014/metadata/ab_seq_id_train_20210930.tsv \
         BioMolDB_20261014/metadata/train_item_20210930_distfix.tsv CCD/preprocessed_CCD.lmdb/data.mdb CCD/preprocessed_CCD.lmdb/lock.mdb; do
  case $f in BioMolDB_20261014/metadata/train_item*) src=$H/filtering/edge_node/train_item_20210930_distfix.tsv;; BioMolDB_20261014/metadata/*) src=$H/$f;; CCD/*) src=$H/$f;; esac
  cmp "$src" "$L/$f" && echo "IDENTICAL $(stat -c %s "$L/$f") $L/$f"
done
df -h /local_data1 | tail -1
