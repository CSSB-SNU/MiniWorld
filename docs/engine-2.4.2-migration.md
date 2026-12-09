# Engine 2.4.2: what moved

> 2026-12-09: the engine is foldjet-engine (`foldjet_engine`; engine module paths below use that name), the diffusion code is
> FoldJet's `foldjet.diffusion` (MiniWorld pins FoldJet by git commit), and the "now" column gives the current locations.

Engine 2.4.2 removed `foldjet_engine.architecture`, `foldjet_engine.ops` and moved `integrations` / `tools` / `_typecheck`
(engine `docs/CHANGELOG.md`, 2.4.2 "Removed"). MiniWorld then pinned engine 2.4.2.

| was | now |
|---|---|
| `architecture.diffusion.*`, `architecture.utils.{align,se3,transform}`, `architecture.tensor_layout` | `foldjet.diffusion` (`.geometry.{alignment,se3,kabsch}`, `.tensor_layout`) |
| `architecture.exceptions`, `architecture._engine_impl`, `architecture.blocks._engine_impl` | `miniworld.layers.implementation` |
| `architecture.blocks.pairformer` | `miniworld.blocks.pairformer` |
| `architecture.blocks.{diffusion_transformer,msa_module,pair_bias_hoist,rope_swa_af3_transformer,swa_atom_transformer,template}` | `miniworld.blocks.*` |
| `architecture.primitives` (Linear / MPLinear / LayerNorm / `convert_linears_to_mp`) | `miniworld.layers.primitives` |
| `architecture.layers.{embeddings,adaln,augmented_attention}`, `architecture.layers.ops` | `miniworld.layers.{embeddings,adaln,augmented_attention,functional}` |
| `architecture.typing.typecheck` | `miniworld.utils.typecheck.typecheck` |
| `modules.swa_atom_attention.module.build_local_structure_neighbor_indices` (deleted in 2.4.2) | `miniworld.blocks.swa_neighbors` |
| `ops.augmented_attention_pair_bias` / `ops.layer_norm_linear` | `kernels.augmented_attention.whole_op.augmented_attention_pair_bias` / `kernels.layernorm_linear.interface.layer_norm_linear` |
| `foldjet_engine.integrations.*` | `foldjet_engine.kernels.integrations.*` (`optimizer` -> `foldjet_engine.utils.optimizer`) |

The shared diffusion code comes from FoldJet (a git dependency); MiniWorld imports only the self-contained `foldjet.diffusion`.
