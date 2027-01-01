# archpcg-podium

Procedural + LLM-assisted lower podium & commercial content refinement library built on `archpcg-contract` (`ArchIR v1.0`).

## Modes

- **`retail_strip`**: Freely re-partitions delegated street-front podium edges into custom shop counts & widths (`cafe`, `restaurant`, `convenience`, `boutique`, `lobby`) while strictly locking `floor_zs` and sealing seams with `corner_overlap_m` & `slab_overlap_m` (`100.0%` coverage, `< 1mm` Z error).
- **`integrated_mall`**: Multi-floor shopping mall with punched multi-story atrium (`ShellPatchIR.slab_voids`), glass balustrades, skylight roof, parametric 30° escalators, concourse loop, inline glass shops, anchor stores, and strict avoidance of frozen `VerticalShaftRegistry`.
- **`hybrid_podium`**: Street-front shops along main exterior edges + interior multi-floor mall atrium.

## Cross-Library Collaboration

- Consumes `BuildingContextIR.podium_aperture` and `SharedBlackboard.vertical_shafts`.
- Publishes `StorefrontSlotIR`, updated `podium_anchor_zones_by_edge` / `podium_openings_by_edge`, and `ShellPatchIR.slab_voids` onto `SharedBlackboard` for seamless `archpcg-facade` signage alignment and `archproto` shell patching.
