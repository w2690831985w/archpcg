# archpcg-contract

Shared protocol & geometric foundation package (`ArchIR v1.0`) for the ArchPCG ecosystem:

- `archpcg_contract.ir`: `BuildingContextIR`, `FacadeSurfaceMapIR` (`AnchorableZoneIR` + `FacadeOpeningIR`), `PodiumApertureSpec`
- `archpcg_contract.shafts`: `VerticalShaftIR`, `VerticalShaftRegistry`, `VerticalShaftPlanner` (building-wide unified stair/elevator/riser shafts)
- `archpcg_contract.occupancy`: `SerializableOccupancy3D` (JSON-serializable priority-aware 3D collision & clearance registry)
- `archpcg_contract.blackboard`: `SharedBlackboard`, `StorefrontSlotIR`, `WindowPriorityIR`, `ShellPatchIR`, `ExtensionOutputBundle`
- `archpcg_contract.materials`: `DayNightMaterialSpec` & non-destructive Day/Night scene switcher (`emissive` + `KHR_materials_emissive_strength`)
- `archpcg_contract.sdk`: Enhanced `SafeModuleSDK` with procedural day/night & interior/facade material slots
- `archpcg_contract.llm`: Unified OpenAI-compatible structured LLM backend + base heuristic fallback
- `archpcg_contract.validators`: Hard geometric validators for facade mount-point/overlap separation, podium 100% seam closure, and vertical shaft zero-drift alignment
