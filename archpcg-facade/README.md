# archpcg-facade

Procedural + LLM-assisted facade attachment and ornament refinement library built on `archpcg-contract` (`ArchIR v1.0`).

## Features

- **4 Built-in Style Presets**:
  - `hk_neon_street`: High-density cantilevered double-sided HK neon signs (vertical + horizontal), steel truss brackets & tension rods, arcade hanging signs, fascia lightboxes, and AC pipe stacks.
  - `commercial_mall`: Corner L-shaped / flat 3D LED mega-screens, continuous LED contour & spandrel light strips, parametric perforated louver / wave-fin double-skins, sculptural canopies, and crown illuminated logos.
  - `historic_street`: Traditional carved/gold wooden fascia plaques, hanging street lanterns, wrought-iron balcony planters, and warm uplight trims.
  - `corporate_landmark`: Vertical architectural sunshade fins, sleek corner LED strips, and crown corporate illuminated signage.
- **Mount-Point vs Span-Coverage Separation**:
  - Every structural bracket/anchor point is strictly constrained to `AnchorableZoneIR` (`solid_pier`, `corner_pier`, `spandrel_beam`, `parapet_wall`, `storefront_lintel`) — **zero brackets anchored onto glass windows**.
  - Large horizontal signs, screens, and double-skins may span across normal/low windows (`span_only_non_anchor` / `avoid_critical_window`) while stretching steel truss supports to adjacent piers/spandrels.
  - P0 hard ban: **0% overlap** with `fire_rescue_window`, plus neighbor street clearance capping.
- **Procedural Sign & Screen Atlas (`SignAtlasSynthesizer`)**: Offline CJK/English neon & promo graphics packed into a single Day BaseColor Atlas + Night Emissive Atlas for minimal DrawCalls.
- **Day/Night Dual-Mode Export & Seamless Mount-Back**: Exports zero-drift layered GLBs (`_day.glb` / `_night.glb`) or merges back into ArchProto Dual-LOD tiles.
