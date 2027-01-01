from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archpcg_contract.ir import OccupancyVolumeIR


def poly_to_xy_list(poly: Polygon) -> List[List[float]]:
    p = orient(poly, sign=1.0)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in list(p.exterior.coords)[:-1]]


def xy_list_to_poly(coords: Sequence[Sequence[float]]) -> Polygon:
    if len(coords) < 3:
        return Polygon()
    p = Polygon([(float(c[0]), float(c[1])) for c in coords])
    if not p.is_valid:
        p = p.buffer(0)
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda g: g.area)
    return orient(p, sign=1.0) if not p.is_empty else Polygon()


class SerializableOccupancy3D:
    """JSON-serializable, priority-aware 3D collision & safety clearance registry.

    Priority levels:
      - P0 (0): Life-safety & regulatory redlines (fire rescue windows, stair 2m firewall, entrances, street clearance)
      - P1 (1): Structural & vertical贯通 shafts (stairwells, elevator banks, mall atrium)
      - P2 (2): Primary commercial & daylight zones (storefront sign slots, canopies, critical windows)
      - P3 (3): Elastic facade attachments & decorative elements
    """

    def __init__(self, volumes: Optional[Iterable[OccupancyVolumeIR]] = None) -> None:
        self._records: List[Tuple[OccupancyVolumeIR, Polygon]] = []
        self._counter: int = 0
        if volumes:
            for v in volumes:
                self.add_volume(v)

    @staticmethod
    def _overlaps_2d(p1: Polygon, p2: Polygon, min_area: float = 1e-4) -> bool:
        if p1.is_empty or p2.is_empty:
            return False
        if not p1.intersects(p2):
            return False
        return float(p1.intersection(p2).area) > min_area

    @staticmethod
    def _overlaps_z(a0: float, a1: float, b0: float, b1: float, z_pad: float = 0.04) -> bool:
        return not (a1 - z_pad <= b0 or a0 + z_pad >= b1)

    def add_volume(self, vol: OccupancyVolumeIR) -> OccupancyVolumeIR:
        poly = xy_list_to_poly(vol.poly_xy)
        if not vol.volume_id:
            self._counter += 1
            vol = vol.model_copy(update={"volume_id": f"{vol.owner_lib}_{vol.kind}_{self._counter:04d}"})
        self._records.append((vol, poly))
        return vol

    def register_poly(
        self,
        poly: Polygon,
        z0: float,
        z1: float,
        owner_lib: str,
        tag: str,
        kind: str = "solid",
        priority: int = 3,
        clearance_poly: Optional[Polygon] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> OccupancyVolumeIR:
        vol = OccupancyVolumeIR(
            owner_lib=owner_lib,
            tag=tag,
            kind=kind,  # type: ignore[arg-type]
            priority=int(priority),
            poly_xy=poly_to_xy_list(poly),
            z0=round(float(z0), 4),
            z1=round(float(z1), 4),
            meta=dict(meta or {}),
        )
        added = self.add_volume(vol)
        if clearance_poly is not None and not clearance_poly.is_empty:
            cvol = OccupancyVolumeIR(
                owner_lib=owner_lib,
                tag=f"{tag}_clearance",
                kind="clearance",
                priority=int(priority),
                poly_xy=poly_to_xy_list(clearance_poly),
                z0=round(float(z0), 4),
                z1=round(float(z1), 4),
                meta=dict(meta or {}),
            )
            self.add_volume(cvol)
        return added

    def find_conflicts(
        self,
        solid_poly: Polygon,
        z0: float,
        z1: float,
        clearance_poly: Optional[Polygon] = None,
        max_blocking_priority: int = 3,
        ignore_owner: Optional[str] = None,
        ignore_tags: Optional[Sequence[str]] = None,
        z_pad: float = 0.04,
    ) -> List[OccupancyVolumeIR]:
        """Return all existing volumes (priority <= max_blocking_priority) colliding with candidate."""
        ign = set(ignore_tags or ())
        hits: List[OccupancyVolumeIR] = []
        for vol, vpoly in self._records:
            if vol.priority > max_blocking_priority:
                continue
            if ignore_owner and vol.owner_lib == ignore_owner:
                continue
            if vol.tag in ign:
                continue
            if not self._overlaps_z(z0, z1, vol.z0, vol.z1, z_pad=z_pad):
                continue
            if vol.kind in ("solid", "clearance", "fire_rescue"):
                if self._overlaps_2d(solid_poly, vpoly):
                    hits.append(vol)
                    continue
            if clearance_poly is not None and vol.kind == "solid":
                if self._overlaps_2d(clearance_poly, vpoly):
                    hits.append(vol)
        return hits

    def can_place(
        self,
        solid_poly: Polygon,
        z0: float,
        z1: float,
        clearance_poly: Optional[Polygon] = None,
        priority: int = 3,
        ignore_owner: Optional[str] = None,
        ignore_tags: Optional[Sequence[str]] = None,
        z_pad: float = 0.04,
    ) -> bool:
        """Check whether candidate can be placed without violating equal-or-higher priority volumes."""
        return (
            len(
                self.find_conflicts(
                    solid_poly,
                    z0,
                    z1,
                    clearance_poly=clearance_poly,
                    max_blocking_priority=priority,
                    ignore_owner=ignore_owner,
                    ignore_tags=ignore_tags,
                    z_pad=z_pad,
                )
            )
            == 0
        )

    def to_volumes(self) -> List[OccupancyVolumeIR]:
        return [v for v, _ in self._records]

    @classmethod
    def from_volumes(cls, volumes: Sequence[OccupancyVolumeIR]) -> "SerializableOccupancy3D":
        return cls(volumes=volumes)

    def __len__(self) -> int:
        return len(self._records)
