"""Two-layer polygon clearance with an optional conservative raster fast path."""

from dataclasses import dataclass
from math import inf, sqrt

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point, Polygon, box
from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True)
class Disc:
    x: float
    y: float
    radius: float


def polygon_disc_cover(polygon: Polygon, longitudinal_cuts=()):
    """Enclose every longitudinal slice in a circle, including its edges and interior."""
    if polygon.is_empty or not polygon.is_valid or polygon.area == 0:
        raise ValueError("Use a valid, non-degenerate footprint")
    xmin, ymin, xmax, ymax = polygon.bounds
    limits = (xmin, *longitudinal_cuts, xmax)
    discs = []
    for left, right in zip(limits, limits[1:]):
        if not xmin <= left < right <= xmax:
            raise ValueError("Longitudinal cuts must be strictly ordered inside the footprint")
        piece = polygon.intersection(box(left, ymin, right, ymax))
        if piece.is_empty:
            raise ValueError("Every longitudinal slice must intersect the footprint")
        circle = shapely.minimum_bounding_circle(piece)
        center = np.array((circle.centroid.x, circle.centroid.y))
        radius = np.nextafter(np.max(np.linalg.norm(shapely.get_coordinates(piece) - center, axis=-1)), inf)
        discs.append(Disc(*center, radius))
    return tuple(discs)


def place_polygon(polygon, xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return affine_transform(polygon, [c, -s, s, c, *xy])


def place_discs(discs, xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return tuple(Disc(xy[0] + c*d.x - s*d.y, xy[1] + s*d.x + c*d.y, d.radius) for d in discs)


@dataclass(frozen=True)
class CollisionResult:
    solid_clearance: float
    deck_clearance: float
    solid_collision: bool
    deck_violation: bool

    @property
    def feasible(self):
        return not (self.solid_collision or self.deck_violation)


@dataclass(frozen=True)
class Scene:
    deck: Polygon
    solids: BaseGeometry = GeometryCollection()

    def __post_init__(self):
        if self.deck.is_empty or not self.deck.is_valid or self.deck.area == 0 or not self.solids.is_valid:
            raise ValueError("Provide valid deck and obstacle geometries")

    def check(self, footprints, contacts, *, solid_margin=0.8, deck_margin=0.8):
        """Check body polygons against solids and the supported hull against the deck edge."""
        if min(solid_margin, deck_margin) < 0:
            raise ValueError("Collision margins must be nonnegative")
        footprint = shapely.union_all(tuple(footprints))
        if footprint.is_empty:
            raise ValueError("Provide at least one nonempty vehicle footprint")
        support = self._support(contacts)
        solid_clearance = inf if self.solids.is_empty else footprint.distance(self.solids)
        inside = self.deck.covers(support)
        edge_clearance = support.distance(self.deck.boundary) if inside else -support.distance(self.deck)
        return CollisionResult(solid_clearance, edge_clearance,
                               footprint.intersects(self.solids) or solid_clearance < solid_margin,
                               not inside or edge_clearance < deck_margin)

    @staticmethod
    def _support(contacts):
        support = MultiPoint(contacts).convex_hull
        if support.is_empty:
            raise ValueError("At least one wheel or hitch contact is required")
        return support

    def sdf(self, resolution):
        return SceneSDF.build(self, resolution)


@dataclass(frozen=True, eq=False)
class SceneSDF:
    origin: tuple[float, float]
    resolution: float
    solid: np.ndarray
    edge: np.ndarray

    @classmethod
    def build(cls, scene, resolution):
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("Grid resolution must be positive and finite")
        xmin, ymin, xmax, ymax = shapely.union_all((scene.deck, scene.solids)).bounds
        x0, y0 = xmin - 2 * resolution, ymin - 2 * resolution
        nx = int(np.ceil((xmax - x0) / resolution)) + 3
        ny = int(np.ceil((ymax - y0) / resolution)) + 3
        x, y = np.meshgrid(x0 + resolution * np.arange(nx), y0 + resolution * np.arange(ny))
        points = shapely.points(x, y)
        cell_radius = resolution / sqrt(2)
        outside = ~shapely.covers(scene.deck, points) | shapely.dwithin(scene.deck.boundary, points, cell_radius)
        solid = shapely.dwithin(scene.solids, points, cell_radius)
        return cls((x0, y0), resolution,
                   _signed_distance(solid, resolution), _signed_distance(outside, resolution))

    def lookup(self, xy, *, layer="solid", conservative=False):
        if layer not in {"solid", "edge"}:
            raise ValueError("SDF layer must be 'solid' or 'edge'")
        data = getattr(self, layer)
        xy = np.asarray(xy, dtype=float)
        grid = (xy - self.origin) / self.resolution
        index = grid.reshape(-1, 2)[:, ::-1].T
        if np.isposinf(data[0, 0]):
            valid = np.all((index >= 0) & (index <= np.array(data.shape)[:, None] - 1), axis=0)
            value = np.where(valid, inf, -inf)
        else:
            value = map_coordinates(data, index, order=1, mode="constant", cval=-inf)
        # A marked centre lies within one cell radius of every forbidden point.
        # Bilinear interpolation can introduce another cell-radius error.
        if conservative:
            value -= sqrt(2) * self.resolution
        return value.reshape(xy.shape[:-1])

    def confirms_solid_clearance(self, discs, margin=0.8):
        if not discs or margin < 0:
            raise ValueError("Provide at least one disc and a nonnegative margin")
        centers = [(disc.x, disc.y) for disc in discs]
        radii = np.array([disc.radius for disc in discs])
        return bool(np.all(self.lookup(centers, conservative=True) > radii + margin))


def _signed_distance(mask, step):
    if not np.any(mask):
        return np.full(mask.shape, inf)
    return step * (distance_transform_edt(~mask) - distance_transform_edt(mask))


def check_wheel_tracks(scene, tracks, margin=0.8):
    """Check continuous piecewise-linear wheel tracks against the deck edge."""
    paths = [tuple(points) for points in tracks]
    if not paths or any(not path for path in paths) or margin < 0:
        raise ValueError("Provide nonempty wheel tracks and a nonnegative margin")
    curves = (Point(path[0]) if len(path) == 1 else LineString(path) for path in paths)
    return all(scene.deck.covers(curve) and scene.deck.boundary.distance(curve) >= margin for curve in curves)


def trajectory_swept_area(placed_footprints):
    """Union area of the supplied time samples, in square metres."""
    return float(shapely.union_all(tuple(placed_footprints)).area)
