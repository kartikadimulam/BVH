from __future__ import annotations

from typing import Optional, Tuple
from math import hypot, inf, sqrt
from shape import Shape
from vector2d import Vector2D

Point = Tuple[float, float]

def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx

class Triangle(Shape):

    def __init__(self, a: Point, b: Point, c: Point):
        self.a: Point = a
        self.b: Point = b
        self.c: Point = c

    # ------------------------------------------------------------------
    # Shape interface
    # ------------------------------------------------------------------
    def get_min_surrounding_point(self) -> Point:
        a, b, c = self.a, self.b, self.c
        return (min(a[0], b[0], c[0]), min(a[1], b[1], c[1]))

    def get_max_surrounding_point(self) -> Point:
        a, b, c = self.a, self.b, self.c
        return (max(a[0], b[0], c[0]), max(a[1], b[1], c[1]))

    def get_center(self) -> Point:
        a, b, c = self.a, self.b, self.c
        return ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0)

    def contains_point(self, point: Point) -> bool:
        a, b, c = self.a, self.b, self.c
        px, py = point
        eps = Shape.EPSILON

        area2 = _cross(b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1])
        if abs(area2) <= eps:
            return self._degenerate_contains(point)
        sign = 1.0 if area2 > 0 else -1.0
        for p, q in ((a, b), (b, c), (c, a)):
            ex, ey = q[0] - p[0], q[1] - p[1]
            dist = sign * _cross(ex, ey, px - p[0], py - p[1]) / hypot(ex, ey)
            if dist < -eps:
                return False
        return True

    def find_intersection(self, origin: Point, direction: Vector2D) -> Optional[Point]:

        dx, dy = direction.x, direction.y
        dd = dx * dx + dy * dy
        if dd == 0:
            return None
        dlen = sqrt(dd)
        eps = Shape.EPSILON
        t_tol = eps / dlen

        verts = (self.a, self.b, self.c)
        best_t = inf

        for i in range(3):
            p, q = verts[i], verts[(i + 1) % 3]
            ex, ey = q[0] - p[0], q[1] - p[1]
            wx, wy = p[0] - origin[0], p[1] - origin[1]
            denom = _cross(dx, dy, ex, ey)

            if abs(denom) <= eps * dlen * hypot(ex, ey):
                if abs(_cross(wx, wy, dx, dy)) / dlen > eps:
                    continue
                for pt in (p, q):
                    t = ((pt[0] - origin[0]) * dx + (pt[1] - origin[1]) * dy) / dd
                    if t >= -t_tol and t < best_t:
                        best_t = t
                continue

            t = _cross(wx, wy, ex, ey) / denom
            s = _cross(wx, wy, dx, dy) / denom
            if t >= -t_tol and -eps <= s <= 1 + eps and t < best_t:
                best_t = t

        if best_t == inf:
            return None
        best_t = max(best_t, 0.0)
        return (origin[0] + best_t * dx, origin[1] + best_t * dy)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _degenerate_contains(self, point: Point) -> bool:
        eps = Shape.EPSILON
        px, py = point
        p, q, best_len = self.a, self.b, -1.0
        for u, v in ((self.a, self.b), (self.b, self.c), (self.c, self.a)):
            length = hypot(v[0] - u[0], v[1] - u[1])
            if length > best_len:
                p, q, best_len = u, v, length
        if best_len <= eps:
            return hypot(px - p[0], py - p[1]) <= eps
        ex, ey = q[0] - p[0], q[1] - p[1]
        if abs(_cross(ex, ey, px - p[0], py - p[1])) / best_len > eps:
            return False
        t = ((px - p[0]) * ex + (py - p[1]) * ey) / (best_len * best_len)
        return -eps <= t <= 1 + eps

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"Triangle({self.a}, {self.b}, {self.c})"

    def __eq__(self, other):
        if not isinstance(other, Triangle):
            return False
        return self.a == other.a and self.b == other.b and self.c == other.c

    def __hash__(self):
        return hash((self.a, self.b, self.c)) 