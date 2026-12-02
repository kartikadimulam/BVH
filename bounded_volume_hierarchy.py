from __future__ import annotations

import random
from math import inf
from typing import List, Set, Tuple, Optional

from bvh import BVH, SplitMethod
from shape import Shape
from vector2d import Vector2D

Point = Tuple[float, float]


class _Node:

    def __init__(self, shape: Optional[Shape] = None,
                 left: Optional["_Node"] = None,
                 right: Optional["_Node"] = None):
        self.shape = shape
        self.left = left
        self.right = right
        self.parent: Optional["_Node"] = None
        if shape is not None:
            self.min_pt: Point = shape.get_min_surrounding_point()
            self.max_pt: Point = shape.get_max_surrounding_point()
            self.height = 0
        else:
            left.parent = self
            right.parent = self
            self.update()

    def is_leaf(self) -> bool:
        return self.shape is not None

    def update(self) -> None:
        l, r = self.left, self.right
        self.min_pt = (min(l.min_pt[0], r.min_pt[0]),
                       min(l.min_pt[1], r.min_pt[1]))
        self.max_pt = (max(l.max_pt[0], r.max_pt[0]),
                       max(l.max_pt[1], r.max_pt[1]))
        self.height = 1 + max(l.height, r.height)


def _perimeter(mn: Point, mx: Point) -> float:
    return 2 * ((mx[0] - mn[0]) + (mx[1] - mn[1]))


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def _vertices(shape: Shape):
    if hasattr(shape, "get_vertices"):
        return shape.get_vertices()
    if hasattr(shape, "vertices"):
        return shape.vertices
    return (shape.a, shape.b, shape.c)


class BoundedVolumeHierarchy(BVH):

    def __init__(self):
        self._split_method: SplitMethod = SplitMethod.SPLIT_MEDIAN
        self._root: Optional[_Node] = None

    def set_split_method(self, split_method: SplitMethod) -> None:
        self._split_method = split_method

    def build_bvh(self, shape_list: List[Shape]) -> None:
        if not shape_list:
            self._root = None
            return
        self._root = self._build(list(shape_list), 0)

    def _build(self, shapes: List[Shape], depth: int) -> _Node:
        if len(shapes) == 1:
            return _Node(shape=shapes[0])

        axis = depth % 2
        shapes.sort(key=lambda s: s.get_center()[axis])

        mid = len(shapes) // 2
        left = self._build(shapes[:mid], depth + 1)
        right = self._build(shapes[mid:], depth + 1)
        return _Node(left=left, right=right)

    def insert(self, shape: Shape) -> None:
        new_leaf = _Node(shape=shape)
        if self._root is None:
            self._root = new_leaf
            return
        if self._root.is_leaf():
            self._root = self._graft(self._root, new_leaf)
            return

        node = self._root
        while True:
            child = self._choose_child(node, new_leaf)
            if child.is_leaf():
                self._graft(child, new_leaf)
                break
            node = child
        self._fix_up(node)

    def _choose_child(self, node: _Node, new: _Node) -> _Node:
        l, r = node.left, node.right
        if l.is_leaf() != r.is_leaf():
            return l if l.is_leaf() else r
        el, er = self._expansion(l, new), self._expansion(r, new)
        if not Shape.is_close(el, er):
            return l if el < er else r
        if l.height != r.height:
            return l if l.height < r.height else r
        return random.choice((l, r))

    @staticmethod
    def _expansion(child: _Node, new: _Node) -> float:
        mn = (min(child.min_pt[0], new.min_pt[0]), min(child.min_pt[1], new.min_pt[1]))
        mx = (max(child.max_pt[0], new.max_pt[0]), max(child.max_pt[1], new.max_pt[1]))
        return _perimeter(mn, mx) - _perimeter(child.min_pt, child.max_pt)

    @staticmethod
    def _graft(old_leaf: _Node, new_leaf: _Node) -> _Node:
        parent = old_leaf.parent
        internal = _Node(left=old_leaf, right=new_leaf)
        internal.parent = parent
        if parent is not None:
            if parent.left is old_leaf:
                parent.left = internal
            else:
                parent.right = internal
        return internal

    def remove(self, shape: Shape) -> None:
        leaf = self._find_leaf(shape)
        if leaf is None:
            return
        parent = leaf.parent
        if parent is None:
            self._root = None
            return

        sibling = parent.right if parent.left is leaf else parent.left
        grand = parent.parent
        sibling.parent = grand
        if grand is None:
            self._root = sibling
        else:
            if grand.left is parent:
                grand.left = sibling
            else:
                grand.right = sibling
            self._fix_up(grand)

    def _find_leaf(self, shape: Shape) -> Optional[_Node]:
        if self._root is None:
            return None
        lo = shape.get_min_surrounding_point()
        hi = shape.get_max_surrounding_point()
        stack = [self._root]
        while stack:
            n = stack.pop()
            if not (self._box_contains(n, lo) and self._box_contains(n, hi)):
                continue
            if n.is_leaf():
                if n.shape == shape:
                    return n
            else:
                stack.append(n.left)
                stack.append(n.right)
        return None

    def _fix_up(self, node: Optional[_Node]) -> None:
        while node is not None:
            node.update()
            diff = node.left.height - node.right.height
            if diff > 1:
                self._rotate(node, node.left, node.right)
            elif diff < -1:
                self._rotate(node, node.right, node.left)
            node = node.parent

    @staticmethod
    def _rotate(n: _Node, heavy: _Node, light: _Node) -> None:
        a, b = heavy.left, heavy.right
        if b.height > a.height:
            a, b = b, a
        heavy.left, heavy.right = b, light
        b.parent = heavy
        light.parent = heavy
        heavy.update()

        n.left, n.right = a, heavy
        a.parent = n
        heavy.parent = n
        n.update()

    @staticmethod
    def _box_contains(n: _Node, p: Point) -> bool:
        return (Shape.is_close_or_greater(p[0], n.min_pt[0]) and
                Shape.is_close_or_greater(n.max_pt[0], p[0]) and
                Shape.is_close_or_greater(p[1], n.min_pt[1]) and
                Shape.is_close_or_greater(n.max_pt[1], p[1]))

    def find_collision(self, point: Point) -> Set[Shape]:
        result: Set[Shape] = set()
        if self._root is None:
            return result
        stack = [self._root]
        while stack:
            n = stack.pop()
            if not self._box_contains(n, point):
                continue
            if n.is_leaf():
                if n.shape.contains_point(point):
                    result.add(n.shape)
            else:
                stack.append(n.left)
                stack.append(n.right)
        return result

    @staticmethod
    def _ray_box_entry(origin: Point, d: Tuple[float, float],
                       mn: Point, mx: Point) -> Optional[float]:
        eps = Shape.EPSILON
        tmin, tmax = 0.0, inf
        for i in (0, 1):
            if d[i] == 0:
                if origin[i] < mn[i] - eps or origin[i] > mx[i] + eps:
                    return None
            else:
                t1 = (mn[i] - origin[i]) / d[i]
                t2 = (mx[i] - origin[i]) / d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax + eps:
                    return None
        return tmin

    def intersect_ray(self, origin: Point, direction: Vector2D) -> Optional[Shape]:
        if self._root is None:
            return None
        d = (direction.x, direction.y)
        dd = d[0] * d[0] + d[1] * d[1]
        if dd == 0:
            return None

        best_shape: Optional[Shape] = None
        best_t = inf

        def visit(n: _Node) -> None:
            nonlocal best_shape, best_t
            t = self._ray_box_entry(origin, d, n.min_pt, n.max_pt)
            if t is None or t > best_t + Shape.EPSILON:
                return
            if n.is_leaf():
                hit = n.shape.find_intersection(origin, direction)
                if hit is not None:
                    th = ((hit[0] - origin[0]) * d[0] + (hit[1] - origin[1]) * d[1]) / dd
                    if th < best_t:
                        best_t, best_shape = th, n.shape
                return
            tl = self._ray_box_entry(origin, d, n.left.min_pt, n.left.max_pt)
            tr = self._ray_box_entry(origin, d, n.right.min_pt, n.right.max_pt)
            first, second = (n.left, n.right)
            if tl is None or (tr is not None and tr < tl):
                first, second = n.right, n.left
            visit(first)
            visit(second)

        visit(self._root)
        return best_shape

    def __str__(self) -> str:
        lines: List[str] = []

        def walk(n: _Node, depth: int) -> None:
            pad = "\t" * depth
            if n.is_leaf():
                pts = " ".join(f"({_fmt(x)}, {_fmt(y)})" for x, y in _vertices(n.shape))
                lines.append(pad + pts)
            else:
                (x0, y0), (x1, y1) = n.min_pt, n.max_pt
                lines.append(f"{pad}[({_fmt(x0)}, {_fmt(y0)}), ({_fmt(x1)}, {_fmt(y1)})]")
                walk(n.left, depth + 1)
                walk(n.right, depth + 1)

        if self._root is not None:
            walk(self._root, 0)
        return "\n".join(lines)