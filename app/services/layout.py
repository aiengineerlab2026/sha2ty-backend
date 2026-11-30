"""Hierarchical spatial layout of a storage piece: the boards inside its carcass solved as constrained segments on the
front plane, and the compartment tree they bound.

  boards        dividers (vertical) and shelves (horizontal), each from its observed front rectangle. A board ends where
                it is supported: a divider on the shelf or base under it and at the shelf or top over it; a shelf at the
                divider or side beside it AT ITS OWN HEIGHT (never a wall that only exists elsewhere). A shelf crossing a
                divider is cut at it, unless the divider's observed end is there (then the divider stops on the shelf).
                An end hidden behind a front reaches the next support, marked inferred; an end in open air reaches it
                too, marked extended (a board is never left floating).
  solve         least squares per axis: every board as close to what was observed as its joints allow (a joint is a
                hard constraint, an alignment the photo nearly shows a soft one). No grid: the spacing is what was seen.
  compartments  recursive: a box is split by the boards crossing it fully (vertical first: sections), down to leaves.
                Each has a stable id, its parent, bounds and local frame, the board on each side (visible or inferred),
                its children and its contents. Logical only: compartments produce no meshes.

Coordinates: metres on the front plane (x across, y up); depth (z) is the carcass interior's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

HARD = 1e3  # weight of a joint in the least squares (an observation weighs 1)
ALIGN = 4.0  # two boards the photo shows almost aligned
END_WEIGHT = 0.01  # an observed end: only where no joint fixes it
EPS = 0.004  # a board this close to a box's edge reaches it


@dataclass
class Board:
    id: str
    orient: str  # "v": a divider or side (pos = x, a..b = y), "h": a shelf, base or top (pos = y, a..b = x)
    pos: float
    a: float
    b: float
    t: float
    obs: tuple[float, float, float]
    spec: dict[str, Any] | None = None
    wall: bool = False
    part: str | None = None  # the physical part id (a wall's carcass board)
    ends: dict[str, dict[str, Any] | None] = field(default_factory=lambda: {"a": None, "b": None})
    split_from: str | None = None
    evidence: str = "visible"

    @property
    def lo(self) -> float:
        return self.pos - self.t / 2

    @property
    def hi(self) -> float:
        return self.pos + self.t / 2

    def covers(self, value: float, tol: float = 0.0) -> bool:
        return self.a - tol <= value <= self.b + tol

    def record(self) -> dict[str, Any]:
        return {"id": self.id, "orient": self.orient, "pos": round(self.pos, 4), "from": round(self.a, 4), "to": round(self.b, 4),
                "observed": [round(v, 4) for v in self.obs], "ends": self.ends, "splitFrom": self.split_from, "evidence": self.evidence,
                **({"part": self.part} if self.part else {})}


def _tol(span: float, share: float, lo: float, hi: float) -> float:
    return float(np.clip(share * span, lo, hi))


def _occluded(board: Board, end: str, occluders: list[list[float]], tol: float) -> str | None:
    """The front hiding this end of the board (an edge of it at the end, covering what lies beyond), else None."""
    e = board.a if end == "a" else board.b
    for occ in occluders:
        x0, y0, x1, y1, oid = occ[:5]
        if board.orient == "h":
            across, near, beyond = y0 <= board.pos <= y1, (abs(e - x0) <= tol if end == "b" else abs(e - x1) <= tol), (x1 > e if end == "b" else x0 < e)
        else:
            across, near, beyond = x0 <= board.pos <= x1, (abs(e - y0) <= tol if end == "b" else abs(e - y1) <= tol), (y1 > e if end == "b" else y0 < e)
        if across and near and beyond:
            return str(oid)
    return None


def _attached(board: Board, other: Board) -> bool:
    return any(e and e.get("to") == other.id for e in board.ends.values())


def _lines(boards: list[Board], occluders: list[list[Any]], tol_x: float, W: float) -> list[dict[str, Any]]:
    """Vertical lines where the layout says a board must stand: shelf ends with no support in reach, and the edges of
    drawer fronts beside them (an inset drawer's side is its compartment's). Each line: its x (the board's centre), the
    y range of what ends there, and how many boards / fronts say so."""
    t = next((b.t for b in boards), 0.018)
    verticals = [b for b in boards if b.orient == "v"]
    entries: list[tuple[float, float, float, str]] = []  # (line x, y0, y1, what)
    for h in (b for b in boards if b.orient == "h" and not b.wall):
        for end, e, sign in (("a", h.a, -1), ("b", h.b, 1)):
            if any(v.covers(h.pos, tol_x) and abs((v.hi if sign < 0 else v.lo) - e) <= tol_x for v in verticals):
                continue
            entries.append((e + sign * t / 2, h.pos, h.pos, "board"))
    for x0, y0, x1, y1, _oid, kind in occluders:
        if kind in ("drawer_front", "fixed_panel"):
            entries += [(x0 - t / 2, y0, y1, "front"), (x1 + t / 2, y0, y1, "front")]
    entries.sort()
    lines, group = [], []
    for e in [*entries, None]:
        if e is not None and (not group or e[0] - group[-1][0] <= 0.012 * W):
            group.append(e)
            continue
        boards_n = sum(1 for g in group if g[3] == "board")
        if boards_n >= 2 or (boards_n >= 1 and len(group) >= 2):
            lines.append({"x": float(np.mean([g[0] for g in group])), "y0": min(g[1] for g in group), "y1": max(g[2] for g in group),
                          "boards": boards_n, "fronts": len(group) - boards_n})
        group = [e] if e is not None else []
    return lines


def _implied(boards: list[Board], occluders: list[list[Any]], tol_x: float, tol_y: float, W: float, notes: list[str]) -> list[dict[str, Any]]:
    """A divider the reading puts through drawer fronts (impossible) moves to the line its neighbours end on; a line
    many boards end on with no divider there gets one, inferred. Returns what was done (relocated / inferred)."""
    done: list[dict[str, Any]] = []
    lines = _lines(boards, occluders, tol_x, W)
    for v in [b for b in boards if b.orient == "v" and not b.wall]:
        through = [o for o in occluders if o[5] == "drawer_front" and o[0] + tol_x / 2 < v.pos < o[2] - tol_x / 2 and min(o[3], v.b) - max(o[1], v.a) > 0.5 * (o[3] - o[1])]
        if not through:
            continue
        near = [ln for ln in lines if abs(ln["x"] - v.pos) <= 0.3 * W and min(ln["y1"], v.b) - max(ln["y0"], v.a) >= -tol_y]
        if not near:
            continue
        ln = min(near, key=lambda ln: abs(ln["x"] - v.pos))
        lines.remove(ln)
        done.append({"type": "relocated", "board": v.id, "from": round(v.pos, 4), "to": round(ln["x"], 4), "through": [o[4] for o in through]})
        notes.append(f"{(v.spec or {}).get('name') or v.id}: the photo reading put it through {', '.join(o[4] for o in through)}; "
                     f"moved {abs(ln['x'] - v.pos) * 100:.0f} cm to where its neighbouring boards end.")
        v.pos, v.obs = ln["x"], (ln["x"], v.obs[1], v.obs[2])
    t = next((b.t for b in boards), 0.018)
    for i, ln in enumerate(lines):
        if ln["boards"] < 2 or any(abs(b.pos - ln["x"]) <= tol_x and b.covers((ln["y0"] + ln["y1"]) / 2, tol_y) for b in boards if b.orient == "v"):
            continue
        bid = f"divider_inferred_{i + 1}"
        boards.append(Board(bid, "v", ln["x"], ln["y0"] - tol_y, ln["y1"] + tol_y, t, (ln["x"], ln["y0"] - tol_y, ln["y1"] + tol_y),
                            {"id": bid, "name": "Divider (inferred)", "kind": "divider", "visibility": "inferred"}, evidence="inferred"))
        done.append({"type": "inferred", "board": bid, "x": round(ln["x"], 4), "evidence": f"{ln['boards']} board end(s), {ln['fronts']} front edge(s)"})
        notes.append(f"A divider inferred at {ln['x']:+.2f} m: {ln['boards']} shelves end there with nothing else to rest on.")
    return done


def _cross_pass(boards: list[Board], tol_x: float, tol_y: float) -> bool:
    """Shelves crossing dividers: the divider stops on the shelf where its observed end is, else the shelf is cut."""
    changed = False
    for h in [b for b in boards if b.orient == "h" and not b.wall]:
        for v in [b for b in boards if b.orient == "v" and not b.wall]:
            if not (h.a + tol_x < v.pos < h.b - tol_x and v.a - tol_y <= h.pos <= v.b + tol_y) or _attached(v, h) or _attached(h, v):
                continue
            if v.a - tol_y <= h.pos <= v.a + tol_y and abs(v.a - h.pos) <= abs(v.b - h.pos):
                v.a, v.ends["a"] = h.hi, {"to": h.id, "how": "snapped"}
            elif v.b - tol_y <= h.pos <= v.b + tol_y:
                v.b, v.ends["b"] = h.lo, {"to": h.id, "how": "snapped"}
            elif v.a < h.pos < v.b:
                n = sum(1 for b in boards if b.split_from == (h.split_from or h.id)) + 2
                right = Board(f"{h.split_from or h.id}__{n}", "h", h.pos, v.hi, h.b, h.t, h.obs, h.spec, split_from=h.split_from or h.id, evidence=h.evidence)
                right.ends = {"a": {"to": v.id, "how": "split"}, "b": h.ends["b"]}
                h.b, h.ends["b"] = v.lo, {"to": v.id, "how": "split"}
                boards.append(right)
            else:
                continue
            changed = True
    return changed


def _end_pass(boards: list[Board], occluders, tol_x: float, tol_y: float) -> None:
    """Each end of each board at its nearest support (see the module comment)."""
    for bd in [b for b in boards if not b.wall]:
        tol_along, tol_cross = (tol_x, tol_y) if bd.orient == "h" else (tol_y, tol_x)
        others = [o for o in boards if o.orient != bd.orient and o is not bd and o.covers(bd.pos, tol_cross) and not _attached(o, bd)]
        named = {x for x in (bd.spec or {}).get("endsAt") or [] if x}
        for end in ("a", "b"):
            if (bd.ends[end] or {}).get("how") == "split":
                continue
            e = bd.a if end == "a" else bd.b
            if end == "a":
                cands = [(o.hi, o) for o in others if o.hi <= e + tol_along]
                face, sup = max(cands, key=lambda f: f[0], default=(None, None))
            else:
                cands = [(o.lo, o) for o in others if o.lo >= e - tol_along]
                face, sup = min(cands, key=lambda f: f[0], default=(None, None))
            # the board the reading says this end meets, when it is close enough to be the one the photo shows
            said = [f for f in cands if named & {f[1].id, f[1].part, (f[1].spec or {}).get("id")} and abs(f[0] - e) <= 3 * tol_along]
            if said:
                face, sup = min(said, key=lambda f: abs(f[0] - e))
            if sup is None:
                continue
            hidden = _occluded(bd, end, occluders, tol_along)
            how = "snapped" if abs(face - e) <= tol_along else "named" if said else "occluded" if hidden else "extended"
            bd.ends[end] = {"to": sup.id, "how": how, **({"behind": hidden} if how == "occluded" else {}), "moved": round(face - e, 4)}
            if end == "a":
                bd.a = face
            else:
                bd.b = face


def _least_squares(boards: list[Board], W: float, H: float) -> list[dict[str, Any]]:
    """Every board as close to its observation as its joints allow; alignments the photo nearly shows kept. Returns the
    soft alignments applied (the joints are the boards' `ends`)."""
    by = {b.id: b for b in boards}
    aligned: list[dict[str, Any]] = []
    for axis in ("x", "y"):
        # variables: the cross position of the boards running across this axis, the ends of the boards along it
        var: dict[tuple[str, str], int] = {}
        for b in boards:
            if b.wall:
                continue
            if (axis == "x") == (b.orient == "v"):
                var[(b.id, "pos")] = len(var)
            else:
                var[(b.id, "a")], var[(b.id, "b")] = len(var), len(var) + 1
        if not var:
            continue
        rows, rhs = [], []

        def row(terms: dict[int, float], value: float, w: float) -> None:
            r = np.zeros(len(var))
            for i, c in terms.items():
                r[i] += c
            rows.append(r * w)
            rhs.append(value * w)

        def term(bid: str, what: str) -> tuple[dict[int, float], float]:
            """A board's coordinate as (variables, constant): a wall is a constant."""
            b = by[bid]
            if (bid, what) in var:
                return {var[(bid, what)]: 1.0}, 0.0
            return {}, {"pos": b.pos, "a": b.a, "b": b.b}[what]

        for b in boards:
            if b.wall:
                continue
            if (b.id, "pos") in var:
                row({var[(b.id, "pos")]: 1.0}, b.obs[0], 1.0)
                continue
            for end, idx in (("a", 1), ("b", 2)):
                row({var[(b.id, end)]: 1.0}, b.obs[idx], END_WEIGHT)
                joint = b.ends[end]
                if joint and joint.get("to") in by:
                    s = by[joint["to"]]
                    terms, const = term(s.id, "pos")
                    offset = s.t / 2 if end == "a" else -s.t / 2
                    t = dict(terms)
                    t = {k: -v for k, v in t.items()}
                    t[var[(b.id, end)]] = t.get(var[(b.id, end)], 0) + 1.0
                    row(t, const + offset, HARD)
        # alignments: two boards across this axis at almost one position, side by side (not overlapping)
        cross = [b for b in boards if not b.wall and (b.id, "pos") in var]
        tol = 0.012 * (H if axis == "y" else W)
        for i, p in enumerate(cross):
            for q in cross[i + 1:]:
                if abs(p.pos - q.pos) <= tol and (p.b <= q.a + EPS or q.b <= p.a + EPS):
                    row({var[(p.id, "pos")]: 1.0, var[(q.id, "pos")]: -1.0}, 0.0, ALIGN)
                    aligned.append({"type": "aligned", "a": p.id, "b": q.id, "axis": axis})
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        for (bid, what), i in var.items():
            setattr(by[bid], what, float(sol[i]))
    return aligned


def solve(observed: list[dict[str, Any]], interior: tuple[float, float, float, float], walls: dict[str, str], occluders: list[list[Any]],
          W: float, H: float, thickness: float) -> dict[str, Any]:
    """The boards inside the carcass, solved. `observed`: [{id, orient, rect: [x0, y0, x1, y1] metres, spec}],
    `interior`: (x0, y0, x1, y1) between the carcass boards' inner faces, `walls`: role → part id (left, right, base,
    top), `occluders`: [[x0, y0, x1, y1, id]] the fronts that hide what lies behind them.
    Returns {"boards": [Board], "relations": [...], "notes": [...]}."""
    x0, y0, x1, y1 = interior
    t = thickness
    boards = [
        Board("wall_left", "v", x0 - t / 2, y0, y1, t, (x0 - t / 2, y0, y1), wall=True, part=walls.get("left")),
        Board("wall_right", "v", x1 + t / 2, y0, y1, t, (x1 + t / 2, y0, y1), wall=True, part=walls.get("right")),
        Board("wall_base", "h", y0 - t / 2, x0, x1, t, (y0 - t / 2, x0, x1), wall=True, part=walls.get("base")),
        Board("wall_top", "h", y1 + t / 2, x0, x1, t, (y1 + t / 2, x0, x1), wall=True, part=walls.get("top")),
    ]
    notes: list[str] = []
    for o in observed:
        rx0, ry0, rx1, ry1 = o["rect"]
        spec = o.get("spec") or {}
        evidence = "inferred" if spec.get("visibility") in ("inferred", "hidden") else "visible"
        if o["orient"] == "v":
            pos = float(np.clip((max(rx0, x0) + min(rx1, x1)) / 2, x0 + t / 2, x1 - t / 2))
            a, b = float(np.clip(ry0, y0, y1)), float(np.clip(ry1, y0, y1))
        else:
            pos = float(np.clip((ry0 + ry1) / 2, y0 + t / 2, y1 - t / 2))
            a, b = float(np.clip(rx0, x0, x1)), float(np.clip(rx1, x0, x1))
        if b - a < 2 * t:
            notes.append(f"{spec.get('name') or o['id']}: too short to place ({(b - a) * 100:.0f} cm).")
            continue
        boards.append(Board(o["id"], o["orient"], pos, a, b, t, (pos, a, b), spec, evidence=evidence))
    tol_x, tol_y = _tol(W, 0.03, 0.025, 0.08), _tol(H, 0.04, 0.03, 0.10)
    occluders = [[*o[:5], o[5] if len(o) > 5 else None] for o in occluders]
    repaired = _implied(boards, occluders, tol_x, tol_y, W, notes)
    for _ in range(3):
        crossed = _cross_pass(boards, tol_x, tol_y)
        _end_pass(boards, occluders, tol_x, tol_y)
        if not crossed:
            break
    aligned = _least_squares(boards, W, H)
    relations: list[dict[str, Any]] = []
    for b in boards:
        if b.wall:
            continue
        b.a, b.b = min(b.a, b.b), max(b.a, b.b)
        for end, e in b.ends.items():
            if not e:
                notes.append(f"{(b.spec or {}).get('name') or b.id}: one end has no support in reach.")
                continue
            relations.append({"type": "terminates_at", "board": b.id, "end": {"a": "start", "b": "end"}[end], "at": e["to"], "how": e["how"]})
            if e["how"] in ("occluded", "extended"):
                b.evidence = "partial" if b.evidence == "visible" else b.evidence
    return {"boards": boards, "relations": relations + aligned, "notes": notes, "repaired": repaired, "tolerance": {"x": round(tol_x, 4), "y": round(tol_y, 4)}}


# ---- the compartment tree ----


def compartments(boards: list[Board], interior: tuple[float, float, float, float], depth: tuple[float, float],
                 back: str | None = None) -> list[dict[str, Any]]:
    """The compartment tree (root first), see the module comment. Ids are stable for one layout: the path of splits."""
    inner = [b for b in boards if not b.wall]
    by = {b.id: b for b in boards}
    z0, z1 = depth
    out: list[dict[str, Any]] = []

    def ref(bid: str) -> dict[str, Any]:
        b = by[bid]
        evidence = "inferred" if b.wall and not b.part else b.evidence
        return {"board": b.part or b.id, "evidence": evidence}

    def rec(box: tuple[float, float, float, float], sides: dict[str, str], parent: str | None, path: str, level: int) -> str:
        bx0, by0, bx1, by1 = box
        vs = sorted((v for v in inner if v.orient == "v" and bx0 + EPS < v.pos < bx1 - EPS and v.a <= by0 + EPS and v.b >= by1 - EPS), key=lambda v: v.pos)
        hs = sorted((h for h in inner if h.orient == "h" and by0 + EPS < h.pos < by1 - EPS and h.a <= bx0 + EPS and h.b >= bx1 - EPS), key=lambda h: -h.pos)
        cid = path
        node: dict[str, Any] = {
            "id": cid, "parent": parent, "level": level,
            "bounds": {"lo": [round(bx0, 4), round(by0, 4), round(z0, 4)], "hi": [round(bx1, 4), round(by1, 4), round(z1, 4)]},
            "local": {"origin": [round(bx0, 4), round(by0, 4), round(z0, 4)], "size": [round(bx1 - bx0, 4), round(by1 - by0, 4), round(z1 - z0, 4)], "axes": "model"},
            "boundaries": {k: ref(v) for k, v in sides.items()} | {"back": {"board": back, "evidence": "visible" if back else "inferred"}},
            "children": [], "contents": [],
            "partial": [b.id for b in inner if (b.orient == "v" and bx0 < b.pos < bx1 and min(b.b, by1) - max(b.a, by0) > EPS)
                        or (b.orient == "h" and by0 < b.pos < by1 and min(b.b, bx1) - max(b.a, bx0) > EPS)],
        }
        out.append(node)
        if vs:
            node["split"], cuts = "vertical", vs
        elif hs:
            node["split"], cuts = "horizontal", hs
        else:
            node["split"], cuts = None, []
        node["partial"] = [p for p in node["partial"] if p not in {c.id for c in cuts}]
        if cuts:
            edges: list[tuple[float, float, str, str]] = []  # (from, to, side before, side after)
            if node["split"] == "vertical":
                start, start_side = bx0, sides["left"]
                for i, v in enumerate([*cuts, None]):
                    end, end_side = (v.lo, v.id) if v else (bx1, sides["right"])
                    edges.append((start, end, start_side, end_side))
                    if v:
                        start, start_side = v.hi, v.id
                for i, (s, e, ls, rs) in enumerate(edges):
                    node["children"].append(rec((s, by0, e, by1), {**sides, "left": ls, "right": rs}, cid, f"{cid}.{i + 1}", level + 1))
            else:
                start, start_side = by1, sides["top"]
                for v in [*cuts, None]:
                    end, end_side = (v.hi, v.id) if v else (by0, sides["base"])
                    edges.append((end, start, end_side, start_side))
                    if v:
                        start, start_side = v.lo, v.id
                for i, (s, e, bs, ts) in enumerate(edges):  # top to bottom
                    node["children"].append(rec((bx0, s, bx1, e), {**sides, "base": bs, "top": ts}, cid, f"{cid}.{i + 1}", level + 1))
        return cid

    x0, y0, x1, y1 = interior
    rec((x0, y0, x1, y1), {"left": "wall_left", "right": "wall_right", "base": "wall_base", "top": "wall_top"}, None, "c", 0)
    by_id = {c["id"]: c for c in out}
    root = out[0]
    for cid in root["children"] if root["split"] == "vertical" else []:
        by_id[cid]["section"] = True
    if root["split"] != "vertical":
        root["section"] = True
    for c in out:
        bnd = c["boundaries"]
        c["confidence"] = round(1.0 if all(bnd[k]["evidence"] == "visible" for k in ("left", "right", "base", "top")) else
                                0.7 if all(bnd[k]["evidence"] != "inferred" for k in ("left", "right", "base", "top")) else 0.5, 2)
    return out


def leaves(tree: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c for c in tree if not c["children"]]


def leaf_at(tree: list[dict[str, Any]], x: float, y: float) -> dict[str, Any] | None:
    """The leaf compartment containing the point on the front plane (the nearest one when it lies on a board)."""
    best, dist = None, float("inf")
    for c in leaves(tree):
        (x0, y0, _), (x1, y1, _) = c["bounds"]["lo"], c["bounds"]["hi"]
        d = max(x0 - x, 0, x - x1) + max(y0 - y, 0, y - y1)
        if d < dist:
            best, dist = c, d
    return best


def classify(tree: list[dict[str, Any]], kinds: dict[str, str], covered: dict[str, list[str]]) -> None:
    """Each compartment's function from what it contains (`kinds`: part id → kind), and whether a front closes it
    (`covered`: compartment id → front ids). A parent's kind is "mixed" unless all its leaves agree."""
    for c in reversed(tree):
        if c["children"]:
            kids = {k["kind"] for k in tree if k["id"] in c["children"]}
            c["kind"] = kids.pop() if len(kids) == 1 else "mixed"
        else:
            ks = {kinds.get(p) for p in c["contents"]}
            c["kind"] = "hanging" if "hanging_rail" in ks else "drawers" if "drawer_front" in ks else "shelf"
        fronts = covered.get(c["id"]) or []
        c["boundaries"]["front"] = {"by": fronts, "open": not fronts}
