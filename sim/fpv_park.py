"""The FPV freestyle park: the toughest place we have. One fixed place (no seed changes it), so drawn paths stay valid.

The user (2026-12-08): "make a world as FPV only ... make it the toughest". Things FPV pilots fly at real spots. Take-
off at (0, -45), facing north; x is east, y north, in m. Roughly where each thing stands:

  north-west   crane (-58, 45): a lattice mast to dive through, a jib 18 m up, its hook on 13 m of cable
               shrinking arches (-25..0, 55): six, from 2.0 m wide down to 0.9 m
               bando (-40, 22): an abandoned building, 4 storeys: windows, narrow doors, a stairwell shaft, holes to
               dive through floors, an open face, a broken wall; a zip line runs off its roof to (-12, -2)
               grove (-78..-70, 18..26): tall trees, 1.1-1.4 m between trunks
  north        bridge (-30..10, 44): pillars and beams to fly under, railings on top
               scaffold (-4..3, 20..27): a tower 3 x 3 cells by 5 storeys, planks blocking some ways; guy wires
               chimney (14, 40): 20 m tall, dive in at the top, out at its foot
               the alley (4..26, 54..65): 1.2 m between two buildings, AC units, fire escapes, washing lines
  north-east   container yard (22..53, 16..28): stacks 1-3 high, 1.2-2 m gaps, bridges across rows
               hollow containers (57..63, 10..28): open ends to fly through, one on end
               warehouse (28..58, 36..54): roll-up doors, racks with 1.4 m aisles, trusses, hanging chains, skylights
               skeleton (62..74, 40..52): an unfinished building, 6 storeys, a forest of props, rebar on top
  middle       power line (y = 6, x -60..60): 3 sagging cables 8-9 m up on wooden poles
               dive gates (-28, -8): level gates 9 m and 4.5 m up
               hanging gates (-16..-4, -12): three gates on cables from a gantry
               pipe rack (2..20, -7): three levels of pipes to thread
               light towers (-22, 0) and (30, 0)
  south-west   keyhole walls (-50, -24): two walls with small holes, none in line
               water tower (-64, -6): a tank on legs, crossed bracing wires on every face
               car park (-73..-57, -52..-32): 3 low levels, beams, ramp wells
               over-under hurdles (-45..-10, -40)
  south        gate tunnel (-20..-6, -28..-17): 14 gates, a 90-degree turn
               slacklines (-2..10, -20..-14): cables 1.2, 2.0 and 2.8 m up
               ladders (12, -30) and (18, -27): 4 and 3 openings stacked
               spiral (25, -15): 12 gates climbing a mast to 13 m
  south-east   culvert (36..52, -26..-18): a 1.4 m square drain pipe with a bend
               hoops (30..36, -50..-34): 0.9 m, on poles, 1.2-6 m up
               pole forest (42..54, -42..-31): poles 2.2 m apart, flags
               billboard (60, -42)
               the squeeze (64..68, -22..-2): 1.0 m between walls, then a dog-leg, beams across the top

Everything is boxes lined up with the axes (World3D.frames), with what each is made of for the viewer (looks), and
cables (World3D.wires) and tree trunks (World3D.trees). Sizes are typical (a shipping container 6.06 x 2.44 x 2.59 m,
scaffold cells 2.4 m), not measured anywhere. Nothing here was flown to see if it can be: the user asked for the map.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world3d import World3D

TUBE = 0.06                     # m: gate tubes
SCAFF = 0.05                    # m: scaffold tubes
CONTAINER = (6.06, 2.44, 2.59)  # m: a 20 ft shipping container, long x wide x high
BOX_LOOKS = ("red_box", "blue_box", "green_box", "orange_box", "white_box", "rust")


@dataclass
class Place:
    world: World3D
    start: np.ndarray
    heading: float


class Park:
    """Boxes and what they are made of."""

    def __init__(self):
        self.rows, self.looks = [], []
        self.tags, self.now = [], ""       # which structure each box belongs to (part): the trajectory editor's things

    def part(self, name: str) -> "Park":
        """The boxes added from now on belong to this structure."""
        self.now = name
        return self

    def landmarks(self) -> list:
        """(name, (x0, y0, z0, x1, y1, z1)): each named structure's bounding box."""
        out = {}
        for r, t in zip(self.rows, self.tags):
            if t:
                b = out.setdefault(t, list(r))
                b[:3] = np.minimum(b[:3], r[:3])
                b[3:] = np.maximum(b[3:], r[3:])
        return [(k, tuple(float(x) for x in v)) for k, v in out.items()]

    def box(self, x0, y0, z0, x1, y1, z1, look):
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        if z1 < z0:
            z0, z1 = z1, z0
        if x1 - x0 > 1e-6 and y1 - y0 > 1e-6 and z1 - z0 > 1e-6:
            self.rows.append([x0, y0, z0, x1, y1, z1])
            self.looks.append(look)
            self.tags.append(self.now)

    def wall(self, along_x, at, a0, a1, z0, z1, thick, holes=(), look="concrete"):
        """A wall from a0 to a1 (along x if along_x, else along y), centred on at (y or x), from z0 to z1, with
        rectangular holes (h0, h1, hz0, hz1): cut into solid boxes round the holes."""
        cuts = sorted({a0, a1, *[min(max(h[0], a0), a1) for h in holes], *[min(max(h[1], a0), a1) for h in holes]})
        for u0, u1 in zip(cuts[:-1], cuts[1:]):
            mid = (u0 + u1) / 2
            for s0, s1 in _minus([(z0, z1)], [(h[2], h[3]) for h in holes if h[0] < mid < h[1]]):
                if along_x:
                    self.box(u0, at - thick / 2, s0, u1, at + thick / 2, s1, look)
                else:
                    self.box(at - thick / 2, u0, s0, at + thick / 2, u1, s1, look)

    def gate(self, x, y, along_x, width, z0, z1, t=TUBE, look="tube", legs=True):
        """A gate flown through along x (along_x) or y: legs from the ground (or only beside the opening, for one
        hung from something), a tube over the opening and one under it."""
        h = width / 2

        def put(a0, a1, b0, b1):
            if along_x:
                self.box(x - t / 2, y + a0, b0, x + t / 2, y + a1, b1, look)
            else:
                self.box(x + a0, y - t / 2, b0, x + a1, y + t / 2, b1, look)

        lz = 0.0 if legs else max(z0 - t, 0.0)
        put(-h - t, -h, lz, z1 + t)
        put(h, h + t, lz, z1 + t)
        put(-h, h, z1, z1 + t)
        if z0 > t:
            put(-h, h, z0 - t, z0)

    def ring(self, x, y, z, size, t=TUBE, look="tube"):
        """A level gate, to dive through: a square of tubes, size inside."""
        h = size / 2
        self.box(x - h - t, y - h - t, z - t / 2, x + h + t, y - h, z + t / 2, look)
        self.box(x - h - t, y + h, z - t / 2, x + h + t, y + h + t, z + t / 2, look)
        self.box(x - h - t, y - h, z - t / 2, x - h, y + h, z + t / 2, look)
        self.box(x + h, y - h, z - t / 2, x + h + t, y + h, z + t / 2, look)

    def slab(self, x0, y0, x1, y1, z0, z1, holes=(), look="concrete"):
        """A level slab with rectangular holes (hx0, hy0, hx1, hy1)."""
        cuts = sorted({x0, x1, *[min(max(h[0], x0), x1) for h in holes], *[min(max(h[2], x0), x1) for h in holes]})
        for u0, u1 in zip(cuts[:-1], cuts[1:]):
            mid = (u0 + u1) / 2
            for s0, s1 in _minus([(y0, y1)], [(h[1], h[3]) for h in holes if h[0] < mid < h[2]]):
                self.box(u0, s0, z0, u1, s1, z1, look)


def _minus(spans, holes):
    """Intervals left of spans once the holes are taken out."""
    out = list(spans)
    for h0, h1 in holes:
        nxt = []
        for s0, s1 in out:
            if h1 <= s0 or h0 >= s1:
                nxt.append((s0, s1))
                continue
            if h0 > s0:
                nxt.append((s0, h0))
            if h1 < s1:
                nxt.append((h1, s1))
        out = nxt
    return out


# ---------------------------------------------------------------------------------------------------- structures
def bando(p: Park, cx, cy):
    """An abandoned building, 18 x 12 m, 4 storeys of 3 m: a concrete shell with columns, windows, narrow doors, a
    stairwell shaft through every floor and the roof, a hole to dive through each floor, the east face open on the
    two lowest storeys, a broken wall on the third."""
    W, D, H, n, s = 18.0, 12.0, 3.0, 4, 0.25
    x0, x1, y0, y1 = cx - W / 2, cx + W / 2, cy - D / 2, cy + D / 2
    for gx in (x0, cx - 3, cx + 3, x1):                      # columns, every 6 m
        for gy in (y0, cy, y1):
            p.box(gx - 0.2, gy - 0.2, 0.0, gx + 0.2, gy + 0.2, n * H, "dark_concrete")
    stair = (cx - 7.6, cy + 1.6, cx - 5.0, cy + 4.8)          # the stairwell shaft, through every floor and the roof
    dives = [(cx + 3.6, cy - 4.0, cx + 5.6, cy - 2.0), (cx - 2.0, cy - 4.6, cx + 0.2, cy - 2.4),
             (cx + 4.6, cy + 1.4, cx + 6.8, cy + 3.6), (cx - 1.3, cy - 1.3, cx + 1.3, cy + 1.3)]
    for k in range(1, n + 1):                                # floors 1-3 and the roof
        p.slab(x0 - 0.2, y0 - 0.2, x1 + 0.2, y1 + 0.2, k * H - s, k * H, [stair, dives[k - 1]])
    for k in range(n):                                       # the walls of each storey
        z0, z1 = k * H, (k + 1) * H - s
        win = [(a, a + 1.4, z0 + 1.0, z0 + 2.2) for a in np.arange(-7.5, 7.6, 3.0)]
        south = [(cx + a, cx + b, za, zb) for a, b, za, zb in win]
        if k == 0:
            south = [(cx - 7.5, cx - 6.5, z0, z0 + 2.2), (cx - 1.5, cx + 1.5, z0, z0 + 2.6),  # a door, a garage
                     (cx + 4.5, cx + 5.9, z0 + 1.0, z0 + 2.2)]
        p.wall(True, y0, x0, x1, z0, z1, s, south)
        north = [(cx + a, cx + b, za, zb) for a, b, za, zb in win[1::2]]
        if k == 2:
            north.append((cx - 2.0, cx + 2.0, z0 + 0.4, z0 + 2.4))                   # the broken wall
        p.wall(True, y1, x0, x1, z0, z1, s, north)
        west = [(cy - 4.0, cy - 2.8, z0 + 1.0, z0 + 2.2), (cy + 2.0, cy + 3.2, z0 + 1.0, z0 + 2.2)]
        p.wall(False, x0, y0, y1, z0, z1, s, west)
        if k >= 2:                                           # the east face: open below, big openings above
            p.wall(False, x1, y0, y1, z0, z1, s, [(cy - 4.5, cy - 1.5, z0 + 0.8, z0 + 2.5),
                                                   (cy + 1.0, cy + 4.0, z0 + 0.8, z0 + 2.5)])
        door = cy + (-3.5, 2.5, -1.0, 3.5)[k]                   # inside: a wall across, with a narrow door (0.9 m)
        p.wall(False, cx, y0, y1, z0, z1, 0.15, [(door, door + 0.9, z0, z0 + 2.1)])
        d2 = cx + (5.0, 1.5, 6.0, 2.0)[k]
        p.wall(True, cy, cx, x1, z0, z1, 0.15, [(d2, d2 + 0.9, z0, z0 + 2.1)])


def scaffold(p: Park, x0, y0, nx=3, ny=3, nz=5, c=2.4):
    """A scaffold tower: posts and rails every 2.4 m, planks on some cells (they block the way up and down) and half-
    height rails across some faces (they halve the opening)."""
    t = SCAFF / 2
    X, Y, Z = x0 + c * np.arange(nx + 1), y0 + c * np.arange(ny + 1), c * np.arange(1, nz + 1)
    top = Z[-1] + 1.0                                        # the posts stand a metre over the top deck
    for x in X:
        for y in Y:
            p.box(x - t, y - t, 0.0, x + t, y + t, top, "steel")
    for z in Z:
        for y in Y:
            p.box(X[0], y - t, z - t, X[-1], y + t, z + t, "steel")
        for x in X:
            p.box(x - t, Y[0], z - t, x + t, Y[-1], z + t, "steel")
    for i, j, k in [(0, 0, 0), (1, 1, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 2, 2), (1, 2, 3), (0, 1, 3),
                    (2, 1, 4), (1, 1, 4)]:                    # planks: the deck of one cell
        p.box(X[i] + t, Y[j] + t, Z[k] + t, X[i + 1] - t, Y[j + 1] - t, Z[k] + t + 0.05, "wood")
    for x_side, j, k in [(0, 1, 0), (nx, 0, 1), (0, 2, 2), (nx, 1, 3), (0, 0, 4)]:   # half-height rails, west/east
        z = (Z[k - 1] if k else 0.0) + c / 2
        p.box(X[x_side] - t, Y[j], z - t, X[x_side] + t, Y[j + 1], z + t, "steel")
    for i, y_side, k in [(1, 0, 0), (0, ny, 1), (2, 0, 2), (1, ny, 3), (2, ny, 4)]:  # south/north
        z = (Z[k - 1] if k else 0.0) + c / 2
        p.box(X[i], Y[y_side] - t, z - t, X[i + 1], Y[y_side] + t, z + t, "steel")


def containers(p: Park, x0, y0):
    """A container yard: 3 rows of stacks along x, 1.2-2 m gaps between stacks and between rows, stacks 1-3 high,
    and containers lying across rows as bridges to fly under."""
    L, Wd, Hc = CONTAINER
    rows = [(y0, [1, 3, 2, 1], [1.4, 1.2, 2.0]), (y0 + Wd + 1.3, [2, 1, 3, 2], [1.6, 2.0, 1.2]),
            (y0 + 2 * (Wd + 1.3), [3, 2, 1, 3], [1.2, 1.5, 1.8])]
    k = 0
    tops = {}
    for r, (y, heights, gaps) in enumerate(rows):
        x = x0
        for i, h in enumerate(heights):
            for lvl in range(h):
                p.box(x, y, lvl * Hc, x + L, y + Wd, (lvl + 1) * Hc, BOX_LOOKS[k % len(BOX_LOOKS)])
                k += 1
            tops[(r, i)] = (x, y, h * Hc)
            x += L + (gaps[i] if i < len(gaps) else 0.0)
    for (r, i) in [(0, 1), (1, 3)]:                          # bridges: lying across two rows, on the lower stack
        x, y, _ = tops[(r, i)]
        z = min(tops[(r, i)][2], tops[(r + 1, i)][2])
        p.box(x + L / 2 - Wd / 2, y, z, x + L / 2 + Wd / 2, y + 2 * Wd + 1.3, z + Hc, BOX_LOOKS[k % len(BOX_LOOKS)])
        k += 1


def tunnel(p: Park, x0, y0):
    """A gate tunnel: 8 gates 1.6 m apart along x, a 90-degree turn in 3 m, 6 more along y. Openings 1.3 m; tubes along
    the corners make each straight a cage."""
    w, z0, z1, t = 1.3, 0.6, 1.9, TUBE
    h = w / 2 + t / 2
    xs = x0 + 1.6 * np.arange(8)
    for x in xs:
        p.gate(x, y0, True, w, z0, z1)
    for dy in (-h, h):
        for z in (z0 - t / 2, z1 + t / 2):
            p.box(xs[0], y0 + dy - t / 2, z - t / 2, xs[-1], y0 + dy + t / 2, z + t / 2, "tube")
    xt = xs[-1] + 3.0
    ys = y0 + 3.0 + 1.6 * np.arange(6)
    for y in ys:
        p.gate(xt, y, False, w, z0, z1, look="yellow")
    for dx in (-h, h):
        for z in (z0 - t / 2, z1 + t / 2):
            p.box(xt + dx - t / 2, ys[0], z - t / 2, xt + dx + t / 2, ys[-1], z + t / 2, "yellow")


def spiral(p: Park, cx, cy, n=12, r=3.6):
    """12 gates climbing round a mast, a quarter turn and 1 m up each, from 1 m to 13 m, each hung from the mast by an
    arm, flown round and round as it climbs. No guy wires: they would cut across the line it climbs."""
    p.box(cx - 0.15, cy - 0.15, 0.0, cx + 0.15, cy + 0.15, n + 3.0, "steel")
    for i in range(n):
        a = i % 4
        z0 = 1.0 + 1.0 * i
        z1 = z0 + 1.3
        ox, oy = [(r, 0.0), (0.0, r), (-r, 0.0), (0.0, -r)][a]
        p.gate(cx + ox, cy + oy, a in (1, 3), 1.3, z0, z1, legs=False, look="tube" if i % 2 == 0 else "yellow")
        za = z1 + TUBE
        if oy == 0.0:
            p.box(cx, cy - 0.04, za, cx + ox, cy + 0.04, za + 0.08, "steel")
        else:
            p.box(cx - 0.04, cy, za, cx + 0.04, cy + oy, za + 0.08, "steel")


def dive_gates(p: Park, cx, cy):
    """Two level gates to dive through, each held out on an arm from its post: 9 m up, then 4.5 m up and 3 m on."""
    for (x, y, z, side) in [(cx, cy, 9.0, -1.0), (cx, cy + 3.0, 4.5, 1.0)]:
        p.ring(x, y, z, 1.4)
        px = x + side * 2.6
        p.box(px - 0.08, y - 0.08, 0.0, px + 0.08, y + 0.08, z + 0.6, "pole")
        p.box(min(px, x + side * 0.76), y - 0.03, z - 0.03, max(px, x + side * 0.76), y + 0.03, z + 0.03, "pole")


def keyholes(p: Park, cx, cy):
    """Two panel walls 10 m wide and 6 m tall, 4 m apart, each with three small holes (0.8-1.0 m), none in line."""
    p.wall(True, cy, cx - 5, cx + 5, 0.0, 6.0, 0.12,
           [(cx - 3.45, cx - 2.55, 1.0, 1.9), (cx + 0.6, cx + 1.4, 3.5, 4.3), (cx + 3.0, cx + 4.0, 5.0, 5.7)], "panel")
    p.wall(True, cy + 4.0, cx - 5, cx + 5, 0.0, 6.0, 0.12,
           [(cx - 1.0, cx - 0.15, 2.2, 3.05), (cx + 2.6, cx + 3.4, 0.8, 1.6), (cx - 4.2, cx - 3.4, 4.4, 5.2)], "pink")


def hurdles(p: Park, x0, y, n=8):
    """Over-under: bars 4 m wide every 5 m, low (1.0 m: over it) then high (2.3 m: under it), in turn."""
    for i in range(n):
        x = x0 + 5.0 * i
        z = 1.0 if i % 2 == 0 else 2.3
        for yy in (y - 2.0, y + 1.92):
            p.box(x - 0.04, yy, 0.0, x + 0.04, yy + 0.08, z + 0.08, "pole")
        p.box(x - 0.04, y - 1.92, z, x + 0.04, y + 1.92, z + 0.08, "yellow" if i % 2 == 0 else "pink")


def ladder(p: Park, x, y, along_x, n=4, w=1.3, z0=0.4):
    """A ladder of n openings stacked (w square each), flown along x or y."""
    t = TUBE
    top = z0 + n * w + (n - 1) * t
    p.gate(x, y, along_x, w, z0, top)                       # the legs, the top tube and the bottom one
    for k in range(1, n):
        z = z0 + k * w + (k - 1) * t
        if along_x:
            p.box(x - t / 2, y - w / 2, z, x + t / 2, y + w / 2, z + t, "tube")
        else:
            p.box(x - w / 2, y - t / 2, z, x + w / 2, y + t / 2, z + t, "tube")


def pole_forest(p: Park, x0, y0, n=6, gap=2.2):
    """Poles 4.5 m tall in staggered rows 2.2 m apart, a flag on every third: weave through it."""
    for i in range(n):
        for j in range(n):
            x, y = x0 + gap * i + (gap / 2 if j % 2 else 0.0), y0 + gap * j
            p.box(x - 0.05, y - 0.05, 0.0, x + 0.05, y + 0.05, 4.5, "pole")
            if (i + j) % 3 == 0:
                p.box(x + 0.05, y - 0.01, 1.5, x + 0.65, y + 0.01, 4.0, "flag")


def bridge(p: Park, x0, x1, y, z=3.2, wd=6.0):
    """A road bridge: a deck 3.2 m up on pairs of pillars every 5 m, a beam under the deck at each pair (2.6 m of
    room under it), railings on top."""
    p.box(x0, y - wd / 2, z, x1, y + wd / 2, z + 0.5, "concrete")
    for x in np.arange(x0 + 2.5, x1, 5.0):
        for yy in (y - wd / 2 + 0.6, y + wd / 2 - 0.6):
            p.box(x - 0.35, yy - 0.35, 0.0, x + 0.35, yy + 0.35, z, "dark_concrete")
        p.box(x - 0.3, y - wd / 2, z - 0.6, x + 0.3, y + wd / 2, z, "dark_concrete")
    for yy in (y - wd / 2, y + wd / 2 - 0.08):
        p.box(x0, yy, z + 1.4, x1, yy + 0.08, z + 1.5, "steel")
        for x in np.arange(x0, x1 + 0.01, 2.5):
            p.box(x - 0.04, yy, z + 0.5, x + 0.04, yy + 0.08, z + 1.4, "steel")


def power_line(p: Park, wires, y, xs, h=9.0):
    """Poles with a crossarm and 3 cables, sagging 0.8 m between poles (3 straight pieces a span). Cables are wires
    (World3D.wires): thin, hard to see, and the worst thing to fly into."""
    for x in xs:
        p.box(x - 0.13, y - 0.13, 0.0, x + 0.13, y + 0.13, h, "wood")
        p.box(x - 0.06, y - 1.1, h - 0.6, x + 0.06, y + 1.1, h - 0.48, "wood")
    for dy, z in ((-1.0, h - 0.45), (0.0, h + 0.05), (1.0, h - 0.45)):
        for a, b in zip(xs[:-1], xs[1:]):
            k = np.linspace(0.0, 1.0, 4)
            X = a + (b - a) * k
            Z = z - 0.8 * 4 * k * (1 - k)                  # the sag: 0.8 m at the middle of the span
            for i in range(3):
                wires.append([X[i], y + dy, Z[i], X[i + 1], y + dy, Z[i + 1], 0.008])


def guys(wires, top, anchors):
    """Guy wires from a tower's top down to anchors in the ground."""
    for ax, ay in anchors:
        wires.append([top[0], top[1], top[2], ax, ay, 0.0, 0.006])


def warehouse(p: Park, wires, x0, y0, L=30.0, D=18.0, H=8.0):
    """A warehouse: walls with two roll-up doors and windows, roof trusses every 5 m, skylights, storage racks inside
    with 1.4 m aisles, and chains hanging from the trusses (wires)."""
    x1, y1, t = x0 + L, y0 + D, 0.2
    p.wall(True, y0, x0, x1, 0.0, H, t, [(x0 + 4, x0 + 8, 0.0, 4.0), (x0 + 20, x0 + 24, 0.0, 4.0),
                                          (x0 + 12, x0 + 13.5, 5.0, 6.2), (x0 + 15, x0 + 16.5, 5.0, 6.2)], "white_box")
    p.wall(True, y1, x0, x1, 0.0, H, t, [(x0 + 13, x0 + 17, 0.0, 4.0), (x0 + 3, x0 + 4.5, 5.0, 6.2)], "white_box")
    p.wall(False, x0, y0, y1, 0.0, H, t, [(y0 + 7.5, y0 + 10.5, 0.0, 3.5)], "white_box")
    p.wall(False, x1, y0, y1, 0.0, H, t, [(y0 + 3, y0 + 4.2, 5.0, 6.0), (y0 + 12, y0 + 13.2, 5.0, 6.0)], "white_box")
    sky = [(x0 + 6, y0 + 7, x0 + 8, y0 + 11), (x0 + 16, y0 + 5, x0 + 18, y0 + 8), (x0 + 22, y0 + 11, x0 + 24, y0 + 14)]
    p.slab(x0 - 0.3, y0 - 0.3, x1 + 0.3, y1 + 0.3, H, H + 0.15, sky, "steel")
    for x in np.arange(x0 + 5, x1, 5.0):                     # trusses: a beam under the roof and one 1.2 m lower
        p.box(x - 0.1, y0, H - 0.3, x + 0.1, y1, H, "rust")
        p.box(x - 0.06, y0, H - 1.5, x + 0.06, y1, H - 1.35, "rust")
        for y in np.arange(y0 + 2, y1, 3.0):
            p.box(x - 0.04, y - 0.04, H - 1.35, x + 0.04, y + 0.04, H - 0.3, "rust")
    for k, x in enumerate((x0 + 3.0, x0 + 9.0, x0 + 15.0, x0 + 21.0)):   # racks along y, 1.4 m aisles between pairs
        for xr in (x, x + 1.6):
            ra, rb = (y0 + 2.0, y1 - 4.0) if k % 2 == 0 else (y0 + 4.0, y1 - 2.0)
            for y in np.arange(ra, rb + 0.01, 2.0):
                p.box(xr - 0.05, y - 0.05, 0.0, xr + 0.05, y + 0.05, 5.0, "blue_box")
            for z in (1.2, 2.6, 4.0, 5.0):
                p.box(xr - 0.05, ra, z - 0.08, xr + 0.05, rb, z, "orange_box")
        for z in (1.2, 2.6, 4.0):                             # shelves between the pair, with goods on some
            p.box(x, ra, z, x + 1.6, rb, z + 0.04, "wood")
            p.box(x + 0.2, ra + 1.0, z + 0.04, x + 1.4, ra + 3.0, z + 0.9, "rust")
    for x in np.arange(x0 + 7.5, x1 - 2, 5.0):                # chains hanging from the trusses, 1-3 m long
        for j, y in enumerate(np.arange(y0 + 3.5, y1 - 1, 4.0)):
            length = 1.0 + ((int(x) + 3 * j) % 3)
            wires.append([x, y, H - 0.3, x, y, H - 0.3 - length, 0.012])


def crane(p: Park, wires, x, y, h=18.0, jib=20.0):
    """A tower crane: a lattice mast 1.8 m square (corner posts and rings every 2 m: dive down through it), a jib out
    along +x, a counter-jib with its weights, the trolley and its hook hanging 13 m on two cables."""
    m = 0.9
    for dx in (-m, m):
        for dy in (-m, m):
            p.box(x + dx - 0.06, y + dy - 0.06, 0.0, x + dx + 0.06, y + dy + 0.06, h + 3.0, "yellow")
    for z in np.arange(2.0, h + 3.01, 2.0):
        for dy in (-m, m):
            p.box(x - m, y + dy - 0.04, z - 0.04, x + m, y + dy + 0.04, z + 0.04, "yellow")
        for dx in (-m, m):
            p.box(x + dx - 0.04, y - m, z - 0.04, x + dx + 0.04, y + m, z + 0.04, "yellow")
    p.box(x + m, y - 0.6, h, x + jib, y + 0.6, h + 0.12, "yellow")          # the jib: a deck and two top chords
    for dy in (-0.6, 0.6):
        p.box(x + m, y + dy - 0.04, h + 1.4, x + jib, y + dy + 0.04, h + 1.48, "yellow")
    for xx in np.arange(x + 2.0, x + jib, 2.0):
        for dy in (-0.6, 0.6):
            p.box(xx - 0.03, y + dy - 0.03, h + 0.12, xx + 0.03, y + dy + 0.03, h + 1.4, "yellow")
    p.box(x - 8.0, y - 0.6, h, x - m, y + 0.6, h + 0.12, "yellow")          # the counter-jib and its weights
    p.box(x - 7.5, y - 0.8, h - 2.0, x - 5.5, y + 0.8, h, "dark_concrete")
    tx = x + 0.7 * jib                                                       # the trolley, the hook block on 2 cables
    p.box(tx - 0.5, y - 0.5, h - 0.4, tx + 0.5, y + 0.5, h, "dark_concrete")
    hook = h - 13.0
    for dy in (-0.15, 0.15):
        wires.append([tx, y + dy, h - 0.4, tx, y + dy, hook + 0.5, 0.01])
    p.box(tx - 0.3, y - 0.3, hook, tx + 0.3, y + 0.3, hook + 0.5, "orange_box")


def water_tower(p: Park, wires, x, y):
    """A water tank 10-14 m up on four legs 5 m apart, with rings joining the legs every 3 m and crossed wires
    bracing each face (fly between them)."""
    a = 2.5
    for dx in (-a, a):
        for dy in (-a, a):
            p.box(x + dx - 0.15, y + dy - 0.15, 0.0, x + dx + 0.15, y + dy + 0.15, 10.0, "steel")
    for z in (3.0, 6.0, 9.0):
        for dy in (-a, a):
            p.box(x - a, y + dy - 0.06, z - 0.06, x + a, y + dy + 0.06, z + 0.06, "steel")
        for dx in (-a, a):
            p.box(x + dx - 0.06, y - a, z - 0.06, x + dx + 0.06, y + a, z + 0.06, "steel")
    for z0, z1 in ((0.3, 3.0), (3.0, 6.0), (6.0, 9.0)):          # crossed bracing wires on each face
        for s in (-a, a):
            wires.append([x - a, y + s, z0, x + a, y + s, z1, 0.01])
            wires.append([x + a, y + s, z0, x - a, y + s, z1, 0.01])
            wires.append([x + s, y - a, z0, x + s, y + a, z1, 0.01])
            wires.append([x + s, y + a, z0, x + s, y - a, z1, 0.01])
    p.box(x - 3.2, y - 3.2, 10.0, x + 3.2, y + 3.2, 14.0, "white_box")
    p.box(x - 0.2, y - 0.2, 14.0, x + 0.2, y + 0.2, 15.5, "steel")


def squeeze(p: Park, x, y0):
    """The squeeze: two concrete walls 8 m tall, 1.0 m apart for 12 m, then a dog-leg: 1.1 m apart for 8 m more, with a
    beam across the top of the gap every 3 m at 2.4 m (it can't climb out)."""
    g = 1.0
    p.box(x - g / 2 - 0.3, y0, 0.0, x - g / 2, y0 + 12.0, 8.0, "concrete")
    p.box(x + g / 2, y0, 0.0, x + g / 2 + 0.3, y0 + 9.0, 8.0, "concrete")
    x2 = x + 2.5
    p.box(x + g / 2, y0 + 12.0 - 0.3, 0.0, x2 - 0.55, y0 + 12.0, 8.0, "concrete")      # the dog-leg
    p.box(x2 - 0.55 - 0.3, y0 + 12.0, 0.0, x2 - 0.55, y0 + 20.0, 8.0, "concrete")
    p.box(x2 + 0.55, y0 + 9.0, 0.0, x2 + 0.85, y0 + 20.0, 8.0, "concrete")
    for yy in np.arange(y0 + 1.5, y0 + 20.0, 3.0):
        xa, xb = (x - g / 2, x + g / 2) if yy < y0 + 12 else (x2 - 0.55, x2 + 0.55)
        p.box(xa, yy - 0.1, 2.4, xb, yy + 0.1, 2.6, "dark_concrete")


def pipe_rack(p: Park, x0, x1, y):
    """An industrial pipe rack: portal frames every 6 m, three levels (2.0, 3.5, 5.0 m) of square pipes along it, 0.8-
    1.0 m apart: thread between the levels and the pipes."""
    for x in np.arange(x0, x1 + 0.01, 6.0):
        for yy in (y - 2.5, y + 2.5):
            p.box(x - 0.15, yy - 0.15, 0.0, x + 0.15, yy + 0.15, 5.6, "rust")
        for z in (1.7, 3.2, 4.7):
            p.box(x - 0.12, y - 2.5, z, x + 0.12, y + 2.5, z + 0.25, "rust")
    for k, z in enumerate((1.95, 3.45, 4.95)):
        offs = (-1.8, -0.6, 0.7, 1.9) if k != 1 else (-1.2, 0.0, 1.3)
        for o in offs:
            d = 0.3 if k != 2 else 0.4
            p.box(x0 - 1.0, y + o - d / 2, z, x1 + 1.0, y + o + d / 2, z + d, "steel" if k % 2 == 0 else "green_box")


def car_park(p: Park, x0, y0, L=16.0, D=20.0, n=3, H=2.6):
    """A car park, 3 levels of 2.6 m: slabs on columns every 5 m, beams 0.45 m deep under each slab (2 m of room
    under them), a parapet round each level's edge, an open ramp well through each slab."""
    x1, y1 = x0 + L, y0 + D
    for k in range(1, n + 1):
        z = k * H
        well = (x0 + 1.0, y0 + 2.0 + 4.0 * (k % 2), x0 + 4.5, y0 + 8.0 + 4.0 * (k % 2))
        p.slab(x0, y0, x1, y1, z - 0.3, z, [well], "concrete")
        for y in np.arange(y0, y1 + 0.01, 5.0):
            p.box(x0, y - 0.2, z - 0.75, x1, y + 0.2, z - 0.3, "dark_concrete")
        for side in ((x0, y0, x1, y0 + 0.2), (x0, y1 - 0.2, x1, y1), (x0, y0, x0 + 0.2, y1), (x1 - 0.2, y0, x1, y1)):
            p.box(side[0], side[1], z, side[2], side[3], z + 1.0, "concrete")
    for x in np.arange(x0, x1 + 0.01, 4.0):
        for y in np.arange(y0, y1 + 0.01, 5.0):
            p.box(x - 0.25, y - 0.25, 0.0, x + 0.25, y + 0.25, n * H, "dark_concrete")


def chimney(p: Park, x, y, h=20.0, inside=2.2, t=0.4):
    """A brick chimney 20 m tall, 2.2 m inside: dive into its open top, out through the hole at its foot (1.2 x 1.6 m,
    south face). A second hole halfway up, east face."""
    a, b = inside / 2, inside / 2 + t
    p.wall(True, y - a - t / 2, x - b, x + b, 0.0, h, t, [(x - 0.6, x + 0.6, 0.3, 1.9)], "rust")
    p.wall(True, y + a + t / 2, x - b, x + b, 0.0, h, t, (), "rust")
    p.wall(False, x - a - t / 2, y - a, y + a, 0.0, h, t, (), "rust")
    p.wall(False, x + a + t / 2, y - a, y + a, 0.0, h, t, [(y - 0.6, y + 0.6, 9.5, 10.9)], "rust")


def shrinking_arches(p: Park, x0, y):
    """Six concrete arches along x, 5 m apart, each narrower and lower: 2.0 x 2.4 m (wide x high) down to 0.9 x 1.4."""
    for i, (w, hh) in enumerate([(2.0, 2.4), (1.7, 2.2), (1.4, 2.0), (1.2, 1.8), (1.0, 1.6), (0.9, 1.4)]):
        x = x0 + 5.0 * i
        p.wall(False, x, y - 3.0, y + 3.0, 0.0, 3.2, 0.5, [(y - w / 2, y + w / 2, 0.0, hh)], "concrete")


def hollow_containers(p: Park, x0, y0):
    """Containers to fly through: one alone with both ends open; a stack of two, the bottom one open at both ends with
    a hole cut in its side; one standing on end, open at the top and with its doors open."""
    L, W, H = CONTAINER
    t = 0.05

    def shell(x, y, z, look, side_hole=None):
        p.box(x, y, z, x + L, y + t, z + H, look)                      # the long sides
        if side_hole:
            p.wall(True, y + W - t / 2, x, x + L, z, z + H, t, [side_hole], look)
        else:
            p.box(x, y + W - t, z, x + L, y + W, z + H, look)
        p.box(x, y, z + H - t, x + L, y + W, z + H, look)              # the roof
        p.box(x, y, z, x + L, y + W, z + 0.12, look)                   # the floor

    shell(x0, y0, 0.0, "blue_box")
    shell(x0, y0 + 5.0, 0.0, "red_box", side_hole=(x0 + 2.5, x0 + 3.7, 0.6, 1.8))
    p.box(x0, y0 + 5.0, H, x0 + L, y0 + 5.0 + W, 2 * H, "green_box")
    xs, ys = x0 + 2.0, y0 + 10.0                                       # on end: 6 m tall, open at the top
    p.box(xs, ys, 0.0, xs + W, ys + t, L, "orange_box")
    p.box(xs, ys + W - t, 0.0, xs + W, ys + W, L, "orange_box")
    p.box(xs, ys, 0.0, xs + t, ys + W, L, "orange_box")
    p.wall(False, xs + W - t / 2, ys, ys + W, 0.0, L, t, [(ys + 0.1, ys + W - 0.1, 0.3, 2.4)], "orange_box")


def hoops(p: Park, spots):
    """Small square hoops, 0.9 m inside, on poles: at different heights, facing different ways."""
    for x, y, z, along_x in spots:
        p.gate(x, y, along_x, 0.9, z, z + 0.9, look="neon", legs=False)
        p.box(x - 0.04, y - 0.04, 0.0, x + 0.04, y + 0.04, z - TUBE, "pole")


def billboard(p: Park, x, y):
    """A billboard: a board 8 m wide, from 5 to 8.5 m up, on two posts; under it, over it, between the posts."""
    p.box(x - 4.0, y - 0.1, 5.0, x + 4.0, y + 0.1, 8.5, "white_box")
    for dx in (-2.5, 2.5):
        p.box(x + dx - 0.15, y + 0.1, 0.0, x + dx + 0.15, y + 0.4, 8.0, "steel")
    p.box(x - 4.0, y + 0.1, 4.8, x + 4.0, y + 1.0, 4.9, "steel")          # the catwalk under it


def hanging_gates(p: Park, wires, x0, x1, y, z=8.0):
    """A gantry 8 m high, and three gates hanging from it on cables at different heights, flown along y."""
    for x in (x0, x1):
        p.box(x - 0.15, y - 0.15, 0.0, x + 0.15, y + 0.15, z + 0.3, "steel")
    p.box(x0, y - 0.1, z, x1, y + 0.1, z + 0.3, "steel")
    for k, (fx, z0) in enumerate([(0.25, 3.2), (0.5, 1.6), (0.75, 4.4)]):
        x = x0 + fx * (x1 - x0)
        p.gate(x, y, False, 1.3, z0, z0 + 1.3, look=("tube", "yellow", "pink")[k], legs=False)
        for dx in (-0.68, 0.68):
            wires.append([x + dx, y, z, x + dx, y, z0 + 1.36, 0.006])


def zip_line(p: Park, wires, a, b):
    """A zip line: a cable from a to b, and the post holding its low end."""
    p.box(b[0] - 0.1, b[1] - 0.1, 0.0, b[0] + 0.1, b[1] + 0.1, b[2] + 0.3, "wood")
    k = np.linspace(0.0, 1.0, 6)
    P = np.asarray(a, float)[None] + k[:, None] * (np.asarray(b, float) - np.asarray(a, float))[None]
    P[:, 2] -= 1.0 * 4 * k * (1 - k)
    for i in range(5):
        wires.append([*P[i], *P[i + 1], 0.008])


def slacklines(p: Park, wires, x0, x1, ys_zs):
    """Cables strung low across the way between short posts: 1-3 m up."""
    for y, z in ys_zs:
        for x in (x0, x1):
            p.box(x - 0.06, y - 0.06, 0.0, x + 0.06, y + 0.06, z + 0.2, "wood")
        wires.append([x0, y, z, x1, y, z, 0.008])


def skeleton(p: Park, x0, y0, L=12.0, n=6, H=3.0):
    """An unfinished concrete building, 6 storeys: columns on a 4 m grid and slabs, no walls. Parts of floors are not
    poured yet; a forest of thin props holds up the slab over the fifth storey; rebar sticks up 1.2 m from the columns
    on the roof."""
    x1, y1 = x0 + L, y0 + L
    G = np.arange(0.0, L + 0.01, 4.0)
    for gx in G:
        for gy in G:
            p.box(x0 + gx - 0.2, y0 + gy - 0.2, 0.0, x0 + gx + 0.2, y0 + gy + 0.2, n * H, "concrete")
    missing = {2: [(x0 + 6, y0 + 6, x1, y1)], 4: [(x0, y0, x0 + 6, y0 + 6)], 6: [(x0, y0 + 4, x1, y1)],
               3: [(x0 + 4.4, y0 + 0.4, x0 + 7.6, y0 + 3.6)], 5: [(x0 + 8.4, y0 + 4.4, x0 + 11.6, y0 + 7.6)]}
    for k in range(1, n + 1):
        p.slab(x0 - 0.3, y0 - 0.3, x1 + 0.3, y1 + 0.3, k * H - 0.25, k * H, missing.get(k, ()), "concrete")
    z0, z1 = 4 * H, 5 * H - 0.25                               # props under the fifth slab, every 0.9 m
    for x in np.arange(x0 + 0.6, x1 - 0.3, 0.9):
        for y in np.arange(y0 + 0.6, y1 - 0.3, 0.9):
            if (x - x0 > 6 or y - y0 > 6) and int((x - x0) / 0.9 + (y - y0) / 0.9) % 2 == 0:
                p.box(x - 0.03, y - 0.03, z0, x + 0.03, y + 0.03, z1, "yellow")
    for gx in G:
        for gy in G:
            for dx, dy in ((-0.12, -0.12), (0.12, -0.12), (-0.12, 0.12), (0.12, 0.12)):
                p.box(x0 + gx + dx - 0.015, y0 + gy + dy - 0.015, n * H, x0 + gx + dx + 0.015, y0 + gy + dy + 0.015,
                      n * H + 1.2, "rust")


def culvert(p: Park, x0, y0, x1, y1, inside=1.4, t=0.2):
    """A concrete drain pipe, 1.4 m square inside, from (x0, y0) along x to x1, then a bend and along y to y1."""
    a, b = inside / 2, inside / 2 + t
    # along x: floor, roof, two sides; the far end is open into the bend
    p.box(x0, y0 - b, 0.0, x1 + b, y0 + b, t, "concrete")
    p.box(x0, y0 - b, t + inside, x1 + b, y0 + b, 2 * t + inside, "concrete")
    p.box(x0, y0 - b, t, x1 + b, y0 - a, t + inside, "concrete")
    p.box(x0, y0 + a, t, x1 - a, y0 + b, t + inside, "concrete")
    p.box(x1 + a, y0 - a, t, x1 + b, y0 + b, t + inside, "concrete")      # the outside of the bend
    # along y
    p.box(x1 - b, y0 + b, 0.0, x1 + b, y1, t, "concrete")
    p.box(x1 - b, y0 + b, t + inside, x1 + b, y1, 2 * t + inside, "concrete")
    p.box(x1 - b, y0 + a, t, x1 - a, y1, t + inside, "concrete")
    p.box(x1 + a, y0 + b, t, x1 + b, y1, t + inside, "concrete")


def light_tower(p: Park, x, y, h=18.0):
    """A stadium light tower: a mast 18 m tall, a frame of lamps 3 m wide on top."""
    p.box(x - 0.2, y - 0.2, 0.0, x + 0.2, y + 0.2, h, "steel")
    p.box(x - 1.5, y - 0.3, h, x + 1.5, y + 0.3, h + 0.1, "steel")
    p.box(x - 1.5, y - 0.3, h + 1.2, x + 1.5, y + 0.3, h + 1.3, "steel")
    for dx in (-1.5, -0.5, 0.5, 1.5):
        p.box(x + dx - 0.04, y - 0.3, h + 0.1, x + dx + 0.04, y + 0.3, h + 1.2, "steel")
    for dx in (-1.0, 0.0, 1.0):
        p.box(x + dx - 0.35, y + 0.3, h + 0.2, x + dx + 0.35, y + 0.5, h + 1.1, "white_box")


def alley(p: Park, wires, x0, y0, L=22.0, gap=1.2, H=10.0):
    """The alley: two buildings 10 m tall and 22 m long, 1.2 m apart. Air-conditioner units stick out into it, fire-
    escape landings and their rails cross it, washing lines and cables are strung across it, a sign hangs over its
    mouth. Windows on the outer faces."""
    ya1, yb0 = y0 + 5.0, y0 + 5.0 + gap
    for (ylo, yhi, look) in ((y0, ya1, "dark_concrete"), (yb0, yb0 + 5.0, "concrete")):
        p.box(x0, ylo, 0.0, x0 + L, yhi, H, look)
    for k, x in enumerate(np.arange(x0 + 1.5, x0 + L - 1, 3.1)):     # AC units: 0.35-0.5 m into the alley
        z = 2.5 + 2.4 * (k % 3)
        if k % 2 == 0:
            p.box(x, ya1, z, x + 0.8, ya1 + 0.45, z + 0.6, "white_box")
        else:
            p.box(x, yb0 - 0.4, z + 1.2, x + 0.8, yb0, z + 1.8, "white_box")
    for z in (3.4, 6.6):                                          # fire-escape landings on the north building
        xa = x0 + 6.0 if z < 5 else x0 + 13.0
        p.box(xa, yb0 - 0.7, z, xa + 3.0, yb0, z + 0.06, "rust")
        p.box(xa, yb0 - 0.72, z + 0.9, xa + 3.0, yb0 - 0.66, z + 0.96, "rust")
        for xx in (xa, xa + 1.5, xa + 3.0):
            p.box(xx - 0.03, yb0 - 0.72, z, xx + 0.03, yb0 - 0.66, z + 0.96, "rust")
    for x, z in ((x0 + 3.0, 4.2), (x0 + 8.5, 2.6), (x0 + 11.0, 7.4), (x0 + 16.5, 3.4), (x0 + 19.0, 5.8)):
        wires.append([x, ya1, z, x + 0.6, yb0, z - 0.15, 0.006])     # washing lines and cables across the alley
    p.box(x0 - 0.06, y0 + 4.2, 4.5, x0 + 0.06, yb0 + 0.8, 5.6, "neon")  # the sign over its mouth, 4.5 m up
    wires.append([x0, y0 + 4.2, 5.6, x0, y0 + 3.4, H, 0.006])
    wires.append([x0, yb0 + 0.8, 5.6, x0, yb0 + 1.6, H, 0.006])


def grove(trees, x0, y0):
    """A grove of tall trees, trunks 0.3-0.6 m thick, 1.1-1.4 m of air between neighbours: tree gaps."""
    spots = [(0.0, 0.0), (1.4, 0.6), (2.6, -0.4), (3.9, 0.9), (0.9, 2.2), (2.3, 1.9), (3.4, 3.0), (0.2, 3.9),
             (1.8, 4.3), (4.6, 2.2), (5.2, 4.4), (2.9, 5.6), (0.8, 6.0), (4.3, 6.4), (6.1, 1.0), (6.4, 3.2)]
    for i, (dx, dy) in enumerate(spots):
        r = 0.15 + 0.05 * (i % 4)
        trees.append([x0 + 1.1 * dx, y0 + 1.1 * dy, r, 9.0 + (i * 7) % 6])


# ---------------------------------------------------------------------------------------------------- the park
def build_park() -> Place:
    p, wires, trees = Park(), [], []
    bando(p.part("the bando"), -40.0, 22.0)
    scaffold(p.part("the scaffold"), -4.0, 20.0)
    guys(wires, (-4.0, 20.0, 12.5), [(-12.0, 14.0), (-12.0, 30.0)])
    guys(wires, (3.2, 27.2, 12.5), [(11.0, 33.0), (11.0, 21.0)])
    containers(p.part("the containers"), 22.0, 16.0)
    tunnel(p.part("the tunnel"), -20.0, -28.0)
    spiral(p.part("the spiral tower"), 25.0, -15.0)
    dive_gates(p.part("the dive gates"), -28.0, -8.0)
    keyholes(p.part("the keyholes"), -50.0, -24.0)
    hurdles(p.part("the hurdles"), -45.0, -40.0)
    ladder(p.part("the tall ladder"), 12.0, -30.0, True)
    ladder(p.part("the short ladder"), 18.0, -27.0, False, n=3)
    pole_forest(p.part("the pole forest"), 42.0, -42.0)
    bridge(p.part("the bridge"), -30.0, 10.0, 44.0)
    power_line(p.part("the power line"), wires, 6.0, [-60.0, -36.0, -12.0, 12.0, 36.0, 60.0])
    warehouse(p.part("the warehouse"), wires, 28.0, 36.0)
    crane(p.part("the crane"), wires, -58.0, 45.0)
    water_tower(p.part("the water tower"), wires, -64.0, -6.0)
    squeeze(p.part("the squeeze"), 64.0, -22.0)
    pipe_rack(p.part("the pipe rack"), 2.0, 20.0, -7.0)
    car_park(p.part("the car park"), -73.0, -52.0)
    chimney(p.part("the chimney"), 14.0, 40.0)
    shrinking_arches(p.part("the arches"), -25.0, 55.0)
    hollow_containers(p.part("the hollow containers"), 57.0, 10.0)
    hoops(p.part("the hoops"), [(30.0, -50.0, 2.0, True), (34.0, -45.0, 4.0, False), (30.0, -39.0, 6.0, True), (36.0, -34.0, 1.2, False)])
    billboard(p.part("the billboard"), 60.0, -42.0)
    hanging_gates(p.part("the hanging gates"), wires, -16.0, -4.0, -12.0)
    zip_line(p.part("the zip line"), wires, (-31.2, 16.2, 12.0), (-12.0, -2.0, 2.5))
    slacklines(p.part("the slacklines"), wires, -2.0, 10.0, [(-20.0, 1.2), (-17.0, 2.0), (-14.0, 2.8)])
    skeleton(p.part("the skeleton"), 62.0, 40.0)
    culvert(p.part("the culvert"), 36.0, -26.0, 52.0, -18.0)
    light_tower(p.part("the west light tower"), -22.0, 0.0)
    light_tower(p.part("the east light tower"), 30.0, 0.0)
    alley(p.part("the alley"), wires, 4.0, 54.0)
    grove(trees, -78.0, 18.0)
    F = np.asarray(p.rows, float)
    bounds = np.array([-84.0, -60.0, 82.0, 74.0])
    world = World3D(trees=trees, frames=F, wires=wires, ceiling=25.0, bounds=bounds, indoor=False, name="fpv_park",
                    looks=p.looks)
    world.landmarks = p.landmarks()
    return Place(world, np.array([0.0, -45.0, 1.0]), float(np.pi / 2))
