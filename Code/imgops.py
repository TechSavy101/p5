"""Small image operations the perception needs, with fallbacks.

The lab container is guaranteed to have numpy only. OpenCV is used when it is
installed (fastest, what P4's furthest.py used); otherwise scipy.ndimage;
otherwise plain numpy, which is slower but fine on the half-resolution masks
perception works on (about 15 ms per frame in total; the budget is 66 ms).
All three give the same answers (labels checked against OpenCV's).

    label(mask)            -> (n, labels)   8-connected components, 0 = background
    distance(mask)         -> float array   distance (px) to the nearest False pixel
    hull_fill(mask)        -> bool array    filled convex hull of the True pixels
    open_mask(mask, r)     -> bool array    erode then dilate by a (2r+1) square
"""
import numpy as np

try:                                    # optional speed-ups
    import cv2
except Exception:                       # pragma: no cover - depends on the machine
    cv2 = None
try:
    from scipy import ndimage as ndi
except Exception:                       # pragma: no cover
    ndi = None

BACKEND = "opencv" if cv2 is not None else ("scipy" if ndi is not None else "numpy")


# --------------------------------------------------------------------------- #
# connected components
# --------------------------------------------------------------------------- #
def label(mask):
    """Connected components of a boolean mask, 8-connected (diagonal
    neighbours touch). Returns (number of components, labels): labels is an
    int image, 0 for background and 1..n for the components."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    if cv2 is not None:
        n, lab = cv2.connectedComponents(m, connectivity=8)
        return n - 1, lab
    if ndi is not None:
        lab, n = ndi.label(m, structure=np.ones((3, 3), int))
        return n, lab
    return _label_numpy(m.astype(bool))


def _label_numpy(m):
    """Union-find by min-label hooking + pointer jumping, all vectorised: each
    pass hooks every pixel's root to the smallest root among its 8 neighbours,
    then flattens the trees. Converges in a few passes."""
    h, w = m.shape
    ids = np.flatnonzero(m.ravel())                 # the True pixels, as flat indices
    if len(ids) == 0:
        return 0, np.zeros((h, w), np.int32)
    parent = np.arange(h * w)                       # every pixel starts as its own root
    big = h * w                                     # "no label": larger than any index
    lab = np.where(m, np.arange(h * w).reshape(h, w), big)
    while True:
        # smallest label among each pixel's 8 neighbours (and itself)
        p = np.pad(lab, 1, constant_values=big)
        nb = lab
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                nb = np.minimum(nb, p[dy:dy + h, dx:dx + w])
        cur = lab.ravel()[ids]
        new = nb.ravel()[ids]
        if np.array_equal(new, cur):
            break                                   # nothing changed: done
        np.minimum.at(parent, cur, new)          # hook roots to smaller neighbours
        while True:                              # pointer jumping
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
        flat = lab.ravel().copy()
        flat[ids] = parent[flat[ids]]               # every pixel takes its root's label
        lab = flat.reshape(h, w)
    # renumber the roots 1..n
    out = np.zeros(h * w, np.int64)
    uniq, inv = np.unique(lab.ravel()[ids], return_inverse=True)
    out[ids] = inv + 1
    return len(uniq), out.reshape(h, w)


# --------------------------------------------------------------------------- #
# distance transform
# --------------------------------------------------------------------------- #
def distance(mask):
    """Euclidean-ish distance (px) from each True pixel to the nearest False pixel.
    The image border counts as False, so a region cut off by the frame is not
    mistaken for a big one."""
    m = np.pad(np.asarray(mask, bool), 1)
    if cv2 is not None:
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    elif ndi is not None:
        d = ndi.distance_transform_edt(m)
    else:
        d = _erosion_distance(m)
    return np.asarray(d, np.float32)[1:-1, 1:-1]


def _erosion_distance(m):
    """Distance by repeated erosion, alternating a 4- and an 8-neighbour step
    (an octagonal metric, within ~8% of Euclidean). Vectorised: one pass per
    pixel of radius, so it is quick on the small masks used here."""
    d = np.zeros(m.shape, np.float32)
    cur = m.copy()
    k = 0
    while cur.any():
        d += cur                                    # still inside after k erosions: +1
        p = np.pad(cur, 1)
        h, w = cur.shape
        nxt = cur & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]   # 4-neighbour erosion
        if k % 2:                                   # every other pass: 8-neighbour
            nxt &= p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
        cur = nxt
        k += 1
    return d


# --------------------------------------------------------------------------- #
# convex hull
# --------------------------------------------------------------------------- #
def _hull_points(pts):
    """Andrew's monotone chain. pts (N, 2) as (x, y). Counter-clockwise hull."""
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1], float)


def hull_fill(mask):
    """The filled convex hull of the True pixels: every pixel inside the
    smallest convex polygon around them. For a window board this is its
    outline with the opening filled in."""
    m = np.asarray(mask, bool)
    h, w = m.shape
    ys, xs = np.nonzero(m)
    out = np.zeros((h, w), bool)
    if len(xs) < 3:
        return out
    if cv2 is not None:
        pts = np.stack([xs, ys], 1).astype(np.int32)
        hull = cv2.convexHull(pts)
        img = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(img, hull, 1)
        return img > 0
    # only the boundary pixels of each row matter for the hull: each row's first
    # and last True pixel
    rows = np.flatnonzero(m.any(axis=1))
    first = m[rows].argmax(axis=1)
    last = w - 1 - m[rows, ::-1].argmax(axis=1)
    pts = np.concatenate([np.stack([first, rows], 1), np.stack([last, rows], 1)])
    H = _hull_points(pts)
    if len(H) < 3:
        return out
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.ones((h, w), bool)
    for i in range(len(H)):                                 # left of every CCW edge
        x0, y0 = H[i]
        x1, y1 = H[(i + 1) % len(H)]
        inside &= (x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0) >= -0.5
    return inside


# --------------------------------------------------------------------------- #
# morphology
# --------------------------------------------------------------------------- #
def _shift_reduce(m, r, op):
    """Combine every pixel's (2r+1) x (2r+1) neighbourhood with op: logical_and
    erodes (a pixel stays only if its whole neighbourhood is True), logical_or
    dilates. Outside the image counts as True for erosion, False for dilation."""
    h, w = m.shape
    fill = op is np.logical_and
    p = np.pad(m, r, constant_values=fill)
    out = np.full((h, w), fill)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out = op(out, p[dy:dy + h, dx:dx + w])
    return out


def erode(mask, r=1):
    return _shift_reduce(np.asarray(mask, bool), int(r), np.logical_and) if r > 0 else mask


def dilate(mask, r=1):
    return _shift_reduce(np.asarray(mask, bool), int(r), np.logical_or) if r > 0 else mask


def open_mask(mask, r=1):
    """Morphological opening: erode then dilate. Removes specks and slivers
    thinner than about 2r+1 pixels and keeps the rest of the shape."""
    return dilate(erode(mask, r), r)
