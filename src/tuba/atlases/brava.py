"""One person's arterial tree: BraVa traced arteries, placed in MNI through Bravissima.

The population layers in :mod:`tuba.atlases.vessels` stop near the main trunks (averaging over people blurs every
branch whose course varies). BraVa gives the whole tree of single subjects instead: 61 healthy adults, arteries
traced by hand from 3 T time-of-flight angiograms out to the brain surface, about 7 m of artery per subject. It
does not name branches beyond the tree they belong to.

Sources (staged by ``python -m tuba.data.fetch_vessels --datasets brava bravissima``; ``sources.toml`` keys
``atlas.vessels_brava`` / ``atlas.vessels_bravissima``; both attribution-only, cite all three):

* BraVa trees, SWC: Wright, Kochunov, Mut, Bergamino, Brown, Mazziotta, Toga, Cebral, Ascoli, NeuroImage
  82:170-181, 2013, http://cng.gmu.edu/brava. Points + radius (mm) + parent, tagged 0 circle + carotids, 2/5
  anterior, 3/4 middle, 6/7 posterior cerebral. The SWC frame is the scan's own (mirrored relative to MNI).
* Bravissima, MNI152 1 mm maps of the same trees for 43 subjects: Herron, Dronkers, Turken, F1000Research 6:1080,
  2017 (poster, not peer reviewed), nitrc.org/projects/bravissima. Each subject's angiogram was normalized with
  SPM8, the tree placed on it and then deformed locally onto that angiogram (up to 7 mm, 8 mm grid, smoothed).
  ``srcg<id>.nii`` codes: 1 circle + carotids, 2/3/6 LEFT ACA/MCA/PCA, 4/5/7 RIGHT MCA/ACA/PCA.

What this module does per subject (:func:`tree_in_mni`):

1. side check: the map's left codes must sit at lower MNI x than its right codes, for all three trees. The two
   subjects the authors flipped (``subjectsF.txt`` 'F': BG0022, BH0005) fail it -- their maps keep the original
   codes on a mirrored image -- and :func:`usable_subjects` leaves them out.
2. one affine from the traced points onto the subject's own map (each point to the nearest voxel of its own code,
   iterated, 80 % trimmed). Its determinant is negative for every usable subject (the SWC frame is mirrored).
3. a smooth refinement onto the same map (closest-point shifts smoothed with Gaussians of 12, 8 and 6 mm, shifts
   beyond 8 mm ignored), because the authors' map is the tree *after* their local deformation, not under one
   affine. Closeness to the map (median point-to-voxel distance, 41 subjects): 1.1-2.1 mm after the affine,
   0.20-0.29 mm after the refinement; shifts median 1.2-2.9 mm, max 3.6-8.5 mm. That closeness is not accuracy
   (it is below what a perfect fit read off a 1 mm map gives, so the points partly follow the voxel lattice).
   On a synthetic tree with a known smooth bend (tests/test_brava.py) the refined tree lies 0.4 mm (median) from
   the true vessel curve against 1.6 mm after the affine; points can still slide along a vessel (2.5 mm), and
   a correct start drifts 0.4 mm. Tree length changes by a few percent.

The tree keeps its traced points, radii and connectivity (warping the 1 mm map and thinning it again keeps about
90 % of the length but loses both). :func:`tuba.species.human.brava_tree_in_halle` takes it on to the Halle skull.

Known limits: one stranger's tree, not the volunteer's; MNI here is SPM8's T1 template, not TUBA's 2009a (the
offset between the two was not measured here); left/right rests on the Bravissima maps (BraVa's angiogram
archive is offline).
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np

from tuba.atlases.vessels import vessel_dir

# map code -> (artery, side); SWC tag t maps to code t, except tag 0 -> code 1
CODES = {1: ('circle of Willis and carotids', None),
         2: ('anterior cerebral', 'left'), 3: ('middle cerebral', 'left'), 6: ('posterior cerebral', 'left'),
         5: ('anterior cerebral', 'right'), 4: ('middle cerebral', 'right'), 7: ('posterior cerebral', 'right')}
LEFT_RIGHT_PAIRS = ((2, 5), (3, 4), (6, 7))


def brava_dir() -> str:
    return os.path.join(vessel_dir(), 'brava')


def bravissima_dir() -> str:
    return os.path.join(vessel_dir(), 'bravissima')


@dataclass
class Tree:
    """An arterial tree as SWC-style arrays. ``points`` (N, 3) mm, ``radius`` (N,) mm, ``code`` (N,) map code
    (:data:`CODES`), ``parent`` (N,) row index of the parent point, -1 at the root."""
    points: np.ndarray
    radius: np.ndarray
    code: np.ndarray
    parent: np.ndarray

    def length_mm(self) -> float:
        m = self.parent >= 0
        return float(np.linalg.norm(self.points[m] - self.points[self.parent[m]], axis=1).sum())

    def segments(self):
        """(M, 2, 3) start / end of every parent -> child segment."""
        m = self.parent >= 0
        return np.stack([self.points[self.parent[m]], self.points[m]], 1)


def read_swc(path) -> Tree:
    a = np.loadtxt(path, comments='#', ndmin=2)
    idx = {int(r[0]): k for k, r in enumerate(a)}
    parent = np.array([idx.get(int(q), -1) for q in a[:, 6]], dtype=np.int64)
    code = a[:, 1].astype(np.int64)
    code[code == 0] = 1
    return Tree(a[:, 2:5].astype(np.float64), a[:, 5].astype(np.float64), code, parent)


def _key(name):
    m = re.match(r'(B[A-Z])0*(\d+)', name)
    return (m.group(1), int(m.group(2))) if m else None


def subject_ids():
    """Subjects with a Bravissima map (``BG0001`` ...)."""
    return sorted(re.sub(r'^srcg', '', os.path.basename(f))[:-4]
                  for f in glob.glob(os.path.join(bravissima_dir(), 'srcg*.nii')))


def swc_path(subject: str) -> str:
    """The BraVa SWC of a subject (BraVa spells ids inconsistently: BG001, BG04, BG0014, BH0037)."""
    want = _key(subject)
    for f in glob.glob(os.path.join(brava_dir(), '*_ColorCoded.CNG.swc')):
        if _key(os.path.basename(f)) == want:
            return f
    raise FileNotFoundError(f'no BraVa tree for {subject} in {brava_dir()} '
                            f'(python -m tuba.data.fetch_vessels --datasets brava)')


def flipped_by_authors():
    """Subjects tagged 'F' in Bravissima's subjectsF.txt."""
    out = set()
    with open(os.path.join(bravissima_dir(), 'subjectsF.txt')) as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 3 and p[2].rstrip().endswith('F'):
                out.add(p[0])
    return out


def map_voxels(subject: str):
    """Voxel centers (N, 3) in MNI RAS mm and their codes (N,) of a subject's Bravissima tree map."""
    import nibabel as nib
    img = nib.load(os.path.join(bravissima_dir(), f'srcg{subject}.nii'))
    a = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float64))
    c = np.rint(a).astype(np.int64)
    ijk = np.argwhere(c > 0)
    xyz = ijk @ img.affine[:3, :3].T + img.affine[:3, 3]
    return xyz, c[tuple(ijk.T)]


def side_consistent(xyz, code) -> bool:
    mx = {k: xyz[code == k, 0].mean() for k in np.unique(code)}
    return all(l in mx and r in mx and mx[l] < mx[r] for l, r in LEFT_RIGHT_PAIRS)


def _nearest(points, code, trees, targets):
    d = np.full(len(points), np.inf); t = points.copy()
    for k, tree in trees.items():
        m = code == k
        if m.any():
            dk, j = tree.query(points[m]); d[m] = dk; t[m] = targets[k][j]
    return d, t


def _by_code(xyz, vcode):
    from scipy.spatial import cKDTree
    targets = {k: xyz[vcode == k] for k in np.unique(vcode)}
    return {k: cKDTree(v) for k, v in targets.items()}, targets


def fit_affine(points, code, xyz, vcode, iters=40, trim=80.0):
    """Affine (4, 3) mapping ``[points 1]`` onto the map voxels, code to matching code. Returns
    ``(M, placed, median residual mm)``."""
    trees, targets = _by_code(xyz, vcode)
    ks = [k for k in targets if (code == k).any()]
    X = np.c_[np.array([points[code == k].mean(0) for k in ks]), np.ones(len(ks))]
    M = np.linalg.lstsq(X, np.array([targets[k].mean(0) for k in ks]), rcond=None)[0]
    P1 = np.c_[points, np.ones(len(points))]
    for _ in range(iters):
        d, t = _nearest(P1 @ M, code, trees, targets)
        keep = d <= np.percentile(d, trim)
        M = np.linalg.lstsq(P1[keep], t[keep], rcond=None)[0]
    placed = P1 @ M
    return M, placed, float(np.median(_nearest(placed, code, trees, targets)[0]))


def _smooth(points, shift, w, sigma):
    from scipy.spatial import cKDTree
    T = cKDTree(points)
    S = T.sparse_distance_matrix(T, 3 * sigma, output_type='coo_matrix')
    W = np.exp(-0.5 * (S.data / sigma) ** 2) * w[S.col]
    num = w[:, None] * shift; den = w.copy()
    np.add.at(num, S.row, W[:, None] * shift[S.col]); np.add.at(den, S.row, W)
    return num / np.maximum(den, 1e-9)[:, None]


def refine(points, code, xyz, vcode, sigmas=(12.0, 8.0, 6.0), steps=6, max_shift=8.0):
    """Smooth shift of placed points onto the map (see the module text). Returns ``(points, median residual mm)``."""
    trees, targets = _by_code(xyz, vcode)
    q = np.array(points, dtype=np.float64)
    for s in sigmas:
        for _ in range(steps):
            d, t = _nearest(q, code, trees, targets)
            w = ((d <= max_shift) & (d <= np.percentile(d, 90))).astype(np.float64)
            q = q + _smooth(q, t - q, w, s)
    return q, float(np.median(_nearest(q, code, trees, targets)[0]))


def tree_in_mni(subject: str, refine_to_map: bool = True) -> dict:
    """A subject's traced tree in MNI RAS mm (Bravissima's SPM8 MNI152 grid).

    Returns ``dict(tree=Tree, side_consistent, flipped_by_authors, det_sign, residual_affine_mm, residual_mm,
    shift_median_mm, shift_max_mm)``. A subject whose map fails the side check is returned with
    ``side_consistent=False``, affine placement only and the tree's own codes: inspect it, do not use it
    (:func:`usable_subjects` leaves it out).
    """
    tree = read_swc(swc_path(subject))
    xyz, vcode = map_voxels(subject)
    side = side_consistent(xyz, vcode)
    M, placed, res_aff = fit_affine(tree.points, tree.code, xyz, vcode)
    out = {'side_consistent': side, 'flipped_by_authors': subject in flipped_by_authors(),
           'det_sign': int(np.sign(np.linalg.det(M[:3]))), 'residual_affine_mm': res_aff}
    q, res = placed, res_aff
    if refine_to_map and side:
        q, res = refine(placed, tree.code, xyz, vcode)
    shift = np.linalg.norm(q - placed, axis=1)
    out.update(tree=Tree(q, tree.radius, tree.code, tree.parent), residual_mm=res,
               shift_median_mm=float(np.median(shift)), shift_max_mm=float(shift.max()))
    return out


def usable_subjects():
    """Subjects with a map, a traced tree and a map that passes the side check (41 of 43 with the 2017 release)."""
    out = []
    for s in subject_ids():
        try:
            swc_path(s)
        except FileNotFoundError:
            continue
        if side_consistent(*map_voxels(s)):
            out.append(s)
    return out
