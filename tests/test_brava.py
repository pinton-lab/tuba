"""Tests for tuba.atlases.brava (BraVa traced arteries placed through Bravissima's MNI maps).

The parsing / fitting / fetcher / manifest tests run everywhere on synthetic data. The data-backed tests need
``python -m tuba.data.fetch_vessels --datasets brava bravissima --source-dir <dir with bravissima/OHBM2017Spm.zip>``
and self-skip otherwise.

Run from the TUBA project root:
    PYTHONPATH=src pytest tests/test_brava.py -v
"""
from __future__ import annotations

import io
import os
import sys
import zipfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TUBA_SRC = os.path.join(HERE, '..', 'src')
if TUBA_SRC not in sys.path:
    sys.path.insert(0, TUBA_SRC)

from tuba.atlases import brava as br


def _toy_tree(rng):
    """A small tree: trunk (tag 0) + six branches with the BraVa tags, as SWC rows."""
    rows, nid = [], 1
    rows.append((nid, 0, 0.0, 0.0, 0.0, 1.2, -1)); root = nid; nid += 1
    for tag, (dx, dy) in {2: (-1, 2), 5: (1, 2), 3: (-3, 0), 4: (3, 0), 6: (-1, -2), 7: (1, -2)}.items():
        par = root
        for k in range(1, 30):
            p = np.array([dx * 3.0 * k, dy * 3.0 * k, 5.0 * np.sin(k / 4.0)]) + rng.normal(0, 0.3, 3)
            rows.append((nid, tag, *p, 0.6, par)); par = nid; nid += 1
    return rows


def _write_swc(rows, path):
    with open(path, 'w') as f:
        f.write('# toy\n')
        f.writelines(' '.join(str(v) for v in r) + '\n' for r in rows)


def _voxelize(points, code, parent, A, t):
    """Map points by x -> A x + t and mark 1 mm voxels along every segment (as a map would)."""
    q = points @ A.T + t
    vox, vc = [], []
    for i in np.flatnonzero(parent >= 0):
        a, b = q[parent[i]], q[i]
        for s in np.linspace(0, 1, 12):
            vox.append(np.rint(a + s * (b - a))); vc.append(code[i])
    vox, idx = np.unique(np.array(vox), axis=0, return_index=True)
    return vox, np.array(vc)[idx]


def test_read_swc_tags_and_parents(tmp_path):
    rows = _toy_tree(np.random.default_rng(0))
    p = tmp_path / 't.swc'; _write_swc(rows, p)
    t = br.read_swc(p)
    assert t.points.shape == (len(rows), 3)
    assert t.code[0] == 1                                  # SWC tag 0 -> map code 1
    assert set(np.unique(t.code)) == {1, 2, 3, 4, 5, 6, 7}
    assert t.parent[0] == -1 and (t.parent[1:] >= 0).all()
    assert t.segments().shape == (len(rows) - 1, 2, 3)
    assert 800 < t.length_mm() < 2000


def test_code_key_left_right():
    for l, r in br.LEFT_RIGHT_PAIRS:
        assert br.CODES[l][0] == br.CODES[r][0]
        assert br.CODES[l][1] == 'left' and br.CODES[r][1] == 'right'


def test_side_check_on_mirrored_map():
    xyz = np.array([[-30.0, 0, 0], [30, 0, 0], [-50, 0, 0], [50, 0, 0], [-20, -60, 0], [20, -60, 0], [0, 0, -20]])
    code = np.array([2, 5, 3, 4, 6, 7, 1])
    assert br.side_consistent(xyz, code)
    assert not br.side_consistent(xyz * [-1, 1, 1], code)   # a flipped image with the codes kept


def test_affine_fit_recovers_a_mirrored_placement(tmp_path):
    rng = np.random.default_rng(1)
    rows = _toy_tree(rng); p = tmp_path / 't.swc'; _write_swc(rows, p)
    t = br.read_swc(p)
    A = np.diag([-1.1, 1.05, 1.12]) @ np.array([[np.cos(0.1), -np.sin(0.1), 0], [np.sin(0.1), np.cos(0.1), 0], [0, 0, 1]])
    xyz, vc = _voxelize(t.points, t.code, t.parent, A, np.array([4.0, -7.0, 12.0]))
    M, _placed, res = br.fit_affine(t.points, t.code, xyz, vc)
    assert np.sign(np.linalg.det(M[:3])) == -1                # the mirror is found
    assert res < 0.8                                          # rounding to 1 mm voxels alone gives about 0.6 mm
    assert np.allclose(M[:3].T, A, atol=0.06)                 # closest points slide a little along lines
    assert np.allclose(M[3], [4.0, -7.0, 12.0], atol=0.5)


def _dense(points, parent, n=20):
    m = parent >= 0
    a, b = points[parent[m]], points[m]
    s = np.linspace(0, 1, n)[None, :, None]
    return (a[:, None, :] + s * (b - a)[:, None, :]).reshape(-1, 3)


def test_refine_recovers_the_vessel_course(tmp_path):
    """Against known truth: the refined tree lies on the true vessel curve (points may slide along a vessel,
    which a closest-point fit cannot see; the course is what matters), and a correct placement stays put."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(2)
    rows = _toy_tree(rng); p = tmp_path / 't.swc'; _write_swc(rows, p)
    t = br.read_swc(p)
    bent = t.points + np.c_[3.0 * np.sin(t.points[:, 1] / 25.0), np.zeros(len(t.points)), 2.0 * np.cos(t.points[:, 0] / 30.0)]
    xyz, vc = _voxelize(bent, t.code, t.parent, np.eye(3), np.zeros(3))
    _, placed, res_aff = br.fit_affine(t.points, t.code, xyz, vc)
    q, res = br.refine(placed, t.code, xyz, vc)
    truth = cKDTree(_dense(bent, t.parent))

    def to_curve(P):
        return np.median(truth.query(_dense(P, t.parent))[0])

    assert res < res_aff
    assert to_curve(q) < 0.6                                  # measured 0.4 mm
    assert to_curve(placed) > 1.2                             # measured 1.6 mm
    q0, _ = br.refine(bent, t.code, xyz, vc)                  # already right: small drift only
    assert np.median(np.linalg.norm(q0 - bent, axis=1)) < 0.6


def test_fetcher_lists_brava_and_bravissima():
    from tuba.data import fetch_vessels as fv
    it = fv.DATASETS['brava'][0]
    rows = fv._read_files_manifest(it)                        # verifies the shipped manifest's own hash
    assert len(rows) == 61 and all(n.endswith('_ColorCoded.CNG.swc') for _, n in rows)
    assert len({h for h, _ in rows}) == 61
    bv = fv.DATASETS['bravissima'][0]
    assert bv['manual'] and bv['flat'] and 'Brava43Subs.zip' in bv['nested']
    assert 'brava' not in fv.DEFAULT_DATASETS and 'bravissima' not in fv.DEFAULT_DATASETS


def test_flat_and_nested_extraction_stay_safe(tmp_path):
    from tuba.data import fetch_vessels as fv
    assert fv._member_relpath('README_43_2017.txt', strip_top=False) == 'README_43_2017.txt'
    assert fv._member_relpath('README_43_2017.txt') is None   # default still wants a top folder
    assert fv._member_relpath('../srcgX.nii', strip_top=False) is None
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as z:
        z.writestr('srcgBG0001.nii', b'g'); z.writestr('srcbBG0001.nii', b'skip')
        z.writestr('../evil.nii', b'no'); z.writestr('run.sh', b'no')
    outer = tmp_path / 'OHBM.zip'
    with zipfile.ZipFile(outer, 'w') as z:
        z.writestr('README_43_2017.txt', b'r'); z.writestr('norman.m', b'skip')
        z.writestr('Brava43Subs.zip', inner.getvalue())
    dest = tmp_path / 'out'; dest.mkdir()
    a, _ = fv._extract(str(outer), ['README_43_2017.txt'], str(dest), strip_top=False)
    b, _ = fv._extract_nested(str(outer), {'Brava43Subs.zip': ['srcg*.nii']}, str(dest))
    assert (a, b) == (1, 1)
    assert sorted(p.name for p in dest.rglob('*') if p.is_file()) == ['README_43_2017.txt', 'srcgBG0001.nii']
    assert not (tmp_path / 'evil.nii').exists()


def test_manifest_entries_cite_both_sources():
    from tuba import data
    s = data.get('atlas.vessels_brava')
    assert 'Wright' in s.citation and 'cng.gmu.edu/brava' in s.citation and 'attribution' in s.license
    assert s.n_specimens == 61
    s = data.get('atlas.vessels_bravissima')
    assert 'Herron' in s.citation and 'Wright' in s.citation and 'attribution' in s.license
    assert s.n_specimens == 43 and 'browser' in s.auth_required


# ---------------------------------------------------------------------------
# Data-backed
# ---------------------------------------------------------------------------
_HAVE = (os.path.exists(os.path.join(br.bravissima_dir(), 'subjectsF.txt'))
         and os.path.isdir(br.brava_dir()))
needs_data = pytest.mark.skipif(not _HAVE, reason='BraVa / Bravissima not staged')


@needs_data
def test_usable_subjects_drop_exactly_the_flipped_maps():
    ids = br.subject_ids()
    use = br.usable_subjects()
    assert len(ids) == 43 and len(use) == 41
    assert set(ids) - set(use) == {'BG0022', 'BH0005'}
    assert {'BG0022', 'BH0005'} <= br.flipped_by_authors()


@needs_data
@pytest.mark.parametrize('subject', ['BG0002', 'BH0036', 'BH0018'])
def test_tree_lands_on_its_map(subject):
    r = br.tree_in_mni(subject)
    assert r['side_consistent'] and r['det_sign'] == -1
    assert r['residual_affine_mm'] < 2.5
    assert r['residual_mm'] < 0.4
    assert r['shift_max_mm'] < 10.0
    t = r['tree']
    assert 5000 < t.length_mm() < 10000
    for l, rr in br.LEFT_RIGHT_PAIRS:                        # left trees at lower MNI x
        assert t.points[t.code == l, 0].mean() < t.points[t.code == rr, 0].mean()


@needs_data
def test_flipped_subject_is_flagged():
    r = br.tree_in_mni('BG0022')
    assert not r['side_consistent'] and r['det_sign'] == 1


def _have_halle_registration():
    try:
        from tuba.species import human
    except ImportError:
        return False
    return _HAVE and os.path.exists(human.INV_TXT_PATH) and os.path.exists(human.HALLE_CT_1MM)


@pytest.mark.skipif(not _have_halle_registration(), reason='BraVa or the saved MNI -> Halle registration missing')
def test_tree_on_the_halle_skull():
    import nibabel as nib

    from tuba.species import human
    r = human.brava_tree_in_halle('BG0002')
    t = r['tree']
    assert np.isfinite(t.points).all() and 5000 < t.length_mm() < 10000
    img = nib.load(human.HALLE_CT_1MM)                         # every point inside the Halle CT field of view
    ijk = (np.linalg.inv(img.affine) @ np.c_[t.points, np.ones(len(t.points))].T)[:3].T
    assert ((ijk > -0.5) & (ijk < np.array(img.shape) - 0.5)).all()
