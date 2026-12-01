"""Tests for the cerebral-vessel atlas binding (tuba.atlases.vessels).

The catalogue / label-table / manifest / fetcher-safety / slab-grid
tests run everywhere (no data needed), as do the target-table tests
that use a synthetic ``vessel_targets.json``. The vessel target
coordinates are derived from TopBrain (non-commercial) and are not
stored in the repository, so the tests of their values, the loader
tests and the target-geometry tests need the staged atlases and
self-skip when they are absent (``python -m tuba.data.fetch_vessels``; the named-segment
tests additionally need ``docs/human/build_vessel_labels.py`` and the
MNI152 template).

Run from the TUBA project root:
    PYTHONPATH=src pytest tests/test_vessels.py -v
"""
from __future__ import annotations

import os
import sys
import zipfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TUBA_SRC = os.path.join(HERE, '..', 'src')
if TUBA_SRC not in sys.path:
    sys.path.insert(0, TUBA_SRC)

from tuba.atlases import vessels as vs  # noqa: E402

# Left/right mirror tolerance (mm) for |x_L + x_R|, |y_L - y_R|,
# |z_L - z_R| of the paired targets. The vessels are not mirror images
# and n = 25, so the tolerance scales with the segment's variability.
SYMMETRY_TOL_MM = {'ICA': 5.0, 'MCA_M1': 5.0, 'ACA_A1A2': 5.0,
                   'PCA_P1P2': 5.0, 'MCA_M2': 8.0, 'MCA_M3': 10.0,
                   'BVR': 6.0}
MIDLINE_TOL_MM = 4.0          # |x| of BA / VoG / StS / ICVs / SSS
BRAIN_MASK_MARGIN_MM = 4.0    # SSS / ICA run along the mask boundary


# ---------------------------------------------------------------------------
# No-data tests
# ---------------------------------------------------------------------------
def test_layer_catalogue_keeps_arteries_and_veins_apart():
    assert {'artery_probability', 'artery_radius', 'artery_density',
            'vein_density', 'named_arteries',
            'named_veins'} <= set(vs.LAYERS)
    for key, layer in vs.LAYERS.items():
        assert layer.key == key
        assert layer.kind in ('artery', 'vein')
        assert layer.license and layer.citation and layer.producer
    art = {v.relpath for v in vs.available_layers('artery')}
    vein = {v.relpath for v in vs.available_layers('vein')}
    assert art and vein and not (art & vein)      # never one merged file
    assert vs.NAMED_PROB_FILES['artery'] != vs.NAMED_PROB_FILES['vein']
    with pytest.raises(KeyError):
        vs.get_layer('vessels')


def test_licences_are_separable():
    """The CC0 layers must be usable alone: they may not live in the
    TopBrain-derived directory, and every TopBrain-derived layer must
    say it is non-commercial."""
    for layer in vs.LAYERS.values():
        derived = layer.relpath.startswith('derived_topbrain/')
        if layer.license.startswith('CC0'):
            assert layer.relpath.startswith('mouches_forkert/')
        assert derived == ('non-commercial' in layer.license)


def test_topbrain_label_table():
    L = vs.TOPBRAIN_LABELS
    assert sorted(L) == list(range(1, 49))
    veins = sorted(k for k, v in L.items() if v[1] == 'vein')
    assert veins == [35, 36, 37, 38, 39, 40]
    assert all(L[k][2] == ('ct',) for k in veins)
    assert all(L[k][2] == ('mr',) and L[k][1] == 'artery'
               for k in range(41, 49))
    assert L[5][0] == 'R-M1' and L[7][0] == 'L-M1'
    # MRA numbers its extracranial arteries 35-42; CTA uses 35-40 for veins
    assert vs.topbrain_native_id(41, 'mr') == 35
    assert vs.topbrain_native_id(48, 'mr') == 42
    assert vs.topbrain_native_id(40, 'ct') == 40
    with pytest.raises(ValueError):
        vs.topbrain_native_id(40, 'mr')      # SSS is not labelled on MRA
    for table in (vs.TOPBRAIN_PARENTS, vs.TOPBRAIN_CHILDREN):
        for k, rel in table.items():
            assert k in L and all(r in L for r in rel)
            assert all(L[r][1] == L[k][1] for r in rel)   # no artery<->vein


def test_segment_name_aliases():
    for alias in ('L-M1', 'M1_left', 'M1_L', 'left M1', 'l-m1'):
        assert vs.segment_id(alias) == 7
    assert vs.segment_id('R-M2') == 17
    assert vs.segment_id('SSS') == 40 and vs.segment_kind('SSS') == 'vein'
    assert vs.segment_kind('BA') == 'artery'
    assert vs.target_key('L-M1') == 'MCA_M1_left'
    assert vs.target_key('BA') == 'BA'
    with pytest.raises(KeyError):
        vs.segment_id('M9_left')


def _targets_json():
    return os.path.join(vs.topbrain_derived_dir(), 'vessel_targets.json')


def _need_targets():
    if not os.path.exists(_targets_json()):
        pytest.skip(f'not built: {_targets_json()} '
                    f'(docs/human/build_vessel_labels.py)')


def _fake_targets(tmp_path, monkeypatch):
    """A synthetic vessel_targets.json (made-up coordinates) in an empty
    vessel dir, in the format the builder writes."""
    import json
    targets = {}
    for i, seg in enumerate(vs.PRIMARY_SEGMENTS):
        x = -10.0 - i if seg.startswith('L-') else (
            10.0 + i if seg.startswith('R-') else 0.0)
        pt = lambda dz: dict(mean=[x, 1.04, 2.0 + dz], sd_xyz=[1, 2, 2],
                             sd_3d=3.04, n=7)
        targets[seg] = dict(id=vs.segment_id(seg), name=seg, n_patients=7,
                            centroid=pt(0), proximal=pt(-5), distal=pt(5))
    d = tmp_path / 'derived_topbrain'
    d.mkdir()
    (d / 'vessel_targets.json').write_text(json.dumps(dict(targets=targets)))
    monkeypatch.setenv('TUBA_HUMAN_VESSEL_DIR', str(tmp_path))


def test_repository_holds_no_topbrain_coordinates():
    """The target coordinates inherit the TopBrain non-commercial terms
    and must come from the local build, not from the (MIT) source."""
    assert 'VESSEL_TARGETS' not in vars(vs)
    assert 'VESSEL_TARGET_SPREAD_MM' not in vars(vs)


def test_targets_need_the_local_build(tmp_path, monkeypatch):
    monkeypatch.setenv('TUBA_HUMAN_VESSEL_DIR', str(tmp_path))
    for call in (vs.vessel_targets, vs.vessel_target_spread,
                 lambda: vs.target_ras('L-M1'),
                 lambda: vs.VESSEL_TARGETS):
        with pytest.raises(FileNotFoundError, match='build_vessel_labels'):
            call()
    from tuba.species import human
    with pytest.raises(KeyError, match='build_vessel_labels'):
        human.place_on_skull(target_name='MCA_M1_left', scalp_site='F7')


def test_target_table_from_builder_json(tmp_path, monkeypatch):
    _fake_targets(tmp_path, monkeypatch)
    T, sp = vs.vessel_targets(), vs.vessel_target_spread()
    assert T == vs.VESSEL_TARGETS and sp == vs.VESSEL_TARGET_SPREAD_MM
    assert set(T) == set(sp)
    for seg in vs.PRIMARY_SEGMENTS:
        key = vs.target_key(seg)
        for suffix in ('', '_proximal', '_distal'):
            assert key + suffix in T, key + suffix
    assert T['MCA_M1_left'][1:] == (1.0, 2.0)        # rounded to 0.1 mm
    assert sp['MCA_M1_left'] == (3.0, 7)
    for side in ('left', 'right'):
        k = f'ICA_terminus_{side}'
        assert T[k] == T[k + '_distal'] == T[f'ICA_{side}_distal']
        assert T[k + '_proximal'] == T[f'ICA_{side}']
    assert vs.target_ras('L-M1') == T['MCA_M1_left']
    with pytest.raises(KeyError):
        vs.target_ras('no_such_vessel')


def test_vessel_targets_form_and_coverage():
    """Same form as ANATOMICAL_TARGETS_MNI (name -> 3-tuple, MNI RAS mm),
    with centroid / proximal / distal for every primary segment."""
    _need_targets()
    T = vs.vessel_targets()
    SP = vs.vessel_target_spread()
    assert T, 'vessel targets are empty'
    for name, xyz in T.items():
        assert isinstance(name, str) and len(xyz) == 3
        assert all(np.isfinite(float(v)) for v in xyz)
        assert max(abs(float(v)) for v in xyz) < 120
    for seg in vs.PRIMARY_SEGMENTS:
        key = vs.target_key(seg)
        for suffix in ('', '_proximal', '_distal'):
            assert key + suffix in T, key + suffix
        assert key in SP
        sd, n = SP[key]
        assert sd > 0 and 2 <= n <= 25
    for side in ('left', 'right'):
        k = f'ICA_terminus_{side}'
        assert T[k] == T[k + '_distal'] == T[f'ICA_{side}_distal']
    assert vs.target_ras('L-M1') == T['MCA_M1_left']
    assert (vs.target_ras('MCA_M1_left_proximal')
            == T['MCA_M1_left_proximal'])


def test_vessel_target_names_do_not_shadow_anatomical_targets(
        tmp_path, monkeypatch):
    """'M1_left' is the primary motor cortex in the anatomical table;
    the MCA segment must live under a different key, and the placement
    helper must keep resolving 'M1_left' to the cortex."""
    from tuba.atlases.mni152 import ANATOMICAL_TARGETS_MNI
    _fake_targets(tmp_path, monkeypatch)
    T = vs.vessel_targets()
    assert not set(T) & set(ANATOMICAL_TARGETS_MNI)
    assert 'M1_left' in ANATOMICAL_TARGETS_MNI
    assert 'M1_left' not in T
    from tuba.species import human
    assert human.ATLAS.target_ras('M1_left') == (-37, -21, 58)


def test_vessel_targets_left_right_symmetry():
    _need_targets()
    T = vs.vessel_targets()
    for stem, tol in SYMMETRY_TOL_MM.items():
        L, R = np.array(T[f'{stem}_left']), np.array(T[f'{stem}_right'])
        assert L[0] < 0 < R[0], f'{stem}: left must be x<0, right x>0'
        mirror = np.abs([L[0] + R[0], L[1] - R[1], L[2] - R[2]])
        assert mirror.max() <= tol, (stem, mirror)
    for mid in ('BA', 'VoG', 'StS', 'ICVs', 'SSS'):
        assert abs(T[mid][0]) <= MIDLINE_TOL_MM, (mid, T[mid])
    # the between-patient spread is wide for the distal MCA and must be
    # reported as such, not hidden
    sp = vs.vessel_target_spread()
    assert sp['MCA_M3_left'][0] > sp['MCA_M1_left'][0]
    assert sp['MCA_M3_right'][0] > sp['MCA_M1_right'][0]
    assert sp['MCA_M3_left_distal'][0] > 15       # mm; do not tighten


def test_m1_runs_laterally_from_the_carotid_terminus():
    _need_targets()
    T = vs.vessel_targets()
    for side, sgn in (('left', -1), ('right', 1)):
        prox = np.array(T[f'MCA_M1_{side}_proximal'])
        dist = np.array(T[f'MCA_M1_{side}_distal'])
        assert sgn * (dist[0] - prox[0]) > 8          # lateral run
        assert 10 < np.linalg.norm(dist - prox) < 35  # chord, mm
        term = np.array(T[f'ICA_terminus_{side}'])
        assert np.linalg.norm(term - prox) < 6


def test_manifest_entries():
    from tuba import data
    want = {
        'atlas.vessels_mouches_forkert': 'CC0',
        'atlas.vessels_braincharter': 'GPL-3.0',
        'atlas.vessels_braincharter_regional': 'GPL-3.0',
        'atlas.vessels_topbrain': 'non-commercial',
        'atlas.vessels_topcow_centerlines': 'CC-BY-NC',
    }
    for key, lic in want.items():
        s = data.get(key)
        assert lic in s.license, (key, s.license)
        assert s.fetcher_script == 'src/tuba/data/fetch_vessels.py'
        assert s.citation and s.source_url and s.blob_urls
        assert s.sha256 or s.archive_sha256
    assert data.get('atlas.vessels_topbrain').n_specimens == 25


def test_fetcher_urls_and_hashes_match_manifest():
    from tuba import data
    from tuba.data import fetch_vessels as fv
    key = {'mouches_forkert': 'atlas.vessels_mouches_forkert',
           'braincharter': 'atlas.vessels_braincharter',
           'braincharter_regional': 'atlas.vessels_braincharter_regional',
           'topbrain': 'atlas.vessels_topbrain',
           'topcow_centerlines': 'atlas.vessels_topcow_centerlines',
           'brava': 'atlas.vessels_brava',
           'bravissima': 'atlas.vessels_bravissima'}
    assert set(fv.DATASETS) == set(key)
    for ds, items in fv.DATASETS.items():
        s = data.get(key[ds])
        hashes = {s.sha256, s.archive_sha256} | {
            c['sha256'] for c in s.companion_files}
        for it in items:
            assert it['url'] in s.blob_urls
            assert it['sha256'] in hashes


def test_fetcher_rejects_unsafe_archive_members(tmp_path):
    from tuba.data import fetch_vessels as fv
    assert fv._member_relpath('rel/../../etc/passwd') is None
    assert fv._member_relpath('/abs/x.nii.gz') is None
    assert fv._member_relpath('__MACOSX/rel/._x.nii.gz') is None
    assert fv._member_relpath('rel/tool.exe') is None
    assert fv._member_relpath('rel/run.sh') is None
    assert fv._member_relpath('rel/sub/x.nii.gz') == 'sub/x.nii.gz'
    z = tmp_path / 'a.zip'
    with zipfile.ZipFile(z, 'w') as zf:
        zf.writestr('rel/mean_Ved_ToF_Thresh.nii.gz', b'ok')
        zf.writestr('rel/CAT_big.nii.gz', b'skip-by-pattern')
        zf.writestr('rel/evil.sh', b'#!/bin/sh')
        zf.writestr('rel/../../escape.nii.gz', b'no')
        zf.writestr('__MACOSX/rel/._mean_Ved_x.nii.gz', b'no')
    dest = tmp_path / 'out'
    dest.mkdir()
    n_new, _ = fv._extract(str(z), ['mean_Ved_*.nii.gz'], str(dest))
    assert n_new == 1
    found = sorted(p.name for p in tmp_path.rglob('*') if p.is_file())
    assert found == ['a.zip', 'mean_Ved_ToF_Thresh.nii.gz']


def test_missing_layer_points_at_the_fetcher(tmp_path, monkeypatch):
    monkeypatch.setenv('TUBA_HUMAN_VESSEL_DIR', str(tmp_path))
    with pytest.raises(FileNotFoundError, match='fetch_vessels'):
        vs.artery_probability()
    with pytest.raises(FileNotFoundError, match='build_vessel_labels'):
        vs.segment_probability('L-M1')


def test_vessel_slab_grid_matches_acoustic_slab():
    """A layer sampled with sample_volume_in_slab lands on the same grid
    as c / rho from sample_slab_world_mm."""
    from tuba.core import slab
    n = 40
    axes = tuple(np.arange(n, dtype=float) for _ in range(3))
    g = np.meshgrid(*axes, indexing='ij')
    skull = (1000.0 * g[2]).astype(np.float32)        # intensity = 1000 z
    layer = (g[0] + 2 * g[1] + 3 * g[2]).astype(np.float32)
    apex, beam = (20.0, 20.0, 5.0), (0.0, 0.0, 1.0)
    size, dx = (0.010, 0.008, 0.020), 0.5e-3
    ramp = slab.IntensityToAcousticRamp(i_low=0.0, i_high=40000.0)
    c, rho, dz, frame = slab.sample_slab_world_mm(
        skull, axes, apex, beam, size, dx, ramp, verbose=False)
    v = slab.sample_volume_in_slab(layer, axes, apex, beam, size, dx)
    assert v.shape == c.shape
    pts = slab.slab_points_world_mm(apex, beam, size, dx)
    np.testing.assert_allclose(
        v, pts[..., 0] + 2 * pts[..., 1] + 3 * pts[..., 2], atol=1e-3)
    # c encodes z through the ramp -> same depth coordinate as the layer grid
    z_from_c = (c - ramp.c_water) / (ramp.c_bone_max - ramp.c_water) * 40.0
    np.testing.assert_allclose(z_from_c, pts[..., 2], atol=1e-2)
    lab = slab.sample_volume_in_slab((layer > 100).astype(np.uint8), axes,
                                     apex, beam, size, dx, method='nearest')
    assert lab.dtype == np.uint8 and set(np.unique(lab)) <= {0, 1}


# ---------------------------------------------------------------------------
# Data-backed tests (self-skip)
# ---------------------------------------------------------------------------
def _need(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        pytest.skip(f'not staged: {missing[0]} '
                    f'(python -m tuba.data.fetch_vessels)')


def _mni_brain_mask():
    from tuba.species import human
    _need(human.ATLAS.brain_mask_path)
    import nibabel as nib
    img = nib.load(human.ATLAS.brain_mask_path)
    return np.asanyarray(img.dataobj) > 0.5, img.affine


NATIVE = {
    'artery_probability': ((364, 436, 364), 0.5),
    'artery_radius': ((364, 436, 364), 0.5),
    'artery_radius_sd': ((364, 436, 364), 0.5),
    'artery_density': ((252, 312, 268), 0.6),
    'vein_density': ((252, 312, 268), 0.6),
}


@pytest.mark.parametrize('key', sorted(NATIVE))
def test_loader_shapes_and_affines(key):
    _need(vs.get_layer(key).path)
    vol, aff = vs.load_layer(key)
    shape, pitch = NATIVE[key]
    assert vol.shape == shape and vol.dtype == np.float32
    assert aff.shape == (4, 4)
    np.testing.assert_allclose(np.abs(np.diag(aff)[:3]), pitch, atol=1e-4)
    assert np.isfinite(vol).all() and vol.min() >= 0
    if 'radius' in key:
        assert 1.0 < vol.max() < 6.0             # mm
    else:
        assert 0.5 < vol.max() <= 1.0 + 1e-6     # fractions, not percent
    # the grid's world bounding box must contain the brain
    lo = aff @ [0, 0, 0, 1]
    hi = aff @ [*(np.array(shape) - 1), 1]
    assert (np.minimum(lo, hi)[:3] < [-65, -100, -45]).all()
    assert (np.maximum(lo, hi)[:3] > [65, 70, 75]).all()


def test_template_grid_resampling():
    _need(vs.get_layer('artery_probability').path,
          vs.get_layer('vein_density').path)
    for fn in (vs.artery_probability, vs.vein_density):
        vol, aff = fn(grid='template')
        assert vol.shape == vs.TEMPLATE_SHAPE
        np.testing.assert_allclose(aff, np.array(vs.TEMPLATE_AFFINE))
    # the template grid is the grid of TUBA's MNI152 2009a mask
    mask, maff = _mni_brain_mask()
    assert mask.shape == vs.TEMPLATE_SHAPE
    np.testing.assert_allclose(maff, np.array(vs.TEMPLATE_AFFINE))
    # arteries: the basilar ridge is on the midline in front of the pons
    art, aff = vs.artery_probability(grid='template')
    inv = np.linalg.inv(aff)
    lo = np.rint(inv @ [-10, -32, -42, 1]).astype(int)[:3]
    hi = np.rint(inv @ [10, -8, -18, 1]).astype(int)[:3]
    sub = art[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy()
    sub[sub < 0.1] = 0
    x = (np.arange(lo[0], hi[0]) + aff[0, 3])
    cx = float((sub.sum((1, 2)) * x).sum() / sub.sum())
    assert abs(cx) < 2.0, cx


def test_named_maps_and_targets_inside_brain():
    art = vs.get_layer('named_arteries').path
    vein = vs.get_layer('named_veins').path
    _need(art, vein, _targets_json())
    T = vs.vessel_targets()
    mask, maff = _mni_brain_mask()
    from scipy import ndimage as ndi
    near = ndi.distance_transform_edt(~mask) <= BRAIN_MASK_MARGIN_MM
    inv = np.linalg.inv(maff)
    for seg in vs.PRIMARY_SEGMENTS:
        key = vs.target_key(seg)
        for suffix in ('', '_distal'):
            if seg.endswith('ICA') and suffix == '':
                continue        # ICA centroid is in the carotid siphon
            i, j, k = np.rint(inv @ [*T[key + suffix], 1]
                              ).astype(int)[:3]
            assert near[i, j, k], f'{key + suffix} outside the brain mask'
    a, aaff = vs.named_labels('artery')
    v, vaff = vs.named_labels('vein')
    assert a.shape == v.shape == vs.TEMPLATE_SHAPE
    np.testing.assert_allclose(aaff, np.array(vs.TEMPLATE_AFFINE))
    art_ids = set(np.unique(a)) - {0}
    vein_ids = set(np.unique(v)) - {0}
    assert art_ids and vein_ids
    assert all(vs.TOPBRAIN_LABELS[int(i)][1] == 'artery' for i in art_ids)
    assert all(vs.TOPBRAIN_LABELS[int(i)][1] == 'vein' for i in vein_ids)
    # per-segment probability: M1 peaks near its target, on its own side
    for seg in ('L-M1', 'R-M1'):
        p, paff = vs.segment_probability(seg)
        assert p.shape == vs.TEMPLATE_SHAPE and 0.2 < p.max() <= 1.0
        idx = np.argwhere(p >= 0.1)
        w = p[tuple(idx.T)]
        cen = (paff[:3, :3] @ (idx * w[:, None]).sum(0) / w.sum()
               + paff[:3, 3])
        assert np.linalg.norm(cen - vs.target_ras(seg)) < 5.0
        assert vs.segment_mask(seg, 0.1)[0].sum() == len(idx)


def test_named_m1_agrees_with_the_cc0_artery_atlas():
    """Independent cross-check: the TopBrain-derived M1 targets (2009a
    template) must land on the Mouches artery ridge (FSL-MNI grid)."""
    _need(vs.get_layer('artery_probability').path, _targets_json())
    art, aff = vs.artery_probability()
    inv = np.linalg.inv(aff)
    T = vs.vessel_targets()
    for side in ('left', 'right'):
        c = np.array(T[f'MCA_M1_{side}'])
        i, j, k = np.rint(inv @ [*c, 1]).astype(int)[:3]
        r = 6                                        # 3 mm at 0.5 mm
        assert art[i - r:i + r + 1, j - r:j + r + 1,
                   k - r:k + r + 1].max() > 0.3
