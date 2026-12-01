"""Left/right frame of the Halle skull (issue #11): storage is RAS; old caches are refused and migrated in place.

No-data tests run everywhere (a tiny synthetic cache in a temp folder). The data-backed check needs a migrated
Halle cache and skips otherwise.

    PYTHONPATH=src pytest tests/test_halle_frame.py -v
"""
from __future__ import annotations

import importlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TUBA_SRC = os.path.join(HERE, '..', 'src')
if TUBA_SRC not in sys.path:
    sys.path.insert(0, TUBA_SRC)


def _human(monkeypatch, reg_dir):
    monkeypatch.setenv('TUBA_HUMAN_REG_DIR', str(reg_dir))
    from tuba.species import human
    return importlib.reload(human)


def test_affine_is_ras_and_legacy_mm_is_the_same_frame():
    from tuba.species import human
    a = human.halle_affine_to_ras(0.125)
    assert np.allclose(np.diag(a), [0.125, 0.125, 0.125, 1.0]) and np.linalg.det(a[:3, :3]) > 0
    p = np.array([[100.0, 50.0, 75.0], [1.0, 2.0, 3.0]])
    assert np.allclose(human.nrrd_voxel_mm_to_halle_ras(p), p)
    assert np.allclose(human.halle_ras_to_nrrd_voxel_mm(p), p)


def test_point_warp_spells_out_inversion_for_mirrored_lists(monkeypatch, tmp_path):
    import ants

    from tuba.core import warp
    seen = {}

    def fake(dim, points, transformlist, whichtoinvert=None, verbose=False):
        seen['which'] = whichtoinvert
        return points
    monkeypatch.setattr(ants, 'apply_transforms_to_points', fake)
    plain = tmp_path / 'plain.txt'
    plain.write_text('/r/ants_syn_affine.mat\n/r/ants_syn_invwarp.nii.gz\n')
    warp.apply_transforms_to_points_atlas_to_subject_intensity([[0, 0, 0]], str(tmp_path), 'x', inv_txt_path=str(plain))
    assert seen['which'] is None                     # ANTs' own rule for [affine, warp]: unchanged behavior
    wrapped = tmp_path / 'wrapped.txt'
    wrapped.write_text('/r/flip_x.mat\n/r/ants_syn_affine.mat\n/r/ants_syn_invwarp.nii.gz\n/r/flip_x.mat\n')
    warp.apply_transforms_to_points_atlas_to_subject_intensity([[0, 0, 0]], str(tmp_path), 'x', inv_txt_path=str(wrapped))
    assert seen['which'] == [True, True, False, True]  # the mirrors are their own inverse


def _old_cache(reg):
    import nibabel as nib
    reg.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((6, 7, 8), np.float32), np.diag([-1.0, 1.0, 1.0, 1.0])), reg / 'halle_ct_1mm.nii.gz')
    nib.save(nib.Nifti1Image(np.ones((6, 7, 8), np.float32), np.diag([-1.0, 1.0, 1.0, 1.0])), reg / 'old_product.nii.gz')
    for name, lst in (('ants_syn_forward.txt', ['ants_syn_warp.nii.gz', 'ants_syn_affine.mat']),
                      ('ants_syn_inverse.txt', ['ants_syn_affine.mat', 'ants_syn_invwarp.nii.gz'])):
        (reg / name).write_text(''.join(f'{reg / t}\n' for t in lst))
    np.savez(reg / 'halle_outer_bone_surface.npz', verts=np.array([[-3.0, 1, 2]], np.float32),
             vertex_normals=np.array([[-1.0, 0, 0]], np.float32), frame=np.array('halle_ras_world_mm', dtype='<U32'))


def test_old_cache_is_refused_then_migrated_once(monkeypatch, tmp_path):
    import nibabel as nib
    reg = tmp_path / 'registration'
    _old_cache(reg)
    human = _human(monkeypatch, reg)
    with pytest.raises(RuntimeError, match='human_fix_frame'):
        human.check_halle_frame()
    from tuba.species import human_fix_frame as fix
    fix = importlib.reload(fix)
    assert fix.main([]) == 0
    assert nib.load(reg / 'halle_ct_1mm.nii.gz').affine[0, 0] > 0
    human.check_halle_frame()                                  # no longer refused
    for name in ('ants_syn_forward.txt', 'ants_syn_inverse.txt'):
        lst = (reg / name).read_text().split()
        assert len(lst) == 4 and os.path.basename(lst[0]) == os.path.basename(lst[-1]) == 'flip_x.mat'
    assert os.path.exists(reg / 'flip_x.mat')
    v, n = human._load_outer_bone_surface_world_mm()
    assert np.allclose(v, [[3.0, 1, 2]]) and np.allclose(n, [[1.0, 0, 0]])
    assert not (reg / 'old_product.nii.gz').exists()         # old-frame product moved to the backup
    marker = json.loads((reg / 'halle_frame.json').read_text())
    assert os.path.exists(os.path.join(marker['backup'], 'old_product.nii.gz'))
    before = (reg / 'ants_syn_forward.txt').read_text()
    assert fix.main([]) == 0 and (reg / 'ants_syn_forward.txt').read_text() == before   # second run: no-op


def test_flip_matrix_is_an_x_mirror(monkeypatch, tmp_path):
    import ants
    reg = tmp_path / 'r'
    _old_cache(reg)
    human = _human(monkeypatch, reg)
    from tuba.species import human_fix_frame as fix
    fix._write_flip(human.FLIP_X_MAT)
    tx = ants.read_transform(human.FLIP_X_MAT)
    assert np.allclose(tx.apply_to_point((3.0, -2.0, 5.0)), (-3.0, -2.0, 5.0))


_REG = os.environ.get('TUBA_HUMAN_REG_DIR', os.path.expanduser('~/.cache/tuba/human/registration'))


@pytest.mark.skipif(not os.path.exists(os.path.join(_REG, 'halle_frame.json')), reason='no migrated Halle cache')
def test_atlas_left_labels_land_left_of_right_labels():
    """Harvard-Oxford lateralized cortex warped onto the skull: MNI-left labels at lower Halle x than MNI-right ones,
    and the right side holds the trepanation (storage i 95-105 mm, x = i in the corrected frame)."""
    import ants
    import nibabel as nib

    from tuba.species import human
    human = importlib.reload(human)          # earlier tests reload it on temp folders
    ho = os.path.expanduser('~/nilearn_data/fsl/data/atlases/HarvardOxford/HarvardOxford-cortl-maxprob-thr25-1mm.nii.gz')
    if not os.path.exists(ho):
        pytest.skip('Harvard-Oxford not staged')
    with open(human.FWD_TXT_PATH) as f:
        fwd = [ln.strip() for ln in f if ln.strip()]
    w = ants.apply_transforms(fixed=ants.image_read(human.HALLE_CT_1MM), moving=ants.image_read(ho),
                              transformlist=fwd, interpolator='nearestNeighbor').numpy().astype(int)
    src = nib.load(ho); a = np.asarray(src.dataobj); ijk = np.argwhere(a > 0)
    x = ijk @ src.affine[0, :3] + src.affine[0, 3]; lab = a[tuple(ijk.T)]
    left = [k for k in np.unique(lab) if x[lab == k].mean() < 0]
    A = nib.load(human.HALLE_CT_1MM).affine; ij = np.argwhere(w > 0); xx = ij @ A[0, :3] + A[0, 3]; ll = w[tuple(ij.T)]
    xl, xr = xx[np.isin(ll, left)].mean(), xx[(ll > 0) & ~np.isin(ll, left)].mean()
    assert xl < xr and 95 > (xl + xr) / 2
