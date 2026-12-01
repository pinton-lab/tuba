"""One-time fix of a Halle cache written in the old mirrored left/right frame (issue #11).

    python -m tuba.species.human_fix_frame            # TUBA_HUMAN_REG_DIR or ~/.cache/tuba/human/registration
    python -m tuba.species.human_fix_frame --dry-run  # say what would change, change nothing

What it does, in ``REG_DIR``:

1. keeps the saved MNI -> Halle registration and wraps every transform list (``ants_syn_forward.txt`` /
   ``ants_syn_inverse.txt`` and the ``*_syn_fwd.txt`` / ``*_syn_inv.txt`` copies) in an x mirror on both ends
   (``flip_x.mat``): MNI point p -> M T(F p), F the mirror on the MNI side, M the one on the Halle side. The fit
   was made against the mirror image of the skull; with the MNI 2009a symmetric template that is the true fit seen
   in a mirror, so nothing is re-registered;
2. rewrites ``halle_ct_1mm.nii.gz`` with the corrected affine ``diag(+1, +1, +1)`` (same voxels);
3. relabels the outer-bone surface cache (x mirrored back, frame tag ``halle_ras_world_mm_v2``);
4. moves every other Halle-grid NIfTI in ``REG_DIR`` (MNI products warped in the old frame) to a backup folder and
   rebuilds the ones TUBA knows: MNI brain mask + T1 in Halle, the parcellations (``docs/human/warp_atlases.py``)
   and, when present, the vessel layers (``warp_vessels_to_halle``);
5. writes ``halle_frame.json`` and reports NIfTI files elsewhere in the Halle source folder that still carry the old
   affine (TUBA does not write them; their headers need the same x-sign change).

Everything replaced is first copied to ``REG_DIR/_mirrored_frame_backup_<time>/``. Running it twice does nothing
the second time.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import runpy
import shutil
import sys

import numpy as np

LISTS = ('ants_syn_forward.txt', 'ants_syn_inverse.txt', 'ants_syn_syn_fwd.txt', 'ants_syn_syn_inv.txt')


def _read_list(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def _write_flip(path):
    import ants
    tx = ants.create_ants_transform(transform_type='AffineTransform', dimension=3,
                                    matrix=np.diag([-1.0, 1.0, 1.0]), translation=(0.0, 0.0, 0.0),
                                    center=(0.0, 0.0, 0.0))
    ants.write_transform(tx, path)


def _halle_grid_products(reg_dir, shape):
    """NIfTI files in reg_dir on the Halle 1 mm grid, other than the CT and the transforms."""
    import nibabel as nib
    out = []
    for f in sorted(glob.glob(os.path.join(reg_dir, '*.nii*'))):
        b = os.path.basename(f)
        if b.startswith('ants_') or b == 'halle_ct_1mm.nii.gz' or b.endswith('_mni.nii.gz'):
            continue
        try:
            if tuple(nib.load(f).shape[:3]) == tuple(shape):
                out.append(f)
        except Exception as e:  # noqa: BLE001  unreadable: leave it, say so
            print(f'  skip {b}: {e}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    import nibabel as nib

    from tuba.species import human
    reg = human.REG_DIR
    ct = human.HALLE_CT_1MM
    print(f'Halle cache: {reg}')
    if not os.path.exists(ct):
        print('  no halle_ct_1mm.nii.gz: nothing to fix (a fresh build is written in the corrected frame)')
        return 0
    img = nib.load(ct)
    if img.affine[0, 0] > 0:
        print('  already in the corrected frame: nothing to do')
        return 0
    want_old = np.diag([-1.0, 1.0, 1.0, 1.0]) * np.array([abs(img.affine[0, 0])] * 3 + [1.0])
    if not np.allclose(img.affine, want_old):
        raise SystemExit(f'unexpected affine in {ct}:\n{img.affine}\nexpected diag(-v, v, v), zero origin. Not touching it.')
    lists = [os.path.join(reg, n) for n in LISTS if os.path.exists(os.path.join(reg, n))]
    for p in lists:
        lst = _read_list(p)
        if any(os.path.basename(t) == 'flip_x.mat' for t in lst):
            raise SystemExit(f'{p} already holds flip_x.mat but the CT is in the old frame: inconsistent cache, stopping.')
        if len(lst) != 2:
            raise SystemExit(f'{p}: expected 2 transforms, found {lst}. Not touching it.')
    if not any(os.path.basename(p) in ('ants_syn_forward.txt', 'ants_syn_syn_fwd.txt') for p in lists):
        raise SystemExit('no forward transform list found: run `python -m tuba.species.human register` instead.')
    products = _halle_grid_products(reg, img.shape)
    surf = [p for p in (human.OUTER_BONE_SURFACE,) if os.path.exists(p)]
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = os.path.join(reg, f'_mirrored_frame_backup_{stamp}')
    print('  plan:')
    print(f'    wrap {len(lists)} transform list(s) in x mirrors: {[os.path.basename(p) for p in lists]}')
    print(f'    rewrite the affine of halle_ct_1mm.nii.gz -> diag(+{abs(img.affine[0, 0])}, ...)')
    print(f'    relabel the surface cache: {[os.path.basename(p) for p in surf] or "none"}')
    print(f'    move {len(products)} warped Halle-grid product(s) to the backup and rebuild the known ones')
    print(f'    backup folder: {backup}')
    if args.dry_run:
        print('  dry run: nothing changed')
        return 0

    os.makedirs(backup)
    for p in lists + [ct] + surf:
        shutil.copy2(p, backup)
    # 1 transforms
    _write_flip(human.FLIP_X_MAT)
    for p in lists:
        lst = _read_list(p)
        with open(p, 'w') as f:
            f.write('\n'.join([human.FLIP_X_MAT] + lst + [human.FLIP_X_MAT]) + '\n')
    # 2 CT affine
    data = np.asanyarray(img.dataobj)
    new_aff = img.affine.copy(); new_aff[0, 0] = -new_aff[0, 0]
    nib.save(nib.Nifti1Image(data, new_aff, img.header), ct)
    # 3 surface
    for p in surf:
        z = dict(np.load(p))
        tag = str(z.get('frame', ''))
        if tag == 'halle_ras_world_mm':
            for k in ('verts', 'vertex_normals'):
                z[k] = (z[k] * np.array([-1.0, 1.0, 1.0])).astype(z[k].dtype)
        z['frame'] = np.array('halle_ras_world_mm_v2', dtype='<U32')
        np.savez(p, **z)
    # 4 products
    for p in products:
        shutil.move(p, os.path.join(backup, os.path.basename(p)))
    rebuilt, todo = [], []
    from tuba.core import warp
    moved = {os.path.basename(p) for p in products}
    for src, dst, interp in ((human.ATLAS.brain_mask_path, human.MNI_BRAIN_IN_HALLE, 'nearestNeighbor'),
                             (human.ATLAS.t1_path, human.MNI_T1_IN_HALLE, 'linear')):
        if os.path.basename(dst) in moved and os.path.exists(src):
            warp.warp_atlas_image_into_subject_via_fwd(
                atlas_volume_path=src, subject_reference_path=ct, reg_dir=reg, prefix=human.SYN_PREFIX,
                out_path=dst, interpolator=interp, verbose=False,
                fwd_txt_path=human.FWD_TXT_PATH if os.path.exists(human.FWD_TXT_PATH) else None)
            rebuilt.append(os.path.basename(dst))
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'docs', 'human', 'warp_atlases.py')
    if any(os.path.basename(p).endswith('_in_halle.nii.gz') and not os.path.basename(p).startswith('mni_')
           for p in products):
        if os.path.exists(script):
            runpy.run_path(script, run_name='__main__')
            rebuilt.append('parcellations (docs/human/warp_atlases.py)')
        else:
            todo.append('parcellations: run docs/human/warp_atlases.py from a TUBA checkout')
    if hasattr(human, 'warp_vessels_to_halle'):
        out = human.warp_vessels_to_halle(force=True, verbose=False)
        if out:
            rebuilt.append(f'{len(out)} vessel layer(s)')
    left = sorted(os.path.basename(p) for p in products if not os.path.exists(os.path.join(reg, os.path.basename(p))))
    # 5 marker + report
    with open(human.FRAME_MARKER, 'w') as f:
        json.dump({'frame': 'halle_ras (storage RAS, issue #11)',
                   'registration': 'fitted in the old mirrored frame, wrapped in x mirrors (flip_x.mat)',
                   'fixed': stamp, 'backup': backup, 'rebuilt': rebuilt, 'not_rebuilt': left}, f, indent=1)
    print(f'  done. rebuilt: {rebuilt}')
    if left:
        print(f'  moved to the backup and NOT rebuilt (rebuild them with the script that made them): {left}')
    src_dir = os.path.dirname(human.NRRD_PATH)
    stale = []
    for f in sorted(glob.glob(os.path.join(src_dir, '*.nii*'))):
        try:
            if nib.load(f).affine[0, 0] < 0:
                stale.append(os.path.basename(f))
        except Exception:  # noqa: BLE001, S110  unreadable: not ours to judge
            pass
    if stale:
        print(f'  NOTE: {src_dir} holds NIfTI files with the old x sign, not written by TUBA: {stale}. '
              f'Their x voxel size needs the same sign change (the voxels are fine).')
    for t in todo:
        print(f'  TODO: {t}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
