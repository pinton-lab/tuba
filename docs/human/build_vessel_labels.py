"""Build the named-vessel maps in MNI space from the TopBrain cohort.

The two population vessel atlases TUBA binds (Mouches & Forkert artery
probability / radius; Braincharter TOF + SWI densities) are unlabelled.
This script derives a *labelled* map from the 25 TopBrain patients, each
of which has a CTA and an MRA with voxel labels for the named arteries
(ICA, M1, M2, M3, A1A2, ...) and, on CTA, the deep veins and the
superior sagittal sinus.

Per patient
-----------
1. CTA -> MNI152 ICBM 2009a (TUBA's template): a brain mask is cut from
   the CTA (soft-tissue HU window, erode / largest component / dilate),
   the masked brain-window CT is registered to the masked MNI T1 with
   ANTs (rigid + affine + SyN, mutual information; 1 mm).
2. MRA -> CTA of the same patient: rigid, fitted to the annotated
   vessels themselves (label-wise trimmed ICP on the artery labels the
   two scans share, started from a Kabsch fit of the label centroids).
   The MRA then reaches MNI through the CTA's transform (the TOF slab
   is too thin, 70-150 mm, for a stable deformable registration of its
   own, and an intensity-driven CTA/MRA rigid fit proved unreliable).
3. Both label volumes are carried onto a 0.5 mm MNI grid with ANTs'
   ``genericLabel`` interpolator and block-averaged to the 1 mm
   template grid, giving a fractional occupancy per label.
4. The patient's occupancy is the mean of the modalities that both
   cover the voxel and annotate the label. CTA and MRA of one patient
   are not independent, so the population probability is a mean over
   *patients*, not scans, restricted at every voxel to the patients
   whose field of view covers it.

Outputs (``<vessel dir>/derived_topbrain/``; these inherit the TopBrain
terms -- non-commercial, source must be cited -- and are kept apart
from the CC0 / GPL layers)::

  topbrain_arteries_prob_mni09a_1mm.nii.gz     4-D, one volume / artery
  topbrain_arteries_maxprob_mni09a_1mm.nii.gz  arg-max label (prob >= thr)
  topbrain_veins_prob_mni09a_1mm.nii.gz        4-D, one volume / vein
  topbrain_veins_maxprob_mni09a_1mm.nii.gz
  topbrain_n_patients_fov_mni09a_1mm.nii.gz    patients covering a voxel
  topbrain_labels.tsv                          id, name, kind, volume idx
  vessel_targets.json                          centroid / proximal /
                                               distal + spread per label
  registration_qc.json                         per-patient QC numbers

Arteries and veins are written to separate files and never merged.

Run (after ``python -m tuba.data.fetch_vessels``)::

    PYTHONPATH=src python docs/human/build_vessel_labels.py --workers 6
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
from tuba.atlases import vessels as vs  # noqa: E402

MAXPROB_THR = 0.20      # min population probability for the arg-max map
MIN_FOV_PATIENTS = 8    # voxels covered by fewer patients are left empty


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _mni_paths():
    from tuba.species import human
    return human.ATLAS.t1_path, human.ATLAS.brain_mask_path


def _half_mm_grid(t1_path, out_path):
    """0.5 mm grid whose 2x2x2 blocks tile the 1 mm template voxels."""
    import nibabel as nib
    t1 = nib.load(t1_path)
    aff = t1.affine.copy()
    aff[:3, :3] *= 0.5
    aff[:3, 3] -= 0.25 * np.sign(np.diag(t1.affine)[:3])
    shape = tuple(2 * s for s in t1.shape)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.uint8), aff), out_path)
    return out_path


def _block_mean(a):
    s = a.shape
    return a.reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean(
        axis=(1, 3, 5), dtype=np.float32)


def ct_brain_mask(hu, iters=3):
    """Brain mask from a ~1 mm CTA (numpy, HU)."""
    from scipy import ndimage as ndi
    soft = (hu > 0) & (hu < 100)
    er = ndi.binary_erosion(soft, iterations=iters)
    lab, n = ndi.label(er)
    if n == 0:
        raise RuntimeError('empty CT soft-tissue mask')
    sizes = ndi.sum(er, lab, index=np.arange(1, n + 1))
    core = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_dilation(core, iterations=iters + 1) & (hu > -15) & (hu < 100)
    m = ndi.binary_closing(m, iterations=2)
    m = ndi.binary_fill_holes(m)
    return m


def _label_points_mm(img_ants, lab_np, ids):
    """Physical (LPS) coordinates of voxels whose label is in ``ids``."""
    idx = np.argwhere(np.isin(lab_np, ids))
    if len(idx) == 0:
        return np.zeros((0, 3))
    d = np.array(img_ants.direction).reshape(3, 3)
    return (idx * np.array(img_ants.spacing)) @ d.T + np.array(img_ants.origin)


def _kabsch(P, Q):
    """Rigid (R, t) minimising |R P + t - Q| (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def rigid_from_labels(ct_lab, ct_l, mr_lab, mr_l, labels=range(1, 35),
                      n_iter=60, max_pts=4000, seed=0):
    """Rigid transform taking CTA physical points to MRA physical
    points (the direction ANTs wants for fixed = CTA, moving = MRA),
    from the vessel labels both scans annotate.

    Label-wise ICP: every CTA point of label k is paired with its
    nearest MRA point *of the same label*, pairs further apart than a
    shrinking trim distance are dropped (the two scans cut the vessels
    at different fields of view), and a Kabsch fit is repeated.
    """
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    P, Q = {}, {}
    for k in labels:
        p = _label_points_mm(ct_lab, ct_l, [k])
        q = _label_points_mm(mr_lab, mr_l, [k])
        if len(p) >= 20 and len(q) >= 20:
            if len(p) > max_pts:
                p = p[rng.choice(len(p), max_pts, replace=False)]
            P[k], Q[k] = p, q
    ks = sorted(P)
    if len(ks) < 3:
        raise RuntimeError('fewer than 3 shared vessel labels')
    trees = {k: cKDTree(Q[k]) for k in ks}
    # start: Kabsch on the centroids of the compact Circle-of-Willis
    # labels (their extent does not depend on the field of view)
    compact = [k for k in ks if k in (1, 5, 7, 8, 9, 10, 2, 3)]
    if len(compact) >= 3:
        R, t = _kabsch(np.array([P[k].mean(0) for k in compact]),
                       np.array([Q[k].mean(0) for k in compact]))
    else:
        R = np.eye(3)
        t = (np.concatenate([Q[k] for k in ks]).mean(0)
             - np.concatenate([P[k] for k in ks]).mean(0))
    trim = 8.0
    for _ in range(n_iter):
        src, dst, dist = [], [], []
        for k in ks:
            x = P[k] @ R.T + t
            d, j = trees[k].query(x)
            src.append(P[k]); dst.append(Q[k][j]); dist.append(d)
        src, dst, dist = map(np.concatenate, (src, dst, dist))
        keep = dist < trim
        if keep.sum() < 100:
            break
        R, t = _kabsch(src[keep], dst[keep])
        trim = max(1.5, 0.85 * trim)
    res = []
    for k in ks:
        d, _ = trees[k].query(P[k] @ R.T + t)
        res.append(d)
    res = np.concatenate(res)
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return R, t, dict(labels=[int(k) for k in ks],
                      median_mm=float(np.median(res)),
                      p90_mm=float(np.percentile(res, 90)),
                      frac_within_1p5mm=float((res < 1.5).mean()),
                      rotation_deg=float(ang))


def native_centerline_stats(mask, spacing):
    """Longest-path centreline length (mm) and mean inscribed radius
    (mm) of a tubular binary mask in native voxel space."""
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from skimage.morphology import skeletonize
    idx = np.argwhere(mask)
    if len(idx) < 10:
        return None
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    iso = float(min(spacing))
    zoom = np.array(spacing) / iso
    sub_iso = ndi.zoom(sub.astype(np.float32), zoom, order=1) > 0.5
    if sub_iso.sum() < 10:
        return None
    edt = ndi.distance_transform_edt(sub_iso) * iso
    sk = skeletonize(sub_iso)
    pts = np.argwhere(sk)
    if len(pts) < 3:
        return None
    lut = -np.ones(sk.shape, np.int64)
    lut[tuple(pts.T)] = np.arange(len(pts))
    rows, cols, w = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                q = pts + (dx, dy, dz)
                ok = np.all((q >= 0) & (q < sk.shape), axis=1)
                j = lut[tuple(q[ok].T)]
                good = j >= 0
                rows.append(np.arange(len(pts))[ok][good])
                cols.append(j[good])
                w.append(np.full(good.sum(),
                                 iso * np.sqrt(dx * dx + dy * dy + dz * dz)))
    g = coo_matrix((np.concatenate(w),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(pts), len(pts))).tocsr()
    d0 = dijkstra(g, indices=0)
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    da, pred = dijkstra(g, indices=a, return_predecessors=True)
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = [b]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    r = edt[tuple(pts[path].T)]
    return dict(length_mm=float(da[b]), radius_mm=float(np.mean(r)),
                radius_median_mm=float(np.median(r)),
                volume_mm3=float(mask.sum() * np.prod(spacing)))


# ---------------------------------------------------------------------------
# per-patient
# ---------------------------------------------------------------------------
def process_patient(pid, out_dir, threads=8, keep_work=False):
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(threads)
    import ants
    tb = vs.topbrain_dir()
    work = os.path.join(out_dir, '_work', pid)
    os.makedirs(work, exist_ok=True)
    done = os.path.join(work, 'patient.npz')
    if os.path.exists(done):
        return pid
    t1_path, mask_path = _mni_paths()
    t1 = ants.image_read(t1_path)
    bm = ants.image_read(mask_path)
    fixed = t1 * bm
    grid_path = os.path.join(out_dir, '_work', 'mni_0p5mm_grid.nii.gz')
    grid = ants.image_read(grid_path)
    qc = dict(pid=pid)

    # ---- CTA -> MNI -------------------------------------------------------
    ct = ants.image_read(os.path.join(
        tb, 'imagesTr_topbrain_ct', f'topcow_ct_{pid}_0000.nii.gz'))
    ct_lab = ants.image_read(os.path.join(
        tb, 'labelsTr_topbrain_ct', f'topcow_ct_{pid}.nii.gz'))
    ct1 = ants.resample_image(ct, (1, 1, 1), use_voxels=False, interp_type=0)
    hu = ct1.numpy()
    m = ct_brain_mask(hu)
    qc['ct_brain_volume_ml'] = float(m.sum() / 1000.0)
    brain = np.clip(hu, 0, 80) * m
    moving = ct1.new_image_like(brain.astype(np.float32))
    mov_mask = ct1.new_image_like(m.astype(np.float32))
    reg = ants.registration(
        fixed=fixed, moving=moving, type_of_transform='SyNRA',
        aff_metric='mattes', syn_metric='mattes',
        reg_iterations=(60, 40, 10), random_seed=1,
        outprefix=os.path.join(work, 'ct2mni_'))
    ct2mni = reg['fwdtransforms']
    wm = ants.apply_transforms(fixed, mov_mask, ct2mni,
                               interpolator='linear').numpy() > 0.5
    b = bm.numpy() > 0.5
    # Dice restricted to the part of MNI the (cropped) CT covers
    cov = ants.apply_transforms(
        fixed, ct1.new_image_like(np.ones_like(hu, dtype=np.float32)),
        ct2mni, interpolator='linear').numpy() > 0.5
    qc['ct_brain_dice'] = float(
        2 * (wm & b & cov).sum() / max((wm & cov).sum() + (b & cov).sum(), 1))

    def carry(lab_img, ref_img, tx):
        lab05 = ants.apply_transforms(
            grid, lab_img, tx, interpolator='genericLabel').numpy()
        fov05 = ants.apply_transforms(
            grid, ref_img.new_image_like(
                np.ones(ref_img.shape, dtype=np.float32)), tx,
            interpolator='linear').numpy()
        return np.rint(lab05).astype(np.uint8), _block_mean(fov05) > 0.5

    scans = {}
    scans['ct'] = carry(ct_lab, ct, ct2mni)
    native = {'ct': (ct_lab.numpy().astype(np.uint8), ct_lab.spacing)}

    # ---- MRA -> CTA (rigid) -> MNI ---------------------------------------
    mr = ants.image_read(os.path.join(
        tb, 'imagesTr_topbrain_mr', f'topcow_mr_{pid}_0000.nii.gz'))
    mr_lab = ants.image_read(os.path.join(
        tb, 'labelsTr_topbrain_mr', f'topcow_mr_{pid}.nii.gz'))
    ct_l, mr_l = ct_lab.numpy(), mr_lab.numpy()
    R, t, icp = rigid_from_labels(ct_lab, ct_l, mr_lab, mr_l)
    qc['mr2ct_icp'] = icp
    tx = ants.create_ants_transform(
        transform_type='AffineTransform', dimension=3, matrix=R, offset=t)
    mr2ct = [os.path.join(work, 'mr2ct_rigid.mat')]
    ants.write_transform(tx, mr2ct[0])
    scans['mr'] = carry(mr_lab, mr, ct2mni + mr2ct)
    native['mr'] = (mr_l.astype(np.uint8), mr_lab.spacing)

    # ---- QC: CT-vs-MR label-centroid agreement in MNI --------------------
    from scipy.spatial import cKDTree
    dd = {}
    for k in (1, 5, 7, 8, 9, 10):         # compact labels only
        ia = np.argwhere(scans['ct'][0] == k)
        ib = np.argwhere(scans['mr'][0] == k)
        if len(ia) < 5 or len(ib) < 5:
            continue
        d, _ = cKDTree(ib).query(ia)
        dd[k] = float(np.median(d) * 0.5)  # 0.5 mm grid
    qc['ct_mr_label_median_dist_mm'] = dd
    qc['ct_mr_label_median_dist_max_mm'] = (
        float(max(dd.values())) if dd else None)

    # ---- native-space morphometry (M1 / ICA / BA) ------------------------
    morph = {}
    for mod, (lab, sp) in native.items():
        for k in (1, 4, 5, 6, 7):
            st = native_centerline_stats(lab == k, sp)
            if st:
                morph[f'{mod}:{k}'] = st
    qc['morph'] = morph

    np.savez_compressed(
        done, ct_lab=scans['ct'][0], ct_fov=scans['ct'][1],
        mr_lab=scans['mr'][0], mr_fov=scans['mr'][1])
    with open(os.path.join(work, 'qc.json'), 'w') as f:
        json.dump(qc, f, indent=1)
    if not keep_work:                   # warps are ~100 MB each
        for p in glob.glob(os.path.join(work, '*Warp.nii.gz')):
            os.remove(p)
    return pid


def _process_star(a):
    return process_patient(*a)


# ---------------------------------------------------------------------------
# cohort aggregation
# ---------------------------------------------------------------------------
def _endpoints(sub, off, k, parents, children, toward, aff):
    """Centroid / proximal / distal points (MNI mm) of label ``k`` in
    one scan. ``sub`` is the label volume cropped around the label
    (with a margin) and ``off`` the crop's voxel offset.

    proximal = mean of the label voxels within 1 mm of a parent label;
    if no parent is present, the end of the label furthest *against*
    the ``toward`` direction. distal = mean of the label voxels within
    1 mm of a child label; otherwise the mean of the 2 % of label
    voxels furthest from the proximal point.
    """
    from scipy import ndimage as ndi
    idx = np.argwhere(sub == k) + off
    if len(idx) < 8:
        return None
    xyz = idx @ aff[:3, :3].T + aff[:3, 3]
    cen = xyz.mean(0)

    def touching(ids):
        if not ids:
            return None
        near = ndi.binary_dilation(np.isin(sub, ids), iterations=2)
        t = np.argwhere(near & (sub == k)) + off
        if len(t) < 2:
            return None
        return (t @ aff[:3, :3].T + aff[:3, 3]).mean(0)

    prox = touching(parents)
    if prox is None and toward is not None:
        s = (xyz - cen) @ np.asarray(toward, float)
        prox = xyz[s <= np.percentile(s, 2)].mean(0)
    dist = touching(children)
    if dist is None and prox is not None:
        d = np.linalg.norm(xyz - prox, axis=1)
        dist = xyz[d >= np.percentile(d, 98)].mean(0)
    return dict(centroid=cen, proximal=prox, distal=dist)


def _even_box(sl, shape, margin=6):
    """Expand a find_objects slice by ``margin`` voxels and snap it to
    the 2x2x2 blocks of the 1 mm grid."""
    out = []
    for s, n in zip(sl, shape):
        lo = max((s.start - margin) // 2 * 2, 0)
        hi = min(-(-(s.stop + margin) // 2) * 2, n)
        out.append(slice(lo, hi))
    return tuple(out)


def aggregate(out_dir, pids):
    import nibabel as nib
    from scipy import ndimage as ndi
    t1_path, mask_path = _mni_paths()
    t1 = nib.load(t1_path)
    shape = t1.shape
    g_aff = nib.load(os.path.join(out_dir, '_work',
                                  'mni_0p5mm_grid.nii.gz')).affine
    L = vs.TOPBRAIN_LABELS
    ids = sorted(L)
    prob_sum = {k: np.zeros(shape, np.float32) for k in ids}
    n_cov = {k: np.zeros(shape, np.float32) for k in ids}
    n_fov_any = np.zeros(shape, np.int16)
    per_patient = {k: [] for k in ids}       # endpoint dicts per patient
    n_present = {k: 0 for k in ids}
    qcs = []
    for pid in pids:
        z = np.load(os.path.join(out_dir, '_work', pid, 'patient.npz'))
        qcs.append(json.load(open(os.path.join(out_dir, '_work', pid,
                                               'qc.json'))))
        labs = {'ct': z['ct_lab'], 'mr': z['mr_lab']}
        fovs = {'ct': z['ct_fov'], 'mr': z['mr_fov']}
        n_fov_any += (fovs['ct'] | fovs['mr']).astype(np.int16)
        boxes = {mod: ndi.find_objects(labs[mod], max_label=48)
                 for mod in labs}
        for k in ids:
            name, kind, mods = L[k]
            occ = np.zeros(shape, np.float32)
            cov = np.zeros(shape, np.float32)
            ends = []
            for mod in mods:
                native_id = vs.topbrain_native_id(k, mod)
                cov += fovs[mod]
                sl = boxes[mod][native_id - 1]
                if sl is None:
                    continue
                bx = _even_box(sl, labs[mod].shape)
                sub = labs[mod][bx]
                half = tuple(slice(b.start // 2, b.stop // 2) for b in bx)
                occ[half] += _block_mean(
                    (sub == native_id).astype(np.float32)) * fovs[mod][half]
                rel = [[vs.topbrain_native_id(p, mod)
                        for p in table.get(k, ()) if mod in L[p][2]]
                       for table in (vs.TOPBRAIN_PARENTS,
                                     vs.TOPBRAIN_CHILDREN)]
                e = _endpoints(sub, np.array([b.start for b in bx]),
                               native_id, rel[0], rel[1],
                               vs.TOPBRAIN_PROXIMAL_DIRECTION.get(k), g_aff)
                if e is not None:
                    ends.append(e)
            ok = cov > 0
            occ[ok] /= cov[ok]
            prob_sum[k] += occ
            n_cov[k] += ok
            if ends:
                n_present[k] += 1
                per_patient[k].append({
                    f: (np.mean([e[f] for e in ends if e[f] is not None], 0)
                        if any(e[f] is not None for e in ends) else None)
                    for f in ('centroid', 'proximal', 'distal')})
        print(f'  aggregated {pid}', flush=True)

    prob = {}
    for k in ids:
        p = np.zeros(shape, np.float32)
        ok = n_cov[k] >= MIN_FOV_PATIENTS
        p[ok] = prob_sum[k][ok] / n_cov[k][ok]
        prob[k] = p

    # ---- write volumes (arteries and veins kept apart) -------------------
    rows = ['id\tname\tkind\tfile\tvolume_index\tmodalities\tn_patients']
    for kind in ('artery', 'vein'):
        kids = [k for k in ids if L[k][1] == kind]
        stack = np.stack([prob[k] for k in kids], axis=-1)
        img = nib.Nifti1Image(stack, t1.affine)
        img.header.set_xyzt_units('mm')
        tag = 'arteries' if kind == 'artery' else 'veins'
        nib.save(img, os.path.join(
            out_dir, f'topbrain_{tag}_prob_mni09a_1mm.nii.gz'))
        mx = stack.max(-1)
        arg = np.array(kids, np.uint8)[stack.argmax(-1)]
        arg[mx < MAXPROB_THR] = 0
        nib.save(nib.Nifti1Image(arg, t1.affine), os.path.join(
            out_dir, f'topbrain_{tag}_maxprob_mni09a_1mm.nii.gz'))
        for i, k in enumerate(kids):
            rows.append(f'{k}\t{L[k][0]}\t{kind}\t{tag}\t{i}\t'
                        f'{"+".join(L[k][2])}\t{n_present[k]}')
    nib.save(nib.Nifti1Image(n_fov_any, t1.affine), os.path.join(
        out_dir, 'topbrain_n_patients_fov_mni09a_1mm.nii.gz'))
    with open(os.path.join(out_dir, 'topbrain_labels.tsv'), 'w') as f:
        f.write('\n'.join(rows) + '\n')

    # ---- targets + spread -------------------------------------------------
    targets = {}
    for k in ids:
        pp = per_patient[k]
        if not pp:
            continue
        ent = dict(id=k, name=L[k][0], kind=L[k][1], n_patients=len(pp),
                   max_prob=float(prob[k].max()))
        for f in ('centroid', 'proximal', 'distal'):
            pts = np.array([p[f] for p in pp if p[f] is not None])
            if len(pts) == 0:
                continue
            sd = pts.std(0, ddof=1) if len(pts) > 1 else np.zeros(3)
            ent[f] = dict(
                mean=pts.mean(0).round(2).tolist(),
                sd_xyz=sd.round(2).tolist(),
                sd_3d=float(np.sqrt((sd ** 2).sum()).round(2)),
                n=int(len(pts)))
        if 'proximal' in ent and 'distal' in ent:
            ch = [np.linalg.norm(p['distal'] - p['proximal']) for p in pp
                  if p['proximal'] is not None and p['distal'] is not None]
            ent['chord_mm'] = dict(mean=float(np.mean(ch)),
                                   sd=float(np.std(ch, ddof=1)))
        targets[L[k][0]] = ent
    with open(os.path.join(out_dir, 'vessel_targets.json'), 'w') as f:
        json.dump(dict(
            space='MNI152 ICBM 2009a nonlinear symmetric, RAS mm',
            source='TopBrain 2025 (25 patients, CTA+MRA); '
                   'non-commercial, cite arXiv:2312.17670',
            n_patients=len(pids), targets=targets), f, indent=1)
    with open(os.path.join(out_dir, 'registration_qc.json'), 'w') as f:
        json.dump(qcs, f, indent=1)
    return targets, qcs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--patients', nargs='*')
    ap.add_argument('--keep-work', action='store_true',
                    help='keep per-patient warps (~200 MB each)')
    ap.add_argument('--no-aggregate', action='store_true')
    args = ap.parse_args(argv)

    out_dir = vs.topbrain_derived_dir()
    os.makedirs(os.path.join(out_dir, '_work'), exist_ok=True)
    tb = vs.topbrain_dir()
    pids = args.patients or sorted(
        os.path.basename(p)[len('topcow_ct_'):][:3]
        for p in glob.glob(os.path.join(tb, 'labelsTr_topbrain_ct',
                                        '*.nii.gz')))
    if not pids:
        raise SystemExit(f'No TopBrain scans under {tb}. Run '
                         f'`python -m tuba.data.fetch_vessels` first.')
    t1_path, _ = _mni_paths()
    _half_mm_grid(t1_path, os.path.join(out_dir, '_work',
                                        'mni_0p5mm_grid.nii.gz'))
    print(f'{len(pids)} patients -> {out_dir}')
    jobs = [(p, out_dir, args.threads, args.keep_work) for p in pids]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(args.workers) as pool:
            for pid in pool.imap_unordered(_process_star, jobs):
                print(f'  registered {pid}', flush=True)
    else:
        for j in jobs:
            print(f'  registered {process_patient(*j)}', flush=True)
    if args.no_aggregate:
        return 0
    aggregate(out_dir, pids)
    if not args.keep_work:
        for pid in pids:                 # keep the small QC + transforms
            p = os.path.join(out_dir, '_work', pid, 'patient.npz')
            if os.path.exists(p):
                os.remove(p)
        g = os.path.join(out_dir, '_work', 'mni_0p5mm_grid.nii.gz')
        if os.path.exists(g):
            os.remove(g)
    print('Done.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
