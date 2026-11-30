"""Cross-checks for the named-vessel maps (prints a report; writes
nothing into the repo).

1. Registration QC of the TopBrain cohort (CTA -> MNI brain-mask Dice,
   MRA -> CTA label residual).
2. M1 / ICA / BA cross-check against independent sources:
   * position: the TopBrain-derived probability ridge (2009a template)
     against the Mouches & Forkert artery probability (FSL-MNI grid),
     as the offset between their probability-weighted centroids inside
     the same region,
   * radius: native-space inscribed radius along the centreline of the
     TopBrain labels, the TopCoW centreline morphometry of the same
     patients, and the Mouches radius atlas sampled on the M1 ridge,
   * length: native-space centreline length of the TopBrain labels and
     the MNI-space proximal-distal chord.
3. Between-patient spread of every target.

    PYTHONPATH=src python docs/human/vessel_qc.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'src'))
from tuba.atlases import vessels as vs  # noqa: E402


def _ms(x):
    x = np.asarray(x, float)
    return f'{x.mean():.2f} +/- {x.std(ddof=1):.2f} (n={len(x)})'


def registration_summary(qcs):
    dice = [q['ct_brain_dice'] for q in qcs]
    icp = [q['mr2ct_icp']['median_mm'] for q in qcs]
    rot = [q['mr2ct_icp']['rotation_deg'] for q in qcs]
    cm = [q['ct_mr_label_median_dist_max_mm'] for q in qcs
          if q['ct_mr_label_median_dist_max_mm'] is not None]
    print('Registration QC (25 patients)')
    print(f'  CTA->MNI brain-mask Dice     {min(dice):.3f} .. {max(dice):.3f}'
          f'  (median {np.median(dice):.3f})')
    print(f'  MRA->CTA ICP median residual {min(icp):.2f} .. {max(icp):.2f} mm'
          f'  (rotation {min(rot):.0f} .. {max(rot):.0f} deg)')
    print(f'  CTA-vs-MRA label distance in MNI, worst compact label / '
          f'patient: max {max(cm):.2f} mm')


def native_morphometry(qcs):
    print('\nNative-space morphometry of the TopBrain labels '
          '(per patient = mean of CTA and MRA)')
    names = {1: 'BA', 4: 'R-ICA', 6: 'L-ICA', 5: 'R-M1', 7: 'L-M1'}
    out = {}
    for k, nm in names.items():
        L, R = [], []
        for q in qcs:
            m = [q['morph'][f'{mod}:{k}'] for mod in ('ct', 'mr')
                 if f'{mod}:{k}' in q['morph']]
            # a centreline radius under 0.8 mm for M1/ICA/BA is an
            # occluded / collateral remnant, not the segment
            m = [x for x in m if x['radius_mm'] >= 0.8
                 and (k not in (5, 7) or x['length_mm'] < 45)]
            if m:
                L.append(np.mean([x['length_mm'] for x in m]))
                R.append(np.mean([x['radius_mm'] for x in m]))
        out[nm] = (L, R)
        print(f'  {nm:6s} length {_ms(L)} mm   radius {_ms(R)} mm')
    return out


def topcow_radius(pids):
    d = os.path.join(vs.topcow_centerlines_dir(), 'cow_features')
    if not os.path.isdir(d):
        print('\n(TopCoW centreline features not staged)')
        return
    key = {'1': ('BA', 'BA'), '4': ('R-ICA', 'ICA'), '6': ('L-ICA', 'ICA'),
           '5': ('R-M1', 'MCA'), '7': ('L-M1', 'MCA')}

    def collect(files_for):
        acc = {v[0]: [] for v in key.values()}
        for pid in files_for:
            per = {v[0]: [] for v in key.values()}
            for mod in ('ct', 'mr'):
                f = os.path.join(d, f'topcow_{mod}_{pid}.json')
                if not os.path.exists(f):
                    continue
                j = json.load(open(f))
                for lab, (nm, seg) in key.items():
                    try:
                        per[nm].append(j[lab][seg][0]['radius']['mean'])
                    except (KeyError, IndexError, TypeError):
                        pass
            for nm, v in per.items():
                if v:
                    acc[nm].append(np.mean(v))
        return acc
    allp = sorted({os.path.basename(f)[10:13]
                   for f in glob.glob(os.path.join(d, '*.json'))})
    print('\nTopCoW centreline radius (mean along the labelled segment; '
          'MCA = first ~10 mm of M1)')
    for label, ps in (('same 25 patients', pids), (f'all {len(allp)}', allp)):
        acc = collect(ps)
        print(f'  {label}:')
        for nm, v in acc.items():
            print(f'    {nm:6s} radius {_ms(v)} mm')


def mouches_crosscheck():
    try:
        art, aaff = vs.artery_probability(grid='template')
        rad, _ = vs.artery_radius(grid='template')
        rad_native, raff = vs.artery_radius()
        art_native, _ = vs.artery_probability()
    except FileNotFoundError as e:
        print(f'\n(Mouches atlas not staged: {e})')
        return
    print('\nNamed segments (TopBrain, 2009a) against the Mouches artery '
          'atlas (FSL-MNI)')
    print('  segment   P_named-weighted centroid -> Mouches-weighted '
          'centroid in the same region: offset (mm)   '
          'Mouches radius on the ridge (mm)')
    for seg in ('L-M1', 'R-M1', 'L-ICA', 'R-ICA', 'BA', 'L-A1A2', 'R-A1A2',
                'L-P1P2', 'R-P1P2'):
        p, aff = vs.segment_probability(seg)
        region = p >= 0.1
        if region.sum() < 20:
            continue
        from scipy import ndimage as ndi
        region = ndi.binary_dilation(region, iterations=3)
        idx = np.argwhere(region)
        w1 = p[region]
        w2 = art[region]
        c1 = aff[:3, :3] @ (idx * w1[:, None]).sum(0) / w1.sum() + aff[:3, 3]
        c2 = aff[:3, :3] @ (idx * w2[:, None]).sum(0) / w2.sum() + aff[:3, 3]
        core = p >= 0.5 * p.max()
        # radius atlas: sample its ridge (local max) inside the core
        r_core = rad[core & (art > 0.3)]
        print(f'  {seg:7s} {np.round(c1, 1)} -> {np.round(c2, 1)}  '
              f'd = {np.round(c2 - c1, 2)}  |d| = '
              f'{np.linalg.norm(c2 - c1):.2f}    radius '
              f'{np.median(r_core) if len(r_core) else float("nan"):.2f} '
              f'(max {r_core.max() if len(r_core) else float("nan"):.2f})')


def spread_table():
    t = vs.load_target_statistics()['targets']
    print('\nTargets: mean MNI RAS mm, between-patient SD (3-D), n')
    print(f'  {"segment":8s} {"n":>2s} {"Pmax":>5s}  {"centroid":22s} {"SD":>5s}'
          f'  {"proximal":22s} {"SD":>5s}  {"distal":22s} {"SD":>5s}  chord')
    for name, e in t.items():
        def f(k):
            if k not in e:
                return f'{"-":22s} {"-":>5s}'
            m = e[k]['mean']
            return (f'({m[0]:6.1f},{m[1]:6.1f},{m[2]:6.1f})  '
                    f'{e[k]["sd_3d"]:5.1f}')
        ch = e.get('chord_mm')
        print(f'  {name:8s} {e["n_patients"]:2d} {e["max_prob"]:5.2f}  '
              f'{f("centroid")}  {f("proximal")}  {f("distal")}  '
              + (f'{ch["mean"]:.1f} +/- {ch["sd"]:.1f}' if ch else '-'))


def main():
    d = vs.topbrain_derived_dir()
    qc_path = os.path.join(d, 'registration_qc.json')
    if not os.path.exists(qc_path):
        raise SystemExit(f'{qc_path} missing: run build_vessel_labels.py')
    qcs = json.load(open(qc_path))
    registration_summary(qcs)
    native_morphometry(qcs)
    topcow_radius([q['pid'] for q in qcs])
    mouches_crosscheck()
    spread_table()


if __name__ == '__main__':
    main()
