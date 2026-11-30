"""Placement geometry for the named MCA segments on the Halle skull.

For every EEG 10-20 site (:data:`tuba.atlases.mni152.EEG_SITES_MNI`) and
for the temporal acoustic window, and for each named MCA segment
(M1 / M2 / M3, left and right; centroids from
:func:`tuba.atlases.vessels.vessel_targets`), report

* ``depth_mm``      distance from the outer table to the target along
                    the straight beam from the contact point,
* ``skull_mm``      skull thickness along that beam (outer-table entry
                    to inner-table exit, native 0.125 mm CT, HU >= 700),
* ``bone_mm``       path length actually in bone (thickness minus
                    diploe / sinus gaps),
* ``incidence_deg`` angle between the beam and the inward skull normal
                    at the contact point,
* ``perp_resid_mm`` how far the strictly perpendicular beam of the
                    existing placement helper
                    (:func:`tuba.species.human.place_on_skull`) passes
                    from the target.

Contact point: as in the placement helper, the outer-skull vertices
within ``DEFAULT_EEG_SEARCH_RADIUS_MM`` (10 mm) of the warped EEG site
are candidates; here the one with the smallest incidence angle towards
the target is taken (a Doppler beam is steered at the vessel, it is not
bound to the skull normal). The temporal window ("TW_left" / "TW_right")
is not one of the 22 sites. It is searched among the outer-skull
vertices within 30 mm of MNI (-/+68, 5, -12) (squamous temporal bone
and greater sphenoid wing above the zygomatic arch -- an assumption of
this script) whose beam to the ipsilateral M1 has an incidence <= 25
deg, as the vertex with the thinnest skull, thickness being the median
over a 4 mm patch so that a suture or foramen is not taken for a window.

A site is flagged (``sees``) for a segment when the segment is
ipsilateral or the site is on the midline, the incidence is <= 30 deg
and the depth is <= 100 mm. These two limits are this script's working
definition, not a physical threshold.

All targets are population centroids warped into one dry skull; the
between-patient spread of the segment positions
(:func:`tuba.atlases.vessels.vessel_target_spread`) applies on top.

    PYTHONPATH=src python docs/human/vessel_placement.py
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'src'))
from tuba.atlases import vessels as vs                      # noqa: E402
from tuba.atlases.mni152 import EEG_SITES_MNI               # noqa: E402
from tuba.species import human                              # noqa: E402
from tuba.io.nrrd import read_nrrd                          # noqa: E402

SEGMENTS = ('MCA_M1_left', 'MCA_M2_left', 'MCA_M3_left',
            'MCA_M1_right', 'MCA_M2_right', 'MCA_M3_right')
TW_SEED_MNI = {'TW_left': (-68.0, 5.0, -12.0), 'TW_right': (68.0, 5.0, -12.0)}
TW_RADIUS_MM = 30.0
TW_MAX_INCIDENCE_DEG = 25.0
TW_PATCH_MM = 4.0
SEES_MAX_DEPTH_MM = 100.0
STEP_MM = 0.125
LEAD_IN_MM = 6.0          # start the ray this far outside the contact point
GAP_MM = 3.0              # non-bone run that ends the skull crossing
SEES_INCIDENCE_DEG = 30.0


def _side(name):
    if name.endswith('left'):
        return 'L'
    if name.endswith('right'):
        return 'R'
    return None


def site_side(name, mni):
    if abs(mni[0]) < 5:
        return 'mid'
    return 'L' if mni[0] < 0 else 'R'


class Skull:
    def __init__(self):
        from scipy.spatial import cKDTree
        self.data, self.vox, _ = read_nrrd(human.NRRD_PATH, verbose=False)
        self.verts, self.normals = human._load_outer_bone_surface_world_mm()
        self.tree = cKDTree(self.verts)

    def patch_normal(self, i, radius=5.0):
        idx = self.tree.query_ball_point(self.verts[i], radius)
        n = self.normals[idx].mean(0)
        return n / (np.linalg.norm(n) + 1e-12)

    def hu_along(self, p0, direction, length_mm):
        from scipy.ndimage import map_coordinates
        s = np.arange(0.0, length_mm, STEP_MM)
        pts = p0[None] + s[:, None] * direction[None]
        ijk = np.stack([-pts[:, 0], pts[:, 1], pts[:, 2]]) / self.vox
        hu = map_coordinates(self.data, ijk, order=1, mode='constant',
                             cval=-1000.0, prefilter=False)
        return s, hu

    def beam(self, contact, target):
        """Skull crossing along contact -> target."""
        d = target - contact
        L = float(np.linalg.norm(d))
        d = d / L
        s, hu = self.hu_along(contact - LEAD_IN_MM * d, d, L + LEAD_IN_MM)
        bone = hu >= human.BONE_HU
        if not bone.any():
            return dict(depth_mm=np.nan, skull_mm=np.nan, bone_mm=np.nan)
        first = int(np.argmax(bone))
        gap = int(round(GAP_MM / STEP_MM))
        last = first
        run = 0
        for j in range(first, len(bone)):
            if bone[j]:
                last = j
                run = 0
            else:
                run += 1
                if run >= gap:
                    break
        return dict(
            depth_mm=float(s[-1] - s[first]),
            skull_mm=float(s[last] - s[first] + STEP_MM),
            bone_mm=float(bone[first:last + 1].sum() * STEP_MM))


def evaluate(sk, cand_idx, target, choose='incidence'):
    """Pick the contact vertex among ``cand_idx`` and return its row."""
    best = None
    rows = []
    for i in cand_idx:
        v = sk.verts[i]
        d = target - v
        d = d / np.linalg.norm(d)
        inc = float(np.degrees(np.arccos(
            np.clip(np.dot(d, -sk.patch_normal(i)), -1, 1))))
        rows.append((i, inc))
    if choose == 'incidence':
        i, inc = min(rows, key=lambda r: r[1])
        best = dict(contact=sk.verts[i], incidence_deg=inc,
                    **sk.beam(sk.verts[i], target))
    else:
        # temporal window: thinnest skull, judged on the median over a
        # TW_PATCH_MM neighbourhood so a suture or foramen (a single ray
        # that meets almost no bone) is not mistaken for a window
        from scipy.spatial import cKDTree
        ok = [(i, inc) for i, inc in rows if inc <= TW_MAX_INCIDENCE_DEG]
        beams = [sk.beam(sk.verts[i], target) for i, _ in ok]
        pts = np.array([sk.verts[i] for i, _ in ok])
        th = np.array([b['skull_mm'] for b in beams])
        tree = cKDTree(pts)
        score = np.full(len(ok), np.inf)
        for j, nb in enumerate(tree.query_ball_point(pts, TW_PATCH_MM)):
            if len(nb) >= 5 and np.isfinite(th[j]):
                score[j] = np.nanmedian(th[nb])
        j = int(np.argmin(score))
        best = dict(contact=pts[j], incidence_deg=ok[j][1],
                    patch_skull_mm=float(score[j]), n_candidates=len(ok),
                    **beams[j])
    return best


def main():
    sk = Skull()
    targets = {k: human.mni_ras_to_halle_ras(vs.VESSEL_TARGETS[k])
               for k in SEGMENTS}
    rows = []
    for site, mni in EEG_SITES_MNI.items():
        seed = human.mni_ras_to_halle_ras(mni)
        cand = sk.tree.query_ball_point(
            seed, human.DEFAULT_EEG_SEARCH_RADIUS_MM)
        if len(cand) < 50:
            cand = sk.tree.query_ball_point(
                seed, 2 * human.DEFAULT_EEG_SEARCH_RADIUS_MM)
        for seg, tgt in targets.items():
            r = evaluate(sk, cand, tgt)
            p = human.place_on_skull(
                target_mni_ras=vs.VESSEL_TARGETS[seg], scalp_mni_ras=mni,
                verbose=False)
            ss = site_side(site, mni)
            rows.append(dict(
                site=site, site_side=ss, segment=seg,
                ipsilateral=(ss == 'mid' or ss == _side(seg)),
                depth_mm=r['depth_mm'], skull_mm=r['skull_mm'],
                bone_mm=r['bone_mm'], incidence_deg=r['incidence_deg'],
                perp_resid_mm=p['perp_residual_mm']))
    for tw, mni in TW_SEED_MNI.items():
        seed = human.mni_ras_to_halle_ras(mni)
        cand = sk.tree.query_ball_point(seed, TW_RADIUS_MM)
        side = _side(tw)
        m1 = targets['MCA_M1_left' if side == 'L' else 'MCA_M1_right']
        w = evaluate(sk, cand, m1, choose='thinnest')
        i = int(sk.tree.query(w['contact'])[1])
        print(f'{tw}: contact Halle RAS {np.round(w["contact"], 1)} '
              f'({np.linalg.norm(w["contact"] - seed):.1f} mm from seed; '
              f'{w["n_candidates"]} candidates with incidence <= '
              f'{TW_MAX_INCIDENCE_DEG:g} deg; patch-median skull '
              f'{w["patch_skull_mm"]:.2f} mm)')
        for seg, tgt in targets.items():
            if _side(seg) != side:
                continue
            d = tgt - sk.verts[i]
            d /= np.linalg.norm(d)
            inc = float(np.degrees(np.arccos(
                np.clip(np.dot(d, -sk.patch_normal(i)), -1, 1))))
            b = sk.beam(sk.verts[i], tgt)
            rows.append(dict(site=tw, site_side=side, segment=seg,
                             ipsilateral=True, incidence_deg=inc,
                             perp_resid_mm=np.nan, **b))
    for r in rows:
        r['sees'] = bool(r['ipsilateral']
                         and r['incidence_deg'] <= SEES_INCIDENCE_DEG
                         and r['depth_mm'] <= SEES_MAX_DEPTH_MM)
    out = os.path.join(human.REG_DIR, 'vessel_placement_mca.csv')
    cols = ['site', 'site_side', 'segment', 'ipsilateral', 'sees',
            'depth_mm', 'skull_mm', 'bone_mm', 'incidence_deg',
            'perp_resid_mm']
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{r[k]:.2f}' if isinstance(r[k], float)
                            else r[k]) for k in cols})
    print(f'wrote {out}\n')
    for seg in SEGMENTS:
        rr = sorted((r for r in rows if r['segment'] == seg
                     and r['ipsilateral']),
                    key=lambda r: r['incidence_deg'])
        print(f'{seg}: site depth/skull/bone mm, incidence deg, '
              f'perp-resid mm')
        for r in rr:
            print(f'  {"*" if r["sees"] else " "} {r["site"]:9s} '
                  f'{r["depth_mm"]:6.1f} {r["skull_mm"]:5.1f} '
                  f'{r["bone_mm"]:5.1f} {r["incidence_deg"]:6.1f} '
                  f'{r["perp_resid_mm"]:6.1f}')
    return rows


if __name__ == '__main__':
    main()
