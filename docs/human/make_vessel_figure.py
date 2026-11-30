"""QC figure for the vessel layers on the Halle skull
(``figures/fig7_vessels_on_halle.png``), in the layout of
``fig4_warped_atlases_on_halle.png``: three planes (rows) x
[bare Halle CT | artery probability | vein density | named segments].

The vessel layers are thin, so each overlay is a maximum-intensity
projection over a +/-``SLAB_HALF_MM`` slab about the slice (the bone
backdrop is the single native 0.125 mm slice). Planes are chosen
through the vessels the alignment check names: the sagittal plane on
the midline (basilar on the pons, straight sinus, superior sagittal
sinus under the vault), the coronal and axial planes through the M1
centroids (M1 in the Sylvian cistern).

Arteries (warm colours) and veins (cool colours) are separate layers
and separate panels / palettes; they are never merged.

    PYTHONPATH=src python docs/human/make_vessel_figure.py
"""
import os
import sys

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import make_figures as mf                                   # noqa: E402
from tuba.atlases import vessels as vs                      # noqa: E402
from tuba.species import human                              # noqa: E402

SLAB_HALF_MM = 5
SAVE_DPI = 300
OUT = os.path.join(mf.OUT_DIR, 'fig7_vessels_on_halle.png')

ARTERY_CMAP = LinearSegmentedColormap.from_list(
    'artery', [(1, .85, .2, 0), (1, .6, .1, .75), (1, .1, 0, 1)])
VEIN_CMAP = LinearSegmentedColormap.from_list(
    'vein', [(.3, .9, 1, 0), (.2, .6, 1, .75), (.1, .2, 1, 1)])

# named segments drawn (TUBA label ids) -> colour; arteries warm, veins cool
SEG_COLOURS = {
    'BA': '#ffd92f', 'R-ICA': '#e31a1c', 'L-ICA': '#e31a1c',
    'R-M1': '#ff7f00', 'L-M1': '#ff7f00',
    'R-M2': '#fdbf6f', 'L-M2': '#fdbf6f',
    'R-M3': '#f781bf', 'L-M3': '#f781bf',
    'R-A1A2': '#b15928', 'L-A1A2': '#b15928',
    'R-A3': '#d9a066', 'L-A3': '#d9a066',
    'R-P1P2': '#fb9a99', 'L-P1P2': '#fb9a99',
    'R-P3P4': '#c51b7d', 'L-P3P4': '#c51b7d',
    'R-VA': '#bcbd22', 'L-VA': '#bcbd22',
    'VoG': '#1f78b4', 'StS': '#6a3d9a', 'ICVs': '#33a0ff',
    'R-BVR': '#00c5cd', 'L-BVR': '#00c5cd', 'SSS': '#3ddc97',
}


def _mip(vol, idx, axis, half):
    lo, hi = max(idx - half, 0), min(idx + half + 1, vol.shape[axis])
    return np.take(vol, range(lo, hi), axis=axis).max(axis=axis).T


def _named_rgba(prob4d, ids, idx, axis, half, thr):
    """Slab projection of the named segments: per pixel, the segment
    with the highest probability anywhere in the slab."""
    best = None
    lab = None
    for v, k in enumerate(ids):
        m = _mip(prob4d[..., v], idx, axis, half)
        if best is None:
            best, lab = m, np.full(m.shape, k)
        else:
            up = m > best
            best = np.where(up, m, best)
            lab = np.where(up, k, lab)
    rgba = np.zeros((*best.shape, 4), np.float32)
    seen = set()
    for k in np.unique(lab[best >= thr]):
        name = vs.TOPBRAIN_LABELS[int(k)][0]
        if name not in SEG_COLOURS:
            continue
        m = (lab == k) & (best >= thr)
        rgba[m, :3] = matplotlib.colors.to_rgb(SEG_COLOURS[name])
        rgba[m, 3] = 0.95
        seen.add(name)
    return rgba, seen


def main(thr=0.08):
    halle, voxel_mm = mf._load_native_halle()
    R = human.REG_DIR
    mask_img = nib.load(human.MNI_BRAIN_IN_HALLE)
    mask = mask_img.get_fdata().astype(np.float32)
    aff = mask_img.affine
    art = nib.load(human.vessel_layer_in_halle_path(
        'artery_probability')).get_fdata().astype(np.float32)
    vein = nib.load(human.vessel_layer_in_halle_path(
        'vein_density')).get_fdata().astype(np.float32)
    named = {}
    for kind in ('artery', 'vein'):
        p = nib.load(os.path.join(R, vs.halle_segment_prob_filename(kind)))
        ids = sorted(k for k, v in vs.TOPBRAIN_LABELS.items()
                     if v[1] == kind)
        named[kind] = (p.get_fdata().astype(np.float32), ids)

    # slice positions (Halle RAS world mm)
    m1 = human.mni_ras_to_halle_ras(
        [vs.VESSEL_TARGETS['MCA_M1_left'], vs.VESSEL_TARGETS['MCA_M1_right']])
    mid = human.mni_ras_to_halle_ras([(0.0, -20.0, -10.0)])[0]
    world = (mid[0], m1[:, 1].mean(), m1[:, 2].mean())
    idx1 = [int(round((world[d] - aff[d, 3]) / aff[d, d])) for d in range(3)]
    idxn = [int(round(abs(world[d]) / voxel_mm)) for d in range(3)]
    idxn = [min(max(i, 0), halle.shape[d] - 1) for d, i in enumerate(idxn)]

    bone = [halle[idxn[0], :, :].astype(np.float32),
            halle[:, idxn[1], :].astype(np.float32),
            halle[:, :, idxn[2]].astype(np.float32)]
    h_lo, h_hi = np.percentile(halle[::4, ::4, ::4].ravel(), [0.5, 99.5])
    e_nat = mf._native_extents(halle.shape, voxel_mm)
    e_1mm = mf._extents_for_affine(mask, aff)
    titles = [f'sagittal x = {world[0]:.1f} mm',
              f'coronal y = {world[1]:.1f} mm',
              f'axial z = {world[2]:.1f} mm']
    xls = ['A-P (mm)', 'L-R (mm)', 'L-R (mm)']
    yls = ['S-I (mm)', 'S-I (mm)', 'A-P (mm)']
    cols = ['Halle CT (native 0.125 mm)',
            'artery probability (Mouches, n=544)',
            'vein density (Braincharter SWI, n=41)',
            'named segments (TopBrain, n=25)']

    fig, axes = plt.subplots(3, 4, figsize=(20, 13), constrained_layout=True)
    seen_all = set()
    ims = {}
    for r in range(3):
        msl = np.take(mask, idx1[r], axis=r).T
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(np.clip(bone[r].T, h_lo, h_hi), cmap='bone',
                      origin='lower', extent=e_nat[r], vmin=h_lo, vmax=h_hi,
                      interpolation='nearest')
            ax.contour(msl, levels=[0.5], colors=['cyan'], linewidths=0.8,
                       extent=e_1mm[r])
            if c == 1:
                ims['a'] = ax.imshow(
                    _mip(art, idx1[r], r, SLAB_HALF_MM), cmap=ARTERY_CMAP,
                    vmin=0, vmax=0.5, origin='lower', extent=e_1mm[r],
                    interpolation='bilinear')
            elif c == 2:
                ims['v'] = ax.imshow(
                    _mip(vein, idx1[r], r, SLAB_HALF_MM), cmap=VEIN_CMAP,
                    vmin=0, vmax=0.6, origin='lower', extent=e_1mm[r],
                    interpolation='bilinear')
            elif c == 3:
                for kind in ('artery', 'vein'):     # separate layers
                    rgba, seen = _named_rgba(*named[kind], idx1[r], r,
                                             SLAB_HALF_MM, thr)
                    ax.imshow(rgba, origin='lower', extent=e_1mm[r],
                              interpolation='nearest')
                    seen_all |= seen
            ax.set(xlabel=xls[r], ylabel=yls[r], aspect='equal',
                   title=f'{titles[r]}\n{cols[c]}')
            if r > 0:
                mf._to_neurological(ax)
    fig.colorbar(ims['a'], ax=axes[:, 1], location='bottom', shrink=0.6,
                 pad=0.01, label='P(artery), +/-5 mm slab maximum')
    fig.colorbar(ims['v'], ax=axes[:, 2], location='bottom', shrink=0.6,
                 pad=0.01, label='fraction of subjects with a vein, '
                                 '+/-5 mm slab maximum')
    order = [n for n in SEG_COLOURS if n in seen_all]
    merged = {}
    for n in order:                      # L/R share a colour
        merged.setdefault(SEG_COLOURS[n], []).append(n)
    handles = [Patch(color=c, label=(ns[0][2:] if ns[0][:2] in ('L-', 'R-')
                                     else ns[0]))
               for c, ns in merged.items()]
    axes[2, 3].legend(handles=handles, loc='upper center', ncol=5,
                      fontsize=9, frameon=False,
                      bbox_to_anchor=(0.5, -0.16),
                      title=f'probability >= {thr:g}, +/-5 mm slab; '
                            f'arteries warm, veins cool')
    fig.savefig(OUT, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
