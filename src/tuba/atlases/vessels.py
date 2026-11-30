"""Cerebral vessel atlases in MNI space (human pillar).

Arteries and veins as MNI-space layers that warp into the Halle skull
through the same saved MNI -> Halle transform the parcellations use, so
transcranial-Doppler / functional-ultrasound placements can be planned
against vessels and not only grey-matter regions.

Layers (see :data:`LAYERS`; staged by :mod:`tuba.data.fetch_vessels`,
never committed):

=====================  ======  ====================================  ==========
key                    kind    what                                  licence
=====================  ======  ====================================  ==========
``artery_probability`` artery  P(artery) over 544 TOF-MRA subjects   CC0
``artery_radius``      artery  mean lumen radius, mm                 CC0
``artery_radius_sd``   artery  SD of the radius, mm                  CC0
``artery_density``     artery  fraction of 41 subjects with a        GPL-3.0
                               TOF vessel (Braincharter)
``vein_density``       vein    fraction of 41 subjects with an SWI   GPL-3.0
                               vein (Braincharter)
``named_arteries``     artery  arg-max named segment (TopBrain, 25   non-commercial
                               patients; built locally)
``named_veins``        vein    arg-max named vein (TopBrain, CTA)    non-commercial
=====================  ======  ====================================  ==========

Arteries and veins are separate layers throughout and are never merged
into one "vessel" mask.

Template space
--------------
"MNI" is not one grid. Measured against TUBA's template (MNI152 ICBM
2009a nonlinear symmetric, 1 mm, :mod:`tuba.atlases.mni152`):

* Mouches & Forkert sits on the FSL MNI152 (6th-generation, NLin6Asym)
  0.5 mm grid (364 x 436 x 364, stored LAS). Its mean TOF image
  registers rigidly to the NLin6Asym T1 with 0.3-0.8 mm residual and to
  TUBA's 2009a T1 with 1.3-1.5 mm, i.e. the known 6th-gen vs 2009
  template difference; the midline arteries sit +0.8 to +1.1 mm right
  of the 2009a midline.
* Braincharter is on its own cropped 0.6 mm RAS grid (252 x 312 x 268);
  it ships no anatomical image, so it is checked vessel-to-vessel: it is
  1.3-1.7 mm from Mouches (mostly left-right), and its midline vessels
  (basilar, straight sinus, superior sagittal sinus) are within 0.6 mm
  of the 2009a midline.
* The TopBrain-derived named maps are registered to TUBA's 2009a
  template directly, so they carry no template-variant offset.

The loaders return each layer on its native grid by default (the
affines are correct, so anything that resamples in world coordinates
-- ANTs, :func:`nibabel.processing.resample_from_to` -- is right) and
on TUBA's 1 mm template grid with ``grid='template'``. The 1-2 mm
template-variant residual is *not* corrected: it is below the between-
subject spread of every vessel here and comparable to the 1 mm grid of
the MNI -> Halle registration.

Licences
--------
The CC0 Mouches layers can be used alone. The Braincharter layers are
GPL-3.0 (the licence of the releasing repository). Everything derived
from TopBrain -- the named probability / arg-max maps and
:func:`vessel_targets` -- inherits the TopBrain terms: non-commercial
use, source must be cited (TopBrain 2025 challenge; TopCoW pre-print
arXiv:2312.17670), commercial use needs the data owner's permission
(University Hospital Zurich). The morphometric cross-check values from
the TopCoW centreline release are CC BY-NC 4.0.

Known gaps
----------
* No source labels the superficial Sylvian (middle cerebral) veins
  individually; only the Braincharter SWI density shows them.
* The MNI layers are population maps: location and likelihood, not one
  person's vessel paths. The Halle skull has no vessels of its own.
* The Braincharter TOF "artery" density also lights up the dural
  sinuses and the brain surface (TOF inflow in large veins plus
  vesselness at the mask edge); use ``artery_probability`` or the named
  map when arteries must be separated from veins.
* TopBrain patients were imaged for suspected stroke; occluded or
  absent segments lower the probability of the affected label.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DEFAULT_DIR = '~/.cache/tuba/human/atlas/vessels'


def vessel_dir() -> str:
    """Root of the staged vessel atlases (``TUBA_HUMAN_VESSEL_DIR`` or
    ``~/.cache/tuba/human/atlas/vessels``)."""
    return os.environ.get('TUBA_HUMAN_VESSEL_DIR',
                          os.path.expanduser(_DEFAULT_DIR))


def topbrain_dir() -> str:
    return os.path.join(vessel_dir(), 'topbrain')


def topbrain_derived_dir() -> str:
    """Where ``docs/human/build_vessel_labels.py`` writes the named
    maps. Kept apart from the CC0 / GPL layers because its contents
    inherit the TopBrain non-commercial terms."""
    return os.path.join(vessel_dir(), 'derived_topbrain')


def topcow_centerlines_dir() -> str:
    return os.path.join(vessel_dir(), 'topcow_centerlines')


# ---------------------------------------------------------------------------
# Layer catalogue
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VesselLayer:
    """Path-binding for one MNI-space vessel layer.

    ``kind`` is ``'artery'`` or ``'vein'`` (never both). ``relpath`` is
    relative to :func:`vessel_dir`. ``scale`` multiplies the stored
    values on load (the Mouches probability is stored in percent).
    ``labelled`` layers are integer label volumes (nearest-neighbour /
    ``genericLabel`` when resampled); the rest are continuous.
    ``producer`` is the module or script that puts the file on disk.
    """
    key: str
    kind: str
    name: str
    relpath: str
    quantity: str
    units: str
    license: str
    citation: str
    producer: str
    native_space: str
    scale: float = 1.0
    labelled: bool = False

    @property
    def path(self) -> str:
        return os.path.join(vessel_dir(), self.relpath)


_MOUCHES = ('Mouches & Forkert, A statistical atlas of cerebral arteries '
            'generated using multi-center MRA datasets from healthy '
            'subjects, Sci Data 6:29, 2019')
_BERNIER = ('Bernier, Cunnane & Whittingstall, The morphology of the human '
            'cerebrovascular system, Hum Brain Mapp 39(12):4962-4975, 2018')
_TOPBRAIN = ('TopBrain 2025 challenge data (zenodo.org/records/16878417); '
             'cite Yang et al., TopCoW, arXiv:2312.17670')
_NLIN6 = 'FSL MNI152 (NLin6Asym) 0.5 mm, LAS'
_BC_GRID = 'MNI152, cropped 0.6 mm RAS grid'
_09A = 'MNI152 ICBM 2009a nonlinear symmetric, 1 mm (TUBA template)'

LAYERS = {
    'artery_probability': VesselLayer(
        key='artery_probability', kind='artery',
        name='Artery occurrence probability (544 TOF-MRA subjects)',
        relpath='mouches_forkert/vesselProbabilities.nii.gz',
        quantity='probability', units='fraction [0, 1]',
        license='CC0-1.0', citation=_MOUCHES,
        producer='tuba.data.fetch_vessels', native_space=_NLIN6,
        scale=0.01),
    'artery_radius': VesselLayer(
        key='artery_radius', kind='artery',
        name='Mean artery lumen radius',
        relpath='mouches_forkert/vesselRadius.nii.gz',
        quantity='radius', units='mm',
        license='CC0-1.0', citation=_MOUCHES,
        producer='tuba.data.fetch_vessels', native_space=_NLIN6),
    'artery_radius_sd': VesselLayer(
        key='artery_radius_sd', kind='artery',
        name='Standard deviation of the artery lumen radius',
        relpath='mouches_forkert/vesselRadiusStd.nii.gz',
        quantity='radius SD', units='mm',
        license='CC0-1.0', citation=_MOUCHES,
        producer='tuba.data.fetch_vessels', native_space=_NLIN6),
    'artery_density': VesselLayer(
        key='artery_density', kind='artery',
        name='Artery density, Braincharter TOF (41 subjects)',
        relpath='braincharter/mean_Ved_ToF_Thresh.nii.gz',
        quantity='fraction of subjects with a TOF vessel',
        units='fraction [0, 1]',
        license='GPL-3.0', citation=_BERNIER,
        producer='tuba.data.fetch_vessels', native_space=_BC_GRID),
    'vein_density': VesselLayer(
        key='vein_density', kind='vein',
        name='Vein density, Braincharter SWI (41 subjects)',
        relpath='braincharter/mean_Ved_swi_Thresh.nii.gz',
        quantity='fraction of subjects with an SWI vein',
        units='fraction [0, 1]',
        license='GPL-3.0', citation=_BERNIER,
        producer='tuba.data.fetch_vessels', native_space=_BC_GRID),
    'named_arteries': VesselLayer(
        key='named_arteries', kind='artery',
        name='Named artery segments, arg-max (TopBrain, 25 patients)',
        relpath='derived_topbrain/topbrain_arteries_maxprob_mni09a_1mm.nii.gz',
        quantity='label id (TOPBRAIN_LABELS)', units='label',
        license='non-commercial; cite source (TopBrain terms)',
        citation=_TOPBRAIN,
        producer='docs/human/build_vessel_labels.py', native_space=_09A,
        labelled=True),
    'named_veins': VesselLayer(
        key='named_veins', kind='vein',
        name='Named veins / sinuses, arg-max (TopBrain CTA, 25 patients)',
        relpath='derived_topbrain/topbrain_veins_maxprob_mni09a_1mm.nii.gz',
        quantity='label id (TOPBRAIN_LABELS)', units='label',
        license='non-commercial; cite source (TopBrain terms)',
        citation=_TOPBRAIN,
        producer='docs/human/build_vessel_labels.py', native_space=_09A,
        labelled=True),
}

# Unthresholded Braincharter means (mean vesselness response, arbitrary
# 0-1000 units) -- alternatives to the thresholded densities above.
_UNTHRESHOLDED = {
    'artery_density': 'braincharter/mean_Ved_ToF_filt.nii.gz',
    'vein_density': 'braincharter/mean_Ved_swi_filt.nii.gz',
}

# Per-label probability stacks behind the two named layers.
NAMED_PROB_FILES = {
    'artery': 'derived_topbrain/topbrain_arteries_prob_mni09a_1mm.nii.gz',
    'vein': 'derived_topbrain/topbrain_veins_prob_mni09a_1mm.nii.gz',
}

# TUBA's MNI152 ICBM 2009a 1 mm template grid (shape, voxel -> RAS mm).
TEMPLATE_SHAPE = (197, 233, 189)
TEMPLATE_AFFINE = ((1.0, 0.0, 0.0, -98.0),
                   (0.0, 1.0, 0.0, -134.0),
                   (0.0, 0.0, 1.0, -72.0),
                   (0.0, 0.0, 0.0, 1.0))


def available_layers(kind: Optional[str] = None):
    """Catalogue of vessel layers; ``kind='artery'`` / ``'vein'``
    filters."""
    return [v for v in LAYERS.values() if kind is None or v.kind == kind]


def get_layer(key: str) -> VesselLayer:
    if key not in LAYERS:
        raise KeyError(f'Unknown vessel layer {key!r}. '
                       f'Known: {sorted(LAYERS)}.')
    return LAYERS[key]


def _require(path, producer):
    if not os.path.exists(path):
        how = (f'python -m {producer}' if producer.startswith('tuba.')
               else f'python {producer}')
        raise FileNotFoundError(
            f'Vessel layer file not found: {path}. Run `{how}` '
            f'(see tuba/data/sources.toml, atlas.vessels_*).')


def _to_template(img, labelled):
    import numpy as np
    from nibabel.processing import resample_from_to
    out = resample_from_to(
        img, (TEMPLATE_SHAPE, np.array(TEMPLATE_AFFINE)),
        order=0 if labelled else 1)
    return out


def load_layer(key: str, grid: str = 'native', thresholded: bool = True):
    """Load a vessel layer; returns ``(volume, affine_4x4)``.

    ``grid='native'`` keeps the atlas's own grid (0.5 mm Mouches,
    0.6 mm Braincharter, 1 mm named maps); ``grid='template'``
    resamples onto TUBA's 1 mm MNI152 2009a grid (trilinear; nearest
    for label volumes). The affine maps voxel indices to MNI RAS mm.

    ``thresholded=False`` swaps the two Braincharter densities for the
    unthresholded mean vesselness (arbitrary 0-1000 units).
    """
    import numpy as np
    import nibabel as nib
    layer = get_layer(key)
    path = layer.path
    if not thresholded:
        if key not in _UNTHRESHOLDED:
            raise ValueError(f'{key!r} has no unthresholded variant')
        path = os.path.join(vessel_dir(), _UNTHRESHOLDED[key])
    _require(path, layer.producer)
    if grid not in ('native', 'template'):
        raise ValueError("grid must be 'native' or 'template'")
    img = nib.load(path)
    if grid == 'template' and not (
            img.shape[:3] == TEMPLATE_SHAPE
            and np.allclose(img.affine, TEMPLATE_AFFINE)):
        img = _to_template(img, layer.labelled)
    if layer.labelled:
        vol = np.asanyarray(img.dataobj).astype(np.uint8)
    else:
        vol = np.asanyarray(img.dataobj).astype(np.float32)
        if layer.scale != 1.0 and thresholded:
            vol *= np.float32(layer.scale)
    return vol, np.array(img.affine, dtype=np.float64)


def artery_probability(grid='native'):
    """Mouches & Forkert artery occurrence probability in ``[0, 1]``
    (the file stores percent). Returns ``(volume, affine)``."""
    return load_layer('artery_probability', grid=grid)


def artery_radius(grid='native'):
    """Mouches & Forkert mean artery lumen radius, mm (0 where no
    subject had a vessel). Returns ``(volume, affine)``."""
    return load_layer('artery_radius', grid=grid)


def artery_radius_sd(grid='native'):
    """Between-subject SD of the artery radius, mm."""
    return load_layer('artery_radius_sd', grid=grid)


def artery_density(grid='native', thresholded=True):
    """Braincharter TOF artery density (fraction of 41 subjects).
    Also bright on the dural sinuses -- see the module docstring."""
    return load_layer('artery_density', grid=grid, thresholded=thresholded)


def vein_density(grid='native', thresholded=True):
    """Braincharter SWI vein density (fraction of 41 subjects)."""
    return load_layer('vein_density', grid=grid, thresholded=thresholded)


# ---------------------------------------------------------------------------
# Named segments (TopBrain)
# ---------------------------------------------------------------------------
# TUBA label id -> (name, kind, modalities that annotate it).
# Ids 1-34 are the TopBrain ids shared by CTA and MRA. 35-40 are the
# CTA-only veins (TopBrain CTA ids 35-40). 41-48 are the MRA-only
# extracranial arteries, which TopBrain numbers 35-42 on MRA; they are
# shifted here so one id never means a vein on CTA and an artery on MRA.
_BOTH = ('ct', 'mr')
TOPBRAIN_LABELS = {
    1: ('BA', 'artery', _BOTH),
    2: ('R-P1P2', 'artery', _BOTH), 3: ('L-P1P2', 'artery', _BOTH),
    4: ('R-ICA', 'artery', _BOTH), 5: ('R-M1', 'artery', _BOTH),
    6: ('L-ICA', 'artery', _BOTH), 7: ('L-M1', 'artery', _BOTH),
    8: ('R-Pcom', 'artery', _BOTH), 9: ('L-Pcom', 'artery', _BOTH),
    10: ('Acom', 'artery', _BOTH),
    11: ('R-A1A2', 'artery', _BOTH), 12: ('L-A1A2', 'artery', _BOTH),
    13: ('R-A3', 'artery', _BOTH), 14: ('L-A3', 'artery', _BOTH),
    15: ('3rd-A2', 'artery', _BOTH), 16: ('3rd-A3', 'artery', _BOTH),
    17: ('R-M2', 'artery', _BOTH), 18: ('R-M3', 'artery', _BOTH),
    19: ('L-M2', 'artery', _BOTH), 20: ('L-M3', 'artery', _BOTH),
    21: ('R-P3P4', 'artery', _BOTH), 22: ('L-P3P4', 'artery', _BOTH),
    23: ('R-VA', 'artery', _BOTH), 24: ('L-VA', 'artery', _BOTH),
    25: ('R-SCA', 'artery', _BOTH), 26: ('L-SCA', 'artery', _BOTH),
    27: ('R-AICA', 'artery', _BOTH), 28: ('L-AICA', 'artery', _BOTH),
    29: ('R-PICA', 'artery', _BOTH), 30: ('L-PICA', 'artery', _BOTH),
    31: ('R-AChA', 'artery', _BOTH), 32: ('L-AChA', 'artery', _BOTH),
    33: ('R-OA', 'artery', _BOTH), 34: ('L-OA', 'artery', _BOTH),
    35: ('VoG', 'vein', ('ct',)), 36: ('StS', 'vein', ('ct',)),
    37: ('ICVs', 'vein', ('ct',)),
    38: ('R-BVR', 'vein', ('ct',)), 39: ('L-BVR', 'vein', ('ct',)),
    40: ('SSS', 'vein', ('ct',)),
    41: ('R-ECA', 'artery', ('mr',)), 42: ('L-ECA', 'artery', ('mr',)),
    43: ('R-STA', 'artery', ('mr',)), 44: ('L-STA', 'artery', ('mr',)),
    45: ('R-MaxA', 'artery', ('mr',)), 46: ('L-MaxA', 'artery', ('mr',)),
    47: ('R-MMA', 'artery', ('mr',)), 48: ('L-MMA', 'artery', ('mr',)),
}

TOPBRAIN_LONG_NAMES = {
    'BA': 'basilar artery', 'ICA': 'internal carotid artery',
    'M1': 'middle cerebral artery, sphenoidal segment',
    'M2': 'middle cerebral artery, insular segment',
    'M3': 'middle cerebral artery, opercular segment',
    'A1A2': 'anterior cerebral artery A1+A2',
    'A3': 'anterior cerebral artery A3',
    'P1P2': 'posterior cerebral artery P1+P2',
    'P3P4': 'posterior cerebral artery P3+P4',
    'Pcom': 'posterior communicating artery',
    'Acom': 'anterior communicating artery',
    'VA': 'vertebral artery', 'SCA': 'superior cerebellar artery',
    'AICA': 'anterior inferior cerebellar artery',
    'PICA': 'posterior inferior cerebellar artery',
    'AChA': 'anterior choroidal artery', 'OA': 'ophthalmic artery',
    'VoG': 'vein of Galen', 'StS': 'straight sinus',
    'ICVs': 'internal cerebral veins',
    'BVR': 'basal vein of Rosenthal', 'SSS': 'superior sagittal sinus',
    'ECA': 'external carotid artery',
    'STA': 'superficial temporal artery',
    'MaxA': 'maxillary artery', 'MMA': 'middle meningeal artery',
}

# Upstream (parent) and downstream (child) labels, used to orient each
# segment: its proximal point is where it touches a parent, its distal
# point where it touches a child. For veins "proximal" is the upstream
# end in the direction of flow (towards the torcular is distal).
TOPBRAIN_PARENTS = {
    1: (23, 24),
    2: (1, 8), 3: (1, 9), 5: (4,), 7: (6,), 8: (4,), 9: (6,),
    11: (4,), 12: (6,), 13: (11,), 14: (12,), 15: (10,), 16: (15,),
    17: (5,), 18: (17,), 19: (7,), 20: (19,), 21: (2,), 22: (3,),
    25: (1,), 26: (1,), 27: (1,), 28: (1,), 29: (23,), 30: (24,),
    31: (4,), 32: (6,), 33: (4,), 34: (6,),
    35: (37, 38, 39), 36: (35,),
    43: (41,), 44: (42,), 45: (41,), 46: (42,), 47: (45,), 48: (46,),
}
TOPBRAIN_CHILDREN = {
    1: (2, 3), 4: (5, 11), 6: (7, 12), 5: (17,), 7: (19,),
    17: (18,), 19: (20,), 11: (13,), 12: (14,), 2: (21,), 3: (22,),
    23: (1,), 24: (1,), 37: (35,), 38: (35,), 39: (35,), 35: (36,),
}
# Fallback when no parent label touches the segment: the proximal end is
# the one furthest *against* this direction (MNI RAS).
TOPBRAIN_PROXIMAL_DIRECTION = {
    1: (0, 0, 1), 4: (0, 0, 1), 6: (0, 0, 1), 23: (0, 0, 1), 24: (0, 0, 1),
    41: (0, 0, 1), 42: (0, 0, 1),
    5: (1, 0, 0), 7: (-1, 0, 0), 17: (1, 0, 0), 19: (-1, 0, 0),
    18: (1, 0, 0), 20: (-1, 0, 0),
    2: (0, -1, 0), 3: (0, -1, 0), 21: (0, -1, 0), 22: (0, -1, 0),
    11: (0, 1, 0), 12: (0, 1, 0), 13: (0, 0, 1), 14: (0, 0, 1),
    36: (0, -1, 0), 37: (0, -1, 0), 38: (0, -1, 0), 39: (0, -1, 0),
    40: (0, -1, 0),
}

_NAME_TO_ID = {v[0]: k for k, v in TOPBRAIN_LABELS.items()}


def topbrain_native_id(tuba_id: int, modality: str) -> int:
    """TUBA label id -> the id used in a TopBrain ``ct`` / ``mr`` label
    volume."""
    name, _, mods = TOPBRAIN_LABELS[tuba_id]
    if modality not in mods:
        raise ValueError(f'{name} is not annotated on {modality}')
    if tuba_id >= 41:
        return tuba_id - 6          # MRA extracranial arteries 35-42
    return tuba_id


def _norm_segment(name: str) -> str:
    """Accept ``'L-M1'``, ``'M1_left'``, ``'M1_L'``, ``'left M1'``."""
    s = name.strip()
    if s in _NAME_TO_ID:
        return s
    t = s.replace('-', '_').replace(' ', '_')
    parts = t.split('_')
    sides = {'l': 'L', 'left': 'L', 'r': 'R', 'right': 'R'}
    side = [sides[p.lower()] for p in parts if p.lower() in sides]
    rest = [p for p in parts if p.lower() not in sides]
    by_lower = {k.lower(): k for k in _NAME_TO_ID}
    cand = '_'.join(rest)
    for c in ([f'{side[0]}-{cand}'] if side else []) + [cand]:
        if c.lower() in by_lower:
            return by_lower[c.lower()]
    raise KeyError(f'Unknown vessel segment {name!r}. '
                   f'Known: {sorted(_NAME_TO_ID)}')


def segment_id(name: str) -> int:
    """Label id of a named segment (``'L-M1'``, ``'M1_left'``, ...)."""
    return _NAME_TO_ID[_norm_segment(name)]


def segment_kind(name: str) -> str:
    return TOPBRAIN_LABELS[segment_id(name)][1]


def _prob_volume_index(seg_id):
    kind = TOPBRAIN_LABELS[seg_id][1]
    ids = sorted(k for k, v in TOPBRAIN_LABELS.items() if v[1] == kind)
    return kind, ids.index(seg_id)


def segment_probability(name: str):
    """Population probability of one named segment on TUBA's 1 mm MNI
    grid: the mean over TopBrain patients of the fraction of the voxel
    the segment occupies. Returns ``(volume, affine)``.

    Probabilities are low by construction for thin, variable vessels
    (a 1 mm M3 branch rarely lands in the same voxel twice); read them
    as a spatial likelihood, not as "this voxel is M3".
    """
    import numpy as np
    import nibabel as nib
    sid = segment_id(name)
    kind, idx = _prob_volume_index(sid)
    path = os.path.join(vessel_dir(), NAMED_PROB_FILES[kind])
    _require(path, 'docs/human/build_vessel_labels.py')
    img = nib.load(path)
    vol = np.asanyarray(img.dataobj[..., idx], dtype=np.float32)
    return vol, np.array(img.affine, dtype=np.float64)


def segment_mask(name: str, threshold: float = 0.1):
    """Boolean mask ``probability >= threshold`` of a named segment;
    returns ``(mask, affine)``. Guard against an empty mask before
    taking a centroid."""
    vol, aff = segment_probability(name)
    return vol >= float(threshold), aff


def named_labels(kind: str = 'artery', grid: str = 'template',
                 threshold: Optional[float] = None):
    """Arg-max named-segment label volume for ``kind`` (``'artery'`` or
    ``'vein'``); ids index :data:`TOPBRAIN_LABELS`. Returns
    ``(volume_uint8, affine)``.

    With ``threshold=None`` the stored map is returned (voxels whose
    highest segment probability is >= 0.20). At that level the
    proximal trunks survive (ICA, BA, VA, M1, M2, A1A2, A3, P1P2, and
    the vein of Galen, straight sinus, internal cerebral veins and
    superior sagittal sinus) but M3, the communicating arteries and
    the basal veins do not: their peak probability over 25 patients is
    0.08-0.18. Pass a lower ``threshold`` (e.g. 0.05) to recompute the
    arg-max from the probability stack and include them, at the price
    of a blobbier map.
    """
    if kind not in ('artery', 'vein'):
        raise ValueError("kind must be 'artery' or 'vein'")
    if threshold is None:
        return load_layer('named_arteries' if kind == 'artery'
                          else 'named_veins', grid=grid)
    import numpy as np
    import nibabel as nib
    path = os.path.join(vessel_dir(), NAMED_PROB_FILES[kind])
    _require(path, 'docs/human/build_vessel_labels.py')
    img = nib.load(path)
    stack = np.asanyarray(img.dataobj, dtype=np.float32)
    ids = np.array(sorted(k for k, v in TOPBRAIN_LABELS.items()
                          if v[1] == kind), np.uint8)
    lab = ids[stack.argmax(-1)]
    lab[stack.max(-1) < float(threshold)] = 0
    return lab, np.array(img.affine, dtype=np.float64)


# ---------------------------------------------------------------------------
# Named large-vessel targets (MNI RAS mm)
# ---------------------------------------------------------------------------
# Same form as tuba.atlases.mni152.ANATOMICAL_TARGETS_MNI: name ->
# (x, y, z) in MNI152 2009a RAS mm, so a name can be passed straight to
# the placement helper. Keys carry the parent artery (``MCA_M1_left``,
# not ``M1_left``, which in ANATOMICAL_TARGETS_MNI is the motor
# cortex). Each vessel has three entries: ``<name>`` (the
# segment centroid), ``<name>_proximal`` and ``<name>_distal`` (where
# it meets its upstream / downstream neighbour; see TOPBRAIN_PARENTS).
# ``ICA_terminus_*`` is the carotid T (centroid == distal == the
# ICA / M1 / A1 junction; proximal == the centroid of the labelled
# intracranial ICA).
#
# Values are the mean over the TopBrain patients that have the segment
# (n <= 25); the spread table gives the between-patient SD of each
# point (3-D, root-sum-square of the per-axis SDs) and n. The spread is
# wide for M2 / M3 -- a centroid of a branching tree that differs in
# every patient -- so use those as region markers, not vessel positions.
#
# The coordinates are NOT stored in this repository. They are derived
# from TopBrain (non-commercial use, cite the source; see the module
# docstring), so they are read from ``vessel_targets.json``, which
# docs/human/build_vessel_labels.py writes to the local cache. The
# repository itself stays free of TopBrain-derived data.


# The large vessels that get target entries.
PRIMARY_SEGMENTS = (
    'L-ICA', 'R-ICA', 'L-M1', 'R-M1', 'L-M2', 'R-M2', 'L-M3', 'R-M3',
    'L-A1A2', 'R-A1A2', 'L-P1P2', 'R-P1P2', 'BA',
    'VoG', 'StS', 'ICVs', 'L-BVR', 'R-BVR', 'SSS',
)


# Target keys carry the parent artery so that they cannot be confused
# with tuba.atlases.mni152.ANATOMICAL_TARGETS_MNI, where ``M1_left`` is
# the primary motor cortex.
_TARGET_PREFIX = {'M1': 'MCA_M1', 'M2': 'MCA_M2', 'M3': 'MCA_M3',
                  'A1A2': 'ACA_A1A2', 'A3': 'ACA_A3',
                  'P1P2': 'PCA_P1P2', 'P3P4': 'PCA_P3P4'}


def target_key(segment: str) -> str:
    """``'L-M1'`` -> ``'MCA_M1_left'`` (the :func:`vessel_targets`
    key)."""
    s = _norm_segment(segment)
    if s[:2] in ('L-', 'R-'):
        stem = _TARGET_PREFIX.get(s[2:], s[2:])
        return f'{stem}_{"left" if s[0] == "L" else "right"}'
    return s


_TARGET_CACHE = {}


def _target_tables(path: Optional[str] = None):
    if path is None:
        path = os.path.join(topbrain_derived_dir(), 'vessel_targets.json')
    _require(path, 'docs/human/build_vessel_labels.py')
    stamp = (path, os.path.getmtime(path))
    if stamp not in _TARGET_CACHE:
        stats = load_target_statistics(path)['targets']
        targets, spread = {}, {}

        def put(key, ent):
            targets[key] = tuple(round(float(v), 1) for v in ent['mean'])
            spread[key] = (round(float(ent['sd_3d']), 1), int(ent['n']))

        for seg in PRIMARY_SEGMENTS:
            ent = stats.get(seg)
            if ent is None:
                continue
            key = target_key(seg)
            for field, suffix in (('centroid', ''), ('proximal', '_proximal'),
                                  ('distal', '_distal')):
                if field in ent:
                    put(key + suffix, ent[field])
            if seg.endswith('ICA') and 'distal' in ent and 'centroid' in ent:
                side = key.rsplit('_', 1)[1]
                put(f'ICA_terminus_{side}', ent['distal'])
                put(f'ICA_terminus_{side}_proximal', ent['centroid'])
                put(f'ICA_terminus_{side}_distal', ent['distal'])
        _TARGET_CACHE.clear()
        _TARGET_CACHE[stamp] = (targets, spread)
    return _TARGET_CACHE[stamp]


def vessel_targets(path: Optional[str] = None) -> dict:
    """name -> (x, y, z) MNI RAS mm of the named vessel targets, read
    from the locally built ``vessel_targets.json``. Raises
    :class:`FileNotFoundError` naming the build script when it has not
    been run. Inherits the TopBrain terms (non-commercial, cite the
    source)."""
    return dict(_target_tables(path)[0])


def vessel_target_spread(path: Optional[str] = None) -> dict:
    """name -> (between-patient 3-D SD in mm, n patients)."""
    return dict(_target_tables(path)[1])


def __getattr__(name):
    # ``vessels.VESSEL_TARGETS`` / ``vessels.VESSEL_TARGET_SPREAD_MM``
    # are read from the local cache on access (see above).
    if name == 'VESSEL_TARGETS':
        return vessel_targets()
    if name == 'VESSEL_TARGET_SPREAD_MM':
        return vessel_target_spread()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def target_ras(name: str):
    """MNI RAS mm of a vessel target. Accepts a target key
    (``'MCA_M1_left'``, ``'MCA_M1_left_proximal'``) or a TopBrain
    segment name (``'L-M1'``). Needs the locally built target file
    (see :func:`vessel_targets`)."""
    targets = _target_tables()[0]
    if name in targets:
        return targets[name]
    try:
        key = target_key(name)
    except KeyError:
        key = None
    if key in targets:
        return targets[key]
    raise KeyError(f'Unknown vessel target {name!r}. '
                   f'Known: {sorted(targets)}')


def load_target_statistics(path: Optional[str] = None) -> dict:
    """Full per-segment statistics written by the builder
    (``vessel_targets.json``): mean and per-axis SD of the centroid /
    proximal / distal points, chord length, n patients, peak
    probability."""
    import json
    if path is None:
        path = os.path.join(topbrain_derived_dir(), 'vessel_targets.json')
    _require(path, 'docs/human/build_vessel_labels.py')
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Halle (skull-space) products
# ---------------------------------------------------------------------------
def halle_layer_filename(key: str) -> str:
    """File name of a layer warped onto the Halle 1 mm grid by
    ``docs/human/warp_vessels.py`` (lives in the human ``REG_DIR``
    next to the ``*_in_halle.nii.gz`` parcellations)."""
    get_layer(key)
    return f'vessel_{key}_in_halle.nii.gz'


def halle_segment_prob_filename(kind: str) -> str:
    """Per-label probability stack of the named arteries / veins on
    the Halle 1 mm grid."""
    if kind not in ('artery', 'vein'):
        raise ValueError("kind must be 'artery' or 'vein'")
    return f'vessel_named_{kind}_prob_in_halle.nii.gz'
