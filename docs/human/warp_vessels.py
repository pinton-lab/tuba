"""Warp the MNI vessel layers (:mod:`tuba.atlases.vessels`) into Halle
skull space with the saved MNI -> Halle forward transform -- the vessel
counterpart of ``warp_atlases.py``.

Outputs land in ``REG_DIR`` next to the parcellations::

  vessel_<layer key>_in_halle.nii.gz          one per layer
  vessel_named_artery_prob_in_halle.nii.gz    4-D, one volume / segment
  vessel_named_vein_prob_in_halle.nii.gz

Arteries and veins are separate files. The registration is not
re-derived. Run after ``python -m tuba.data.fetch_vessels`` (and
``build_vessel_labels.py`` for the named layers)::

    PYTHONPATH=src python docs/human/warp_vessels.py [--force]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'src'))
from tuba.species import human  # noqa: E402

if __name__ == '__main__':
    out = human.warp_vessels_to_halle(force='--force' in sys.argv)
    print(f'{len(out)} vessel product(s) on the Halle grid.')
