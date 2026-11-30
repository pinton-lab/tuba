"""Fetch / stage the cerebral-vessel atlases used by
:mod:`tuba.atlases.vessels` (human pillar).

Five datasets, four licences (see ``sources.toml``, keys
``atlas.vessels_*``):

==========================  =========================================  ==========
dataset key                 what                                       licence
==========================  =========================================  ==========
``mouches_forkert``         artery probability / mean radius / radius  CC0
                            SD / mean TOF, 544 subjects, MNI 0.5 mm
``braincharter``            mean VED-filtered TOF (arteries) and SWI   GPL-3.0
                            (veins), 41 subjects, MNI 0.5 mm
``braincharter_regional``   the same averaged over Harvard-Oxford /    GPL-3.0
                            FreeSurfer / MSDL / BASC regions (opt-in)
``topbrain``                25 paired CTA + MRA with voxel labels      non-commercial,
                            (named arteries + veins), native space     cite source
``topcow_centerlines``      CoW centreline morphometrics (.json);      CC BY-NC 4.0
                            graphs / meshes (.vtp) with ``--all``
==========================  =========================================  ==========

Files land under ``~/.cache/tuba/human/atlas/vessels/<dataset>/``
(override with ``TUBA_HUMAN_VESSEL_DIR``). Nothing is written into the
repo. Re-running is a no-op for files already staged.

Usage::

    # from the network
    python -m tuba.data.fetch_vessels

    # from a local copy (no network), e.g. a folder holding
    #   mouches_forkert/*.nii.gz, braincharter/*.zip, topbrain/*.zip,
    #   topcow_centerlines/*.zip
    python -m tuba.data.fetch_vessels --source-dir /path/to/atlases

    # a subset; symlink loose files instead of copying
    python -m tuba.data.fetch_vessels --datasets mouches_forkert braincharter --link

Network notes: zenodo.org answers 403 to its REST API and to requests
with the default ``Python-urllib`` User-Agent from some networks; the
direct ``.../files/<name>?download=1`` URLs work with a browser
User-Agent, which is what this fetcher sends.

Safety: the archives are untrusted input. Members are extracted one by
one by allow-listed pattern (NIfTI / JSON / TXT / VTP only), into an
empty per-dataset directory, with path-traversal and symlink members
rejected. Nothing inside an archive is executed (the Braincharter
*repository* ships binaries; the release zips used here hold only maps,
and anything else in them is skipped).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import stat
import sys
import urllib.request
import zipfile

DEST = os.environ.get(
    'TUBA_HUMAN_VESSEL_DIR',
    os.path.expanduser('~/.cache/tuba/human/atlas/vessels'))

_UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
       '(KHTML, like Gecko) Chrome/120.0 Safari/537.36')

_FIGSHARE = 'https://ndownloader.figshare.com/files'
_BRAINCHARTER = ('https://github.com/braincharter/vasculature/releases/'
                 'download/Atlas_v1.0')

# dataset -> list of items. Each item:
#   name     : file name in the upstream release (also the name looked up
#              under <source-dir>/<dataset>/)
#   url      : direct-download URL
#   sha256   : pinned hash of the upstream file (verified on stage)
#   extract  : None for a loose file, else a list of fnmatch patterns of
#              archive members to extract (matched against the member
#              path with its top-level folder stripped)
#   extract_all : extra patterns only extracted with --all
DATASETS = {
    'mouches_forkert': [
        dict(name='vesselProbabilities.nii.gz',
             url=f'{_FIGSHARE}/14460467',
             sha256='a7ed98c5bf75cbd70e334325446f02db503d8a21129cff7276355e4a7ee4b919'),
        dict(name='vesselRadius.nii.gz',
             url=f'{_FIGSHARE}/14475920',
             sha256='b17fee70e63e69b1c24413a01cafa0b26506c384cf464ad53ef72a7378515c4f'),
        dict(name='vesselRadiusStd.nii.gz',
             url=f'{_FIGSHARE}/14460470',
             sha256='7248320ec57f12135251d74b1c1d71104196d1d053de59880a9387628354be45'),
        dict(name='tofAverage.nii.gz',
             url=f'{_FIGSHARE}/14460461',
             sha256='d8fecb4d9e3a53048a2720ae740e0d60fd05c42b9fd287333484afafc93d5c8b'),
    ],
    'braincharter': [
        dict(name='Template_MNI_2018_41_subjects.zip',
             url=f'{_BRAINCHARTER}/Template_MNI_2018_41_subjects.zip',
             sha256='ba8014f0995cebabddb59571ab19e0d07ffafa69fba86373809cd335aa06ac99',
             extract=['mean_Ved_*.nii.gz'],
             # per-subject 4-D stacks (~0.4 GB) are opt-in
             extract_all=['CAT_*.nii.gz']),
    ],
    'braincharter_regional': [
        dict(name='Regional_atlas_vasculature_41.subjects.zip',
             url=f'{_BRAINCHARTER}/Regional_atlas_vasculature_41.subjects.zip',
             sha256='89f9bda08eec16dc07f14e1183ec45e8bd342214dd096f75417a851bbf8654dd',
             extract=['MEAN_*.nii.gz', '*_3D.nii.gz'],
             extract_all=['CAT_*.nii.gz', '*_4D.nii.gz']),
    ],
    'topbrain': [
        dict(name='TopBrain_Data_Release_Batches1n2_081425.zip',
             url=('https://zenodo.org/records/16878417/files/'
                  'TopBrain_Data_Release_Batches1n2_081425.zip?download=1'),
             sha256='ab372da378067f7ca787f9c73eb0f436e74b99f7bf21b188e0bd1cbfc0ce98f9',
             extract=['License.txt', 'README.txt',
                      'itksnap_labelmap_txt/*.txt',
                      'imagesTr_topbrain_ct/*.nii.gz',
                      'imagesTr_topbrain_mr/*.nii.gz',
                      'labelsTr_topbrain_ct/*.nii.gz',
                      'labelsTr_topbrain_mr/*.nii.gz']),
    ],
    'topcow_centerlines': [
        dict(name='CoW_Centerline_Data.zip',
             url=('https://zenodo.org/records/17358162/files/'
                  'CoW_Centerline_Data.zip?download=1'),
             sha256='9df038908c6238dd4ebecfced7c73b3dbd0ed9b9c234006abb881a25513fcc57',
             extract=['License.txt', 'README.txt',
                      'cow_features/*.json', 'cow_nodes/*.json',
                      'cow_variants/*.json'],
             extract_all=['cow_graphs/*.vtp', 'cow_meshes/*.vtp']),
    ],
}

# Datasets staged when --datasets is not given (the regional
# Braincharter averages are not used by tuba.atlases.vessels).
DEFAULT_DATASETS = ('mouches_forkert', 'braincharter', 'topbrain',
                    'topcow_centerlines')

_SAFE_SUFFIXES = ('.nii.gz', '.nii', '.json', '.txt', '.vtp')


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _verify(path, expected, what):
    if not expected:
        return
    got = _sha256(path)
    if got != expected:
        raise RuntimeError(
            f'sha256 mismatch for {what}: expected {expected}, got {got} '
            f'({path}). Refusing to stage it.')
    print(f'  sha256 ok  {what}')


def _download(url, out):
    print(f'  GET     {url}')
    tmp = out + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': _UA})
    with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.rename(tmp, out)
    print(f'  saved   {out} ({os.path.getsize(out)/1e6:.1f} MB)')
    return out


def _member_relpath(name):
    """Archive member path with the top-level release folder stripped,
    or ``None`` if the member must be skipped (directory, macOS
    resource fork, unsafe path, unexpected file type)."""
    if name.endswith('/'):
        return None
    parts = name.split('/')
    if any(p in ('', '.', '..') for p in parts) or name.startswith('/'):
        return None
    if parts[0] == '__MACOSX' or parts[-1].startswith('.'):
        return None
    if len(parts) < 2:
        return None
    rel = '/'.join(parts[1:])
    if not rel.lower().endswith(_SAFE_SUFFIXES):
        return None
    return rel


def _extract(zip_path, patterns, dest_dir):
    """Extract allow-listed members of ``zip_path`` into ``dest_dir``
    (top-level folder stripped). Returns (n_written, n_cached)."""
    n_new = n_old = 0
    root = os.path.realpath(dest_dir)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            rel = _member_relpath(info.filename)
            if rel is None:
                continue
            if not any(fnmatch.fnmatch(rel, p) for p in patterns):
                continue
            # reject symlink members outright
            if stat.S_ISLNK(info.external_attr >> 16):
                print(f'  SKIP symlink member {info.filename!r}')
                continue
            out = os.path.realpath(os.path.join(root, rel))
            if os.path.commonpath([root, out]) != root:
                print(f'  SKIP unsafe member {info.filename!r}')
                continue
            if os.path.exists(out) and os.path.getsize(out) == info.file_size:
                n_old += 1
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + '.part'
            with zf.open(info) as src, open(tmp, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.rename(tmp, out)
            n_new += 1
    return n_new, n_old


def _stage_item(dataset, item, source_dir, link, fetch_all, keep_archives):
    dest_dir = os.path.join(DEST, dataset)
    os.makedirs(dest_dir, exist_ok=True)
    name = item['name']
    patterns = item.get('extract')
    local = (os.path.join(source_dir, dataset, name)
             if source_dir else None)

    if patterns is None:                       # loose file
        out = os.path.join(dest_dir, name)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f'  cached  {out} ({os.path.getsize(out)/1e6:.1f} MB)')
            return
        if local is not None:
            if not os.path.exists(local):
                raise FileNotFoundError(
                    f'{local} not found under --source-dir')
            _verify(local, item.get('sha256'), name)
            if link:
                os.symlink(os.path.realpath(local), out)
                print(f'  linked  {out} -> {local}')
            else:
                shutil.copyfile(local, out + '.part')
                os.rename(out + '.part', out)
                print(f'  copied  {out} ({os.path.getsize(out)/1e6:.1f} MB)')
        else:
            _download(item['url'], out)
            try:
                _verify(out, item.get('sha256'), name)
            except RuntimeError:
                os.rename(out, out + '.bad')
                raise
        return

    # archive: extract straight from the local copy when one is given;
    # otherwise download into <dest>/_archives first.
    if fetch_all:
        patterns = patterns + item.get('extract_all', [])
    marker = os.path.join(dest_dir, f'.staged_{name}'
                          + ('_all' if fetch_all else ''))
    if os.path.exists(marker):
        print(f'  cached  {dest_dir}/ (from {name})')
        return
    downloaded = False
    if local is not None:
        if not os.path.exists(local):
            raise FileNotFoundError(f'{local} not found under --source-dir')
        zip_path = local
    else:
        arch_dir = os.path.join(DEST, '_archives')
        os.makedirs(arch_dir, exist_ok=True)
        zip_path = os.path.join(arch_dir, name)
        if not (os.path.exists(zip_path) and os.path.getsize(zip_path) > 0):
            _download(item['url'], zip_path)
            downloaded = True
    _verify(zip_path, item.get('sha256'), name)
    n_new, n_old = _extract(zip_path, patterns, dest_dir)
    print(f'  extracted {n_new} file(s) ({n_old} already present) '
          f'-> {dest_dir}/')
    if n_new + n_old == 0:
        raise RuntimeError(f'no members of {name} matched {patterns}')
    with open(marker, 'w') as f:
        f.write(item.get('sha256', '') + '\n')
    if downloaded and not keep_archives:
        os.remove(zip_path)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source-dir', default=os.environ.get(
        'TUBA_VESSEL_SOURCE_DIR'),
        help='local folder holding <dataset>/<file> copies; when given, '
             'nothing is downloaded (env: TUBA_VESSEL_SOURCE_DIR)')
    ap.add_argument('--datasets', nargs='+', choices=sorted(DATASETS),
                    default=list(DEFAULT_DATASETS))
    ap.add_argument('--link', action='store_true',
                    help='symlink loose files from --source-dir instead '
                         'of copying them')
    ap.add_argument('--all', action='store_true', dest='fetch_all',
                    help='also extract the heavy optional members '
                         '(per-subject 4-D stacks, .vtp graphs/meshes)')
    ap.add_argument('--keep-archives', action='store_true',
                    help='keep downloaded zips under <dest>/_archives')
    args = ap.parse_args(argv)

    os.makedirs(DEST, exist_ok=True)
    print(f'Staging vessel atlases into {DEST}')
    if args.source_dir:
        print(f'  (local source: {args.source_dir}; no network)')
    for ds in args.datasets:
        print(f'[{ds}]')
        for item in DATASETS[ds]:
            _stage_item(ds, item, args.source_dir, args.link,
                        args.fetch_all, args.keep_archives)
    print('\nAll staged.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
