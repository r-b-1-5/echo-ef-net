"""Read optional study metadata without requiring annotations for inference."""
import numpy as np
import pandas as pd

from .data.preparation import prepare_study
from .data.sources import (find_column, get_ef_label, locate_dataset_root,
                           normalize_stem, trace_rows_to_array)


def dataset_studies(data_root, split, study_ids=None, limit=None, image_size=112):
    root, file_path, trace_path = locate_dataset_root(data_root)
    files, traces = pd.read_csv(file_path), pd.read_csv(trace_path)
    filename = find_column(files, ['FileName', 'filename', 'video', 'video_name'])
    split_col = find_column(files, ['Split'])
    aliases = {'TRAIN': 'train', 'TRAINING': 'train', 'VAL': 'val', 'VALID': 'val',
               'VALIDATION': 'val', 'TEST': 'test', 'TESTING': 'test'}
    files['_key'] = files[filename].astype(str).map(normalize_stem)
    files['_split'] = files[split_col].astype(str).str.strip().str.upper().map(aliases)
    if files['_key'].duplicated().any():
        raise ValueError('Duplicate study IDs in FileList; cannot identify official split')
    selected = files[files['_split'] == split]
    if study_ids:
        wanted = [normalize_stem(x) for x in study_ids]
        if len(set(wanted)) != len(wanted) or not set(wanted).issubset(set(selected['_key'])):
            raise ValueError('Study IDs must be unique and belong to the selected official split')
        selected = selected.set_index('_key', drop=False).loc[wanted].reset_index(drop=True)
    if limit is not None:
        selected = selected.head(limit)
    paths = {}
    for path in (root / 'Videos').rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.avi', '.mp4'):
            if path.stem in paths:
                raise ValueError(f'Duplicate video ID: {path.stem}')
            paths[path.stem] = path
    tf = find_column(traces, ['FileName', 'filename'])
    frame = find_column(traces, ['Frame'])
    cols = {c: find_column(traces, [c]) for c in ('x1', 'y1', 'x2', 'y2')}
    traces['_key'] = traces[tf].astype(str).map(normalize_stem)
    traces['_frame'] = pd.to_numeric(traces[frame], errors='coerce')
    labels = [find_column(files, names, required=False) for names in
              (['EF', 'EjectionFraction', 'Ejection_Fraction'], ['EDV', 'EndDiastolicVolume'], ['ESV', 'EndSystolicVolume'])]
    for _, row in selected.iterrows():
        key = row['_key']
        groups = [(int(f), trace_rows_to_array(g, cols)) for f, g in
                  traces[traces['_key'] == key].dropna(subset=['_frame']).groupby('_frame', sort=False)]
        result, reason = prepare_study(key, row, paths, groups, image_size, *labels)
        ef = get_ef_label(row, *labels)
        yield {'study_id': key, 'split': split, 'video': str(paths[key]) if key in paths else None,
               'file_list': str(file_path), 'tracings': str(trace_path),
               'clinical_ef': float(ef) if np.isfinite(ef) else None,
               'annotation_indices': [f for f, _ in groups],
               'reference': result, 'reference_exclusion_reason': reason}
