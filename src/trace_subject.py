"""Trace one study through the shared preparation logic."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from .data.preparation import prepare_study
from .data.sources import find_column, get_ef_label, locate_dataset_root, normalize_stem, trace_rows_to_array


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--study-id', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--image-size', type=int, default=112)
    parser.add_argument('--predictions-csv')
    args = parser.parse_args(argv)
    if args.image_size <= 0:
        parser.error('--image-size must be positive')
    root, file_path, trace_path = locate_dataset_root(args.data_root)
    files, traces = pd.read_csv(file_path), pd.read_csv(trace_path)
    file_col = find_column(files, ['FileName', 'filename', 'video', 'video_name'])
    split_col = find_column(files, ['Split', 'split'])
    key = normalize_stem(args.study_id)
    matches = files[files[file_col].astype(str).map(normalize_stem) == key]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one FileList row for {key!r}; found {len(matches)}')
    row = matches.iloc[0]
    aliases = {'TRAIN': 'train', 'TRAINING': 'train', 'VAL': 'val', 'VALID': 'val', 'VALIDATION': 'val', 'TEST': 'test', 'TESTING': 'test'}
    split = aliases.get(str(row[split_col]).strip().upper())
    tfile = find_column(traces, ['FileName', 'filename'])
    frame = find_column(traces, ['Frame', 'frame'])
    columns = {c: find_column(traces, [c]) for c in ('x1', 'y1', 'x2', 'y2')}
    subset = traces[traces[tfile].astype(str).map(normalize_stem) == key].copy()
    subset['_frame'] = pd.to_numeric(subset[frame], errors='coerce')
    groups = [(int(f), trace_rows_to_array(g, columns)) for f, g in subset.dropna(subset=['_frame']).groupby('_frame', sort=False)]
    videos = [p for p in (root / 'Videos').rglob('*') if p.is_file() and p.suffix.lower() in ('.avi', '.mp4') and p.stem == key]
    if len(videos) > 1:
        raise ValueError(f'Duplicate videos for {key!r}')
    label_cols = [find_column(files, names, required=False) for names in (['EF', 'EjectionFraction', 'Ejection_Fraction'], ['EDV', 'EndDiastolicVolume'], ['ESV', 'EndSystolicVolume'])]
    result, reason = prepare_study(key, row, {key: videos[0]} if videos else {}, groups, args.image_size, *label_cols)
    if split is None:
        result, reason = None, 'unrecognized_official_split'
    report = {'study_id': key, 'source_files': {'file_list': str(file_path), 'tracings': str(trace_path), 'video': str(videos[0]) if videos else None}, 'official_split': split, 'preprocessing': {'status': 'usable' if result else 'excluded', 'reason': reason}, 'saved_prediction': {'status': 'not_provided' if not args.predictions_csv else 'not_found', 'prior_run_selection': 'unknown'}}
    released_ef = get_ef_label(row, *label_cols)
    report['preprocessing']['EF'] = float(released_ef) if np.isfinite(released_ef) else None
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    if result:
        ed, es, ef = result
        report['preprocessing'].update({'ED_frame': ed[1], 'ES_frame': es[1], 'ED_mask_area_px': ed[0], 'ES_mask_area_px': es[0], 'EF': ef})
    if args.predictions_csv:
        predictions = pd.read_csv(args.predictions_csv)
        id_col = find_column(predictions, ['key', 'FileName', 'study_id'])
        match = predictions[predictions[id_col].astype(str).map(normalize_stem) == key]
        if len(match) > 1:
            raise ValueError(f'Duplicate prediction rows for {key!r}')
        if len(match):
            pred = match.iloc[0]
            if 'split' in pred and pd.notna(pred['split']) and aliases.get(str(pred['split']).strip().upper()) != split:
                raise ValueError('Prediction split does not match official split')
            for name in ('ED_frame', 'ES_frame'):
                if name in pred and pd.notna(pred[name]) and (not result or float(pred[name]) != report['preprocessing'][name]):
                    raise ValueError(f'Prediction {name} does not match preprocessing')
            report['saved_prediction'] = {'status': 'matched', 'source': str(args.predictions_csv), 'row': json.loads(pred.to_json())}
    if result:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, phase, item in zip(axes, ('ED', 'ES'), (ed, es)):
            ax.imshow(item[2], cmap='gray'); ax.imshow(np.ma.masked_where(item[3] == 0, item[3]), cmap='autumn', alpha=.45, vmin=0, vmax=1)
            ax.set_title(f'{phase}: frame {item[1]}, area {item[0]} px'); ax.axis('off')
        fig.tight_layout(); fig.savefig(out / 'overlay.png', dpi=150); plt.close(fig)
    elif (out / 'overlay.png').exists():
        (out / 'overlay.png').unlink()
    (out / 'trace.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
