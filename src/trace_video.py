"""Explore annotated-phase frame offsets using the paired segmentation checkpoint."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import trace_subject
from .data.sources import read_gray_frame
from .evaluation.prediction import simpson_volume_from_binary_mask
from .models.loader import build_model
from .progress import progress


def pair_volumes(model, pairs, device, n_discs):
    """Return ED/ES hard-mask volumes for each paired input."""
    x = torch.as_tensor(np.asarray(pairs), dtype=torch.float32, device=device) / 255.0
    with torch.no_grad():
        logits = model(x).float().reshape(len(x), 2, 2, x.shape[-2], x.shape[-1])
        masks = (torch.softmax(logits, dim=2)[:, :, 1] >= .5).cpu().numpy()
    return np.array([[simpson_volume_from_binary_mask(mask, n_discs)[0] for mask in pair] for pair in masks])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root', 'study-id', 'checkpoint', 'output-dir'):
        parser.add_argument('--' + flag, required=True)
    parser.add_argument('--model-repo')
    parser.add_argument('--image-size', type=int, default=112, help='Must match the training run')
    parser.add_argument('--simpson-discs', type=int, default=20, help='Must match the evaluation run')
    parser.add_argument('--max-frames', type=int, default=None, help='Decode at most this many frames from start; default all')
    parser.add_argument('--progress', choices=['auto', 'on', 'off'], default='auto')
    args = parser.parse_args(argv)
    if args.image_size <= 0 or args.simpson_discs <= 0 or (args.max_frames is not None and args.max_frames <= 0):
        parser.error('image size, discs and max frames must be positive')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trace_subject.main(['--data-root', args.data_root, '--study-id', args.study_id, '--output-dir', str(out), '--image-size', str(args.image_size)])
    report = json.loads((out / 'trace.json').read_text(encoding='utf-8'))
    prep = report['preprocessing']
    if prep['status'] != 'usable':
        raise ValueError('Study excluded: ' + str(prep['reason']))
    ed, es = prep['ED_frame'], prep['ES_frame']
    cap = cv2.VideoCapture(report['source_files']['video'])
    if not cap.isOpened():
        raise ValueError('Cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    reported_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ed_img = read_gray_frame(cap, ed, args.image_size)
    es_img = read_gray_frame(cap, es, args.image_size)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames = []
    while args.max_frames is None or len(frames) < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame.shape != (args.image_size, args.image_size):
            frame = cv2.resize(frame, (args.image_size, args.image_size), interpolation=cv2.INTER_AREA)
        frames.append(frame.astype(np.uint8))
    cap.release()
    if not frames or ed_img is None or es_img is None:
        raise ValueError('Could not decode video or annotated frames')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    provenance = checkpoint.get('model_provenance')
    if not provenance:
        raise ValueError('Checkpoint lacks model provenance')
    model, actual = build_model(device, image_size=args.image_size, architecture=provenance['architecture'], repo_dir=args.model_repo)
    # Source path for an external checkout can differ across environments; revision must match.
    if any(provenance.get(k) != actual.get(k) for k in ('architecture', 'revision', 'sha256')):
        raise ValueError('Checkpoint model provenance does not match selected source')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    baseline = pair_volumes(model, [[ed_img, es_img]], device, args.simpson_discs)[0]
    baseline_ef = (float(100 * (baseline[0] - baseline[1]) / baseline[0])
                   if np.isfinite(baseline).all() and baseline[0] > 0 else None)
    rows = []
    for i in progress(range(len(frames)), args.progress, desc='Trace frames'):
        f = frames[i]
        volumes = pair_volumes(model, [[f, es_img], [ed_img, f]], device, args.simpson_discs)
        def ef(pair):
            return 100 * (pair[0] - pair[1]) / pair[0] if np.isfinite(pair).all() and pair[0] > 0 else np.nan
        rows.append({'frame': i, 'time_s': i / fps if np.isfinite(fps) and fps > 0 else np.nan,
                     'ed_head_volume_px3': volumes[0, 0], 'es_head_volume_px3': volumes[1, 1],
                     'ed_offset_ef_pct': ef(volumes[0]), 'es_offset_ef_pct': ef(volumes[1]),
                     'ed_offset': i-ed, 'es_offset': i-es})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'frame_volumes.csv', index=False)
    df[['frame', 'ed_offset', 'ed_offset_ef_pct', 'es_offset', 'es_offset_ef_pct']].to_csv(out / 'sensitivity.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df.frame, df.ed_head_volume_px3, label='ED head; ES fixed')
    ax.plot(df.frame, df.es_head_volume_px3, label='ES head; ED fixed')
    ax.axvline(ed, color='tab:blue', linestyle='--', label='Annotated ED')
    ax.axvline(es, color='tab:orange', linestyle='--', label='Annotated ES')
    ax.set(xlabel='Frame index', ylabel='Relative volume (pixel³)', title='Exploratory phase-head volume estimates')
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'volume_curve.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, phase, offset, col in zip(axes, ('ED', 'ES'), ('ed_offset', 'es_offset'), ('ed_offset_ef_pct', 'es_offset_ef_pct')):
        ax.plot(df[offset], df[col]); ax.axvline(0, color='black', linestyle='--')
        ax.set(xlabel=f'{phase} offset (frames)', ylabel='Paired predicted EF (%)', title=f'{phase} varied, opposite phase fixed')
    fig.tight_layout(); fig.savefig(out / 'sensitivity.png', dpi=150); plt.close(fig)
    # trace_subject overlay shows both selected phase frames with their annotations.
    (out / 'ed_es.png').write_bytes((out / 'overlay.png').read_bytes())
    report['video_trace'] = {'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_epoch': checkpoint.get('epoch'), 'model_provenance': provenance, 'image_size': args.image_size, 'simpson_discs': args.simpson_discs, 'frames_decoded': len(frames), 'max_frames': args.max_frames, 'fps': float(fps) if np.isfinite(fps) and fps > 0 else None, 'method': 'Each frame replaces ED with annotated ES fixed, and separately replaces ES with annotated ED fixed. EF recomputes both heads for each pair. These phase-specific out-of-distribution predictions are exploratory, not validated per-frame volumes.', 'units': 'relative pixel cubed', 'invalid_volumes': 'NaN in CSV', 'clinical_ef_pct': prep.get('EF')}
    report['video_trace'].update({
        'reported_frame_count': int(reported_count) if np.isfinite(reported_count) and reported_count > 0 else None,
        'stopped_at_frame_limit': args.max_frames is not None and len(frames) == args.max_frames,
        'annotated_ed_in_curve': ed < len(frames), 'annotated_es_in_curve': es < len(frames),
        'baseline_paired_ef_pct': baseline_ef,
        'valid_ed_head_volumes': int(df.ed_head_volume_px3.notna().sum()),
        'valid_es_head_volumes': int(df.es_head_volume_px3.notna().sum()),
        'valid_ed_offset_ef': int(df.ed_offset_ef_pct.notna().sum()),
        'valid_es_offset_ef': int(df.es_offset_ef_pct.notna().sum()),
    })
    (out / 'trace.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('Video trace saved to', out)


if __name__ == '__main__':
    main()
