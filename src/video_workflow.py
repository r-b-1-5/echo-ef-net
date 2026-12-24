"""Experimental single-frame video segmentation, beat selection and EF review."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from .beat_selection import select_beats
from .evaluation.video_ef import evaluate_pair, summarize_cohort, summarize_study
from .video_inference import (infer_video, load_paired_checkpoint,
                              load_single_frame_checkpoint, predict_pair)
from .video_metadata import dataset_studies
from .training.single_frame import _project_revision


DEFAULTS = {'split': 'val', 'max_videos': 3, 'max_frames': 120, 'batch_size': 16,
            'ef_source': 'single_frame', 'simpson_discs': 20, 'soft_ef': False,
            'task_ef_threshold': 50, 'max_review_videos': 3, 'progress': 'auto',
            'beat_selection': {}}

CANDIDATE_COLUMNS = ['frame_index', 'phase', 'area', 'prominence', 'status', 'reason', 'segment']
BEAT_COLUMNS = ['ed_frame', 'es_frame', 'ed_area', 'es_area', 'ed_es_seconds', 'ambiguous',
                'hard_edv_px3', 'hard_esv_px3', 'hard_ef', 'failure_reason',
                'soft_edv_px3', 'soft_esv_px3', 'soft_ef', 'soft_failure_reason']
FRAME_METRIC_COLUMNS = ['phase', 'frame', 'intersection', 'predicted', 'reference', 'dice', 'iou']


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _overlay(frame, mask, reference=None):
    canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    for data, color in ((mask, (0, 0, 255)), (reference, (0, 255, 0))):
        if data is not None:
            contours, _ = cv2.findContours(np.asarray(data, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 1)
    return canvas


def _review(out, video, selection, pair_rows, reference, make_video, pair_masks, make_overlays):
    frames, masks, fps = video['frames'], video['masks'], video['fps']
    ref_masks = {int(item[1]): item[3] for item in reference[:2]} if reference else {}
    markers = {}
    for pair in pair_rows:
        for phase in ('ed', 'es'):
            markers.setdefault(pair[phase + '_frame'], []).append(phase.upper())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(video['indices'], video['areas'], alpha=.5, label='raw area')
    ax.plot(video['indices'], selection['smoothed_areas'], label='smoothed area')
    for frame, phases in markers.items():
        ax.axvline(frame, color='tab:blue' if 'ED' in phases else 'tab:orange', alpha=.5)
    for frame in ref_masks:
        ax.axvline(frame, color='green', linestyle='--', alpha=.5)
    ax.set(xlabel='Frame index', ylabel='LV mask area (pixels)', title='Predicted area; green dashed = annotated')
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'area_curve.png', dpi=140); plt.close(fig)
    for i, pair in enumerate(pair_rows if make_overlays else []):
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, phase in zip(axes, ('ed', 'es')):
            index = pair[phase + '_frame']
            selected_mask = pair_masks[i][0 if phase == 'ed' else 1]
            ax.imshow(cv2.cvtColor(_overlay(frames[index], selected_mask, ref_masks.get(index)), cv2.COLOR_BGR2RGB))
            ax.set_title(f"{phase.upper()} {index}; red: EF model, green: reference")
            ax.axis('off')
        fig.tight_layout(); fig.savefig(out / f'pair_{i:03d}.png', dpi=120); plt.close(fig)
    if make_video and fps:
        size = frames.shape[1]
        writer = cv2.VideoWriter(str(out / 'review.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (size, size))
        if not writer.isOpened():
            raise RuntimeError('Cannot create review video with mp4v codec')
        try:
            for i, frame in enumerate(frames):
                image = _overlay(frame, masks[i], ref_masks.get(i))
                text = f"{i} {'/'.join(markers.get(i, []))}"
                cv2.putText(image, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 255, 255), 1)
                writer.write(image)
        finally:
            writer.release()


def run_study(study, out, model, paired, device, size, config):
    out.mkdir(parents=True, exist_ok=True)
    video = infer_video(study['video'], model, device, size, config['batch_size'], config['max_frames'], config['progress'])
    selection = select_beats(video['indices'], video['areas'], video['fps'], config['beat_selection'])
    pd.DataFrame({'frame': video['indices'], 'time_s': video['indices'] / video['fps'] if video['fps'] else np.nan,
                  'area_px': video['areas'], 'smoothed_area_px': selection['smoothed_areas'],
                  'valid': video['valid']}).to_csv(out / 'frames.csv', index=False)
    pd.DataFrame(selection['candidates'], columns=CANDIDATE_COLUMNS).to_csv(out / 'candidates.csv', index=False)
    pairs, pair_masks = [], []
    for pair in selection['pairs']:
        ed, es = pair['ed_frame'], pair['es_frame']
        prediction_error = None
        if paired is None:
            masks, probs = video['masks'][[ed, es]], video['probabilities'][[ed, es]]
        else:
            try:
                masks, probs = predict_pair(paired, video['frames'][ed], video['frames'][es], device)
            except ValueError as exc:
                prediction_error = str(exc)
                masks = probs = np.full((2, size, size), np.nan)
        result = evaluate_pair(masks, probs, config['simpson_discs'], config['soft_ef'])
        if prediction_error:
            result['failure_reason'] = 'paired prediction: ' + prediction_error
        pairs.append({**pair, **result})
        pair_masks.append(np.nan_to_num(masks).astype(bool))
    pd.DataFrame(pairs, columns=BEAT_COLUMNS).to_csv(out / 'beats.csv', index=False)
    summary = summarize_study(pairs)
    report = {k: v for k, v in study.items() if k != 'reference'}
    report.update(summary, frames_decoded=len(video['frames']), fps=video['fps'],
                  reported_frame_count=video['reported_frame_count'], stopped_at_frame_limit=video['stopped_at_frame_limit'],
                  selection_flags=selection['flags'], selection_settings=selection['settings'], ef_source=config['ef_source'])
    reference = study.get('reference')
    if reference:
        report['reference_ed_frame'], report['reference_es_frame'] = int(reference[0][1]), int(reference[1][1])
        if paired is not None:
            try:
                ref_masks, ref_probs = predict_pair(paired, reference[0][2], reference[1][2], device)
                ref_ef = evaluate_pair(ref_masks, ref_probs, config['simpson_discs'], config['soft_ef'])
                report['annotated_pair_paired_hard_ef'] = ref_ef['hard_ef']
                report['annotated_pair_paired_failure_reason'] = ref_ef['failure_reason']
            except ValueError as exc:
                report['annotated_pair_paired_failure_reason'] = str(exc)
        frame_metrics = []
        for phase, item in zip(('ED', 'ES'), reference[:2]):
            index = int(item[1])
            in_prefix = 0 <= index < len(video['frames'])
            report[phase.lower() + '_reference_in_prefix'] = in_prefix
            candidates = [p[phase.lower() + '_frame'] for p in pairs]
            if in_prefix and candidates:
                nearest = min(candidates, key=lambda x: abs(x - index))
                report[phase.lower() + '_nearest_error_frames'] = int(nearest - index)
                report[phase.lower() + '_nearest_error_seconds'] = (nearest - index) / video['fps'] if video['fps'] else None
            if not in_prefix or not video['valid'][index]:
                continue
            pred, truth = video['masks'][index], item[3].astype(bool)
            inter = int((pred & truth).sum()); ps = int(pred.sum()); ts = int(truth.sum())
            frame_metrics.append({'phase': phase, 'frame': index, 'intersection': inter, 'predicted': ps, 'reference': ts,
                                  'dice': 2 * inter / (ps + ts) if ps + ts else 1.,
                                  'iou': inter / (ps + ts - inter) if ps + ts - inter else 1.})
        pd.DataFrame(frame_metrics, columns=FRAME_METRIC_COLUMNS).to_csv(out / 'annotated_frame_metrics.csv', index=False)
        report['annotated_frame_metrics'] = frame_metrics
    invalid_first = bool(pairs and not np.isfinite(pairs[0]['hard_ef']))
    make_overlays = config.get('make_review_video', True) or (invalid_first and config.get('invalid_review_available', False))
    _review(out, video, selection, pairs, reference, config.get('make_review_video', True), pair_masks, make_overlays)
    report['first_pair_invalid_review_saved'] = bool(invalid_first and make_overlays)
    (out / 'trace.json').write_text(json.dumps(_clean(report), indent=2, allow_nan=False), encoding='utf-8')
    return report, pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='YAML workflow settings')
    parser.add_argument('--data-root'); parser.add_argument('--video', help='Unlabeled video, instead of a dataset')
    parser.add_argument('--checkpoint', required=True); parser.add_argument('--paired-checkpoint')
    parser.add_argument('--model-repo'); parser.add_argument('--output-dir', required=True)
    args = parser.parse_args(argv)
    settings = yaml.safe_load(Path(args.config).read_text(encoding='utf-8')) or {}
    allowed = set(DEFAULTS) | {'study_ids', 'make_review_video'}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise ValueError('Unknown or invalid video settings: ' + str(set(settings) - allowed))
    config = {**DEFAULTS, **settings}
    if config['split'] not in ('train', 'val', 'test') or config['ef_source'] not in ('single_frame', 'paired'):
        raise ValueError('Invalid split or EF source')
    if not isinstance(config['max_review_videos'], int) or config['max_review_videos'] < 0:
        raise ValueError('max_review_videos must be a nonnegative integer')
    for name in ('max_videos', 'max_frames', 'batch_size', 'simpson_discs'):
        if config[name] is not None and (not isinstance(config[name], int) or config[name] <= 0):
            raise ValueError(name + ' must be a positive integer or null')
    if (args.video is None) == (args.data_root is None):
        raise ValueError('Provide exactly one of --data-root or --video')
    if config['ef_source'] == 'paired' and not args.paired_checkpoint:
        raise ValueError('paired EF source requires --paired-checkpoint')
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint, size = load_single_frame_checkpoint(args.checkpoint, device)
    paired = paired_checkpoint = None
    if config['ef_source'] == 'paired':
        paired, paired_checkpoint = load_paired_checkpoint(args.paired_checkpoint, device, size, args.model_repo)
    if args.video:
        studies = [{'study_id': Path(args.video).stem, 'video': args.video, 'split': None, 'clinical_ef': None,
                    'annotation_indices': [], 'reference': None, 'reference_exclusion_reason': 'metadata unavailable'}]
    else:
        studies = dataset_studies(args.data_root, config['split'], config.get('study_ids'), config['max_videos'], size)
    reports, all_pairs, failures = [], [], []
    invalid_reviews = 0
    for study_index, study in enumerate(studies):
        if not study['video']:
            failures.append({'study_id': study['study_id'], 'reason': 'video_missing'}); continue
        try:
            review_config = dict(config)
            review_config['make_review_video'] = config.get('make_review_video', True) and study_index < config['max_review_videos']
            review_config['invalid_review_available'] = invalid_reviews < config['max_review_videos']
            report, pairs = run_study(study, out / study['study_id'], model, paired, device, size, review_config)
        except (ValueError, OSError, RuntimeError) as exc:
            failures.append({'study_id': study['study_id'], 'reason': str(exc)}); continue
        report['single_frame_checkpoint'] = str(Path(args.checkpoint).resolve())
        report['single_frame_provenance'] = checkpoint.get('model_provenance')
        report['paired_checkpoint'] = str(Path(args.paired_checkpoint).resolve()) if paired_checkpoint else None
        report['paired_provenance'] = paired_checkpoint.get('model_provenance') if paired_checkpoint else None
        report['paired_image_size_status'] = ('matched' if paired_checkpoint.get('image_size') is not None else 'unknown') if paired_checkpoint else None
        report['settings'] = config
        (out / study['study_id'] / 'trace.json').write_text(json.dumps(_clean(report), indent=2, allow_nan=False), encoding='utf-8')
        reports.append(report)
        invalid_reviews += int(report['first_pair_invalid_review_saved'])
        all_pairs.extend([{'study_id': study['study_id'], **pair} for pair in pairs])
    pd.DataFrame(reports).to_csv(out / 'studies.csv', index=False)
    pd.DataFrame(all_pairs, columns=['study_id', *BEAT_COLUMNS]).to_csv(out / 'all_beats.csv', index=False)
    summary = summarize_cohort(reports, all_pairs, config['task_ef_threshold'], config['soft_ef'])
    annotated = [m for report in reports for m in report.get('annotated_frame_metrics', [])]
    if annotated:
        inter = sum(m['intersection'] for m in annotated); pred = sum(m['predicted'] for m in annotated); ref = sum(m['reference'] for m in annotated)
        summary['annotated_segmentation'] = {'frames': len(annotated), 'global_dice': 2 * inter / (pred + ref) if pred + ref else 1.,
                                             'global_iou': inter / (pred + ref - inter) if pred + ref - inter else 1.,
                                             'per_frame_dice_mean': float(np.mean([m['dice'] for m in annotated])),
                                             'per_frame_dice_std': float(np.std([m['dice'] for m in annotated])),
                                             'per_frame_iou_mean': float(np.mean([m['iou'] for m in annotated])),
                                             'per_frame_iou_std': float(np.std([m['iou'] for m in annotated]))}
    summary['annotation_matching'] = {}
    for phase in ('ed', 'es'):
        referenced = [r for r in reports if r.get('reference_' + phase + '_frame') is not None]
        eligible = [r for r in referenced if r.get(phase + '_reference_in_prefix')]
        matched = [r for r in eligible if r.get(phase + '_nearest_error_frames') is not None]
        summary['annotation_matching'][phase] = {'reference_studies': len(referenced), 'reference_in_prefix': len(eligible), 'reference_outside_prefix': len(referenced) - len(eligible), 'detected_studies': len(matched),
            'mean_absolute_error_frames': float(np.mean([abs(r[phase + '_nearest_error_frames']) for r in matched])) if matched else None,
            'mean_absolute_error_seconds': float(np.mean([abs(r[phase + '_nearest_error_seconds']) for r in matched if r.get(phase + '_nearest_error_seconds') is not None])) if any(r.get(phase + '_nearest_error_seconds') is not None for r in matched) else None,
            'rule': 'nearest accepted phase per study; signed frame errors in studies.csv'}
    paired_matched = [r for r in reports if r.get('annotated_pair_paired_hard_ef') is not None
                      and np.isfinite(r['annotated_pair_paired_hard_ef'])
                      and np.isfinite(r['first_hard_ef'])]
    if config['ef_source'] == 'paired':
        summary['paired_annotated_comparison'] = {
            'matched_studies': len(paired_matched),
            'mean_absolute_difference': float(np.mean([abs(r['first_hard_ef'] - r['annotated_pair_paired_hard_ef']) for r in paired_matched])) if paired_matched else None}
    summary.update(settings=config, failures=failures, single_frame_checkpoint=str(Path(args.checkpoint).resolve()),
                   single_frame_provenance=checkpoint.get('model_provenance'),
                   paired_checkpoint=str(Path(args.paired_checkpoint).resolve()) if paired_checkpoint else None,
                   paired_provenance=paired_checkpoint.get('model_provenance') if paired_checkpoint else None,
                   paired_image_size_status=('matched' if paired_checkpoint.get('image_size') is not None else 'unknown') if paired_checkpoint else None,
                   image_size=size, device=str(device), project_revision=_project_revision())
    (out / 'summary.json').write_text(json.dumps(_clean(summary), indent=2, allow_nan=False), encoding='utf-8')
    print('Video workflow artifacts:', out, 'processed:', len(reports), 'failed:', len(failures))
    if not reports:
        raise RuntimeError('No videos were processed; see summary.json')


if __name__ == '__main__':
    main()
