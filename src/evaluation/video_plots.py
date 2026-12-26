"""Shared phase-selection, overlay and video diagnostics."""
import cv2
import matplotlib.pyplot as plt
import numpy as np


def _overlay(frame, mask, reference=None):
    canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    for data, color in ((mask, (0, 0, 255)), (reference, (0, 255, 0))):
        if data is not None:
            contours, _ = cv2.findContours(np.asarray(data, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 1)
    return canvas


def save_video_review(out, video, selection, pair_rows, ref_masks, make_video, pair_masks,
                      make_overlays, mask_source="EF model"):
    frames, masks, fps = video['frames'], video['masks'], video['fps']
    markers = {}
    for pair in pair_rows:
        for phase in ('ed', 'es'):
            markers.setdefault(pair[phase + '_frame'], []).append(phase.upper())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(video['indices'], video['areas'], alpha=.5, label='raw area')
    ax.plot(video['indices'], selection['smoothed_areas'], label='smoothed area')
    for phase, color in (('ED', 'tab:blue'), ('ES', 'tab:orange')):
        for i, frame in enumerate(k for k, phases in markers.items() if phase in phases):
            ax.axvline(frame, color=color, alpha=.65, label=f'Selected {phase}' if i == 0 else None)
    for i, frame in enumerate(k for k in ref_masks if 0 <= k < len(frames)):
        ax.axvline(frame, color='green', linestyle='--', alpha=.65, label='Annotated' if i == 0 else None)
    ax.set(xlabel='Frame index', ylabel='LV mask area (pixels)', title='Predicted LV area and phase selection')
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'area_curve.png', dpi=140); plt.close(fig)
    for i, pair in enumerate(pair_rows if make_overlays else []):
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, phase in zip(axes, ('ed', 'es')):
            index = pair[phase + '_frame']
            selected_mask = pair_masks[i][0 if phase == 'ed' else 1]
            ax.imshow(cv2.cvtColor(_overlay(frames[index], selected_mask, ref_masks.get(index)), cv2.COLOR_BGR2RGB))
            label = f"{mask_source} in red" if selected_mask.any() else "No predicted contour"
            if index in ref_masks:
                label += ", reference in green"
            ax.set_title(f"{phase.upper()} frame {index}\n{label}", fontsize=10)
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
