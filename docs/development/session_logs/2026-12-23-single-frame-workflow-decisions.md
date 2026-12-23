# Single-frame workflow decisions — 2026-12-23

Updated the [single-frame video plan](../single-frame-video-plan.md): train from scratch; defer paired-checkpoint weight transfer; select single-frame or separately supplied paired-checkpoint masks for EF through notebook YAML; offer configurable video review counts and smoke/full runs. Keep separate training implementations behind the shared entry point, with the paired workflow as default.

Updated existing documentation to distinguish this proposal from the current paired sensitivity workflow and the separate spatiotemporal proposal. Documentation only: no code, experiments, real-video validation, or hosted verification were performed. Detection settings and real-data performance remain open.

Added planned first-pair and mean-of-valid-pairs study-level EF evaluations, their comparison, shared smoke/full controls, and configurable invalid-pair review outputs. The first-pair flow falls back to the next valid pair while retaining failures; the average uses all valid pairs. Optional YAML-controlled soft-mask MAE uses the same pairs. ED–ES–ED–ES gives two pairs; an isolated trailing ED is discarded. No implementation or new verification was performed.
