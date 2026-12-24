# Hard-mask EF validity — 2026-12-23

The user chose to defer implementation. The proposed rule would exclude ESV ≥ EDV, including zero EF, from hard-mask EF metrics, retain raw estimates and invalid reasons, and save anomalies for future analysis. It would report valid and invalid counts by reason and change the evaluated cohort relative to earlier runs. See [methodology](../../../methodology.md#training-and-evaluation).

Code and test edits from this attempt were rolled back. The existing code still accepts finite zero and negative hard-mask EF. An attempted test run was blocked by missing dependencies in the default Python environment; no real-data, GPU, or hosted run was performed.

Added a pilot review check for ESV ≥ EDV to the [single-frame plan](../single-frame-video-plan.md#verification-and-acceptance). This is a documentation change only; implementing the exclusion rule remains deferred.
