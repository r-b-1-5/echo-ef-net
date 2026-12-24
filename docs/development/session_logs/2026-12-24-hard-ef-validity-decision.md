# Hard-mask EF validity decision — 2026-12-24

The user decided to exclude zero and negative hard-mask EF estimates from evaluation metrics. The agreed rule, its reporting requirements, and its effect on the evaluated cohort are recorded in [methodology](../../../methodology.md#training-and-evaluation). The [single-frame video plan](../single-frame-video-plan.md) applies the same rule to both EF sources and study-level flows. This decision supersedes the earlier deferral in the [2026-12-23 record](2026-12-23-hard-ef-validity.md).

Documentation only: the rule has not been implemented or tested. Current paired evaluation may still include these estimates; previous results have not been recomputed. No experiments were run.

Later decision: do not exclude estimates solely because ESV ≥ EDV for either mask type. Instead, report separate soft- and hard-mask counts for each evaluated split, with comparable and unavailable counts. This supersedes the exclusion decision above; the diagnostic is planned and has not been implemented or tested. See the current [methodology](../../../methodology.md#training-and-evaluation) and [video plan](../single-frame-video-plan.md#study-level-ef-evaluation).
