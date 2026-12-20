# Method and results organization — 2026-12-20

- Documented segmentation-based EF as the implemented workflow, with U-Net++ and nnU-Net planned. Recorded CNN with LSTM or BiLSTM as a proposed video workflow with open design choices. [Methodology](../../../methodology.md)
- Moved the historical U-Net metrics into the results page and specified how to report new and matched-cohort results. The source notebook and valid hard-mask EF count for the historical run are unavailable. The latest Kaggle export is pending. `echonet_results/kaggle/` is the local intake directory. [Results and import instructions](../../results.md)
- Added a staged proposal that uses the current Python entry point, configuration, and Kaggle wrapper. This session changed documentation only. [Implementation plan](../implementation_plan.md#proposed-method-expansion)
- Verified all ten historical metric rows and three split counts against the previous README, checked local links and anchors, and confirmed Git ignores the Kaggle intake directory.
