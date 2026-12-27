# IntentBench releases

## 1.0.2

- Read the device names from each comparison. Separate results for the same backend on different devices.
- Report only the classifications available in the selected input table. A missing reference no longer implies an unsupported device feature.
- Add an offline example covering 24 programs in eight families, with explicit inputs and a standard-library summary.

[Downloads](https://github.com/Tianchen-ai/intentbench/releases/tag/v1.0.2)

## 1.0.1

- Resolve a selected compiler checkout before loading the associated examples. Support both standalone and combined source layouts.
- Check that a requested checkout matches the imported compiler.
- Include the cuTile contraction fixture in the source package and describe the paired timing and four-arm comparisons in the handbook.

[Downloads](https://github.com/Tianchen-ai/intentbench/releases/tag/v1.0.1)

## 1.0.0

- Register workloads, reference implementations and numerical oracles separately from the compiler.
- Select a device profile, check outputs, run matched trials and rebuild an offline report.
- Run the NumPy examples without a vendor toolchain.

[Downloads](https://github.com/Tianchen-ai/intentbench/releases/tag/v1.0.0)
