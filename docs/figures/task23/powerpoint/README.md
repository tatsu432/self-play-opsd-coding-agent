# Editable research figures

- [Figure library](editable_research_figures.pptx) has 22 pages covering motivation, methods, primary accuracy, mechanisms, inference budget, transfer, and development curves.
- [Presentation panels](editable_presentation_panels.pptx) has four ready-to-copy layouts, including a side-by-side inference budget comparison.
- [Manifest](manifest.json) maps figure IDs to page numbers, sources, axes, and editing instructions.

Select a named panel in PowerPoint's Selection Pane to copy it as a group. Ungroup to edit individual plot marks, labels, axes, or connectors. Native tables are individually selectable. For a data change that affects several marks, update the source and regenerate.

## Rebuild

From this directory, with Node.js, npm, and Python 3.9 or later available:

```sh
npm ci --ignore-scripts
npm run build
npm run check
```

The build uses PptxGenJS and Python's standard library. It reads the committed [Task 23 statistics](../statistics.json), [design and result tables](../), and the small [illustrative inputs](illustrations.json). The manifest records the exact source checksums. No experimental reruns are needed.

## Validation

The local check reconciles the CSV and JSON values, verifies native object structure and Arial text, and compares chart geometry and displayed values against the source data. All 22 pages were rendered and reviewed in Microsoft PowerPoint. Google Slides conversion tests preserved editable text, groups, lines, and tables. A chart label inside a group and a native table cell were edited and read back in a private test copy.
