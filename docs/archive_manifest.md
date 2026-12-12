# Submission archive

`Group16_FinalProject_Code.zip` is exported from the clean release commit. Its single top-level directory contains exactly the tracked project files in that revision.

- `Dataset/.gitkeep` reserves the empty dataset directory.
- The launcher, app, scripts and tests support installation, inspection and independent experimental reproduction.
- `results/` contains numeric evidence, configuration identities and the three fitted model pairs.
- `docs/report_materials/` contains the original report-ready numerical evidence.
- `docs/data_attribution.md` identifies the source, licensing and image-evidence regeneration procedure.

The dataset, learned local experiments, virtual environments, downloaded backbone, raster-derived evidence, caches and Git metadata are excluded.

To build an archive from the current clean commit, run `python -m research.package --output <release-folder>/Group16_FinalProject_Code.zip` from the repository root. The exporter checks the ZIP CRCs and the committed file list.
