# Legacy RADAR-PD Hosted User Manual

For the current NDIP Interactive application, use the
[interactive user guide](../../nova/help/index.html), also available from the
**User guide** button inside RADAR-PD. That guide contains current navigation,
preparation, refinement and recovery instructions.

This directory preserves the earlier hosted interface and its build process.
Its screen locations and launch procedure are historical; do not use it as the
source for a new NDIP tutorial. Current guide copy is maintained in
`nova/tools/user_guide_content.py`.

This folder contains the editable source and generated deliverables for the
hosted RADAR-PD user manual.

Source of truth:

- Markdown chapters in this folder.
- Screenshot inventory in `screenshot_manifest.yaml`.
- Static assets in `screenshots/`.

Generated outputs:

- `dist/radar_pd_hosted_user_manual.html`
- `dist/radar_pd_hosted_user_manual.pdf`
- `dist/radar_pd_hosted_user_manual.md`

Build commands:

```powershell
python scripts/build_user_manual.py --check
python scripts/build_user_manual.py --html
python scripts/build_user_manual.py --pdf
python scripts/build_user_manual.py --all
```

Screenshot policy:

- Preserve the existing captures as historical examples of this interface.
- Capture the current NDIP interface only in an empty session or with a public,
  explicitly approved example; record version, date and context in the current
  guide's screenshot manifest.
- Do not use private `u1` screenshots in the public manual.
- Save screenshots with stable filenames listed in `screenshot_manifest.yaml`.
- If a screenshot is referenced by a Markdown image link, it must exist before
  `--check` will pass.

Manual scope:

- Web-hosted RADAR-PD app usage.
- API usage for submitted jobs and result download.
- Scientific interpretation of options and outputs.
- No server deployment, VM administration, or developer setup instructions.

