# AGENTS

All rules in this document are requirements, not suggestions. ALWAYS follow them.

No em-dashes anywhere in this repo's prose (SKILL.md files, docs, README.md, 
CHANGELOG.md, ADRs, changesets, code comments). Where a sentence reaches for one,
rewrite it instead with a comma, colon, period, parentheses, or a conjunction, 
whichever the sentence actually wants; never do a blind character substitution.

## What this project is

Deep learning tools for quantitative cardiac image analysis, from the q-cardIA
group at Eindhoven University of Technology. The repo is a uv workspace with four
packages:

| package | role |
|---|---|
| `qcardia-data` | Data pipelines for training: dataloaders, augmentation, caching, dataset reformatting. |
| `qcardia-models` | Model architectures, losses and metrics for training. |
| `qcardia` | Sorting, disambiguation and inference on clinical DICOM studies. |
| `qcardia-viewer` | Desktop viewer (PySide6) for cardiac MR studies and model output. |

`qcardia-data` and `qcardia-models` are training infrastructure. Study repos use them
to produce weights. `qcardia` loads those weights and runs them on clinical data. The
viewer displays the result.

Dependencies run in one direction. The viewer uses `qcardia`, and `qcardia` uses the
two training libraries. Nothing in the libraries may import the viewer or any UI
toolkit.

Weights are not stored here. They load from a local Weights & Biases run directory.

## Patient data

This repo is public; our work uses medical images. Keep everything from the DICOM 
values out of commits, PR bodies, issues and tests. Counts, timings, protocol and 
sequence names are fine. Tests use stub data. Never commit a real DICOM.

## Skills

Read the relevant skill before the action it governs, not after.

- `.agents/skills/pull-request/SKILL.md` before creating or updating a PR.
