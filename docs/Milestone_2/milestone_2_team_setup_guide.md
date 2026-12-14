# Milestone 2 — Team Setup & Handoff Guide

This document is the team's starting point for preparing the local environment and beginning Milestone 2 implementation.

Before writing task code, every team member should fetch the latest repository changes, read the relevant design documents, and verify access to the shared M1 checkpoint.

---

## 1. Fetch the latest repository

From the repository root, run:

```bash
git switch main
git pull origin main
```

If you already have a feature branch, update your local `main` first, then merge or rebase `main` into your feature branch according to the team's agreed workflow.

Do not start from an outdated local copy of the repository.

## 2. Read the Milestone 2 design documents

All design documents are stored in:

```text
docs/Milestone_2/
```

Read these documents before setting up or implementing your task:

| Document | What it covers |
|---|---|
| `architecture_design.md` | Overall Milestone 2 architecture and how the task packages fit together |
| `interface_contracts.md` | Agreed interfaces, input/output formats, and tensor conventions |
| `implementation_plan.md` | Workstream ownership, responsibilities, and implementation phases |
| `colorization_design.md` | Colorization task design and agreed direction |
| `captioning_design.md` | Captioning task design and agreed direction |
| `shared_encoder.md` | Shared ResNet18 visual encoder, feature outputs, freezing behavior, and usage |

At minimum, everyone should read `architecture_design.md`, `interface_contracts.md`, and `implementation_plan.md`, plus the design document for their assigned task.

If a document leaves a decision open, do not silently assume it has been finalized. Discuss it with the team before making an implementation choice that affects another workstream or a shared interface.

## 3. Obtain the shared M1 checkpoint

All Milestone 2 workstreams must use the same selected Milestone 1 checkpoint:

```text
checkpoints/finetuning_best_model.pth
```

The checkpoint is approximately 130 MB and is intentionally **not stored in GitHub**. It is shared separately through Google Drive.

1. Download the checkpoint from the Google Drive link shared by the team lead.
2. From the repository root, create the `checkpoints/` directory if it does not exist.
3. Place the downloaded file at the exact path shown above.
4. Do not rename the file.
5. Do not commit or push the checkpoint to GitHub.

The Google Drive link and the verified SHA-256 value should be shared by the team lead:

- Google Drive checkpoint link: **[https://drive.google.com/file/d/1DZgXsHovLzdTBAbpgxAFTdhA7tBFCHrs/view?usp=drive_link]**
- Expected SHA-256: **[946CEC0EDFDA47A7FA4BCF8DF0533D2A4DDB693C26367C279E4F172323948250]**

### Verify the downloaded checkpoint (Windows PowerShell)

Run this command from the repository root:

```powershell
Get-FileHash checkpoints/finetuning_best_model.pth -Algorithm SHA256
```

Compare the resulting hash with the expected SHA-256 shared above. The hashes must match. If they do not, download the file again and verify it once more.

On macOS/Linux, use:

```bash
sha256sum checkpoints/finetuning_best_model.pth
```

## 4. Use one shared configuration for the checkpoint path

To avoid hardcoding different checkpoint paths in Colorization and Captioning, Milestone 2 will use one shared configuration file:

```text
configs/milestone_2.yaml
```

The shared encoder settings should be defined in one place:

```yaml
encoder:
  checkpoint_path: checkpoints/finetuning_best_model.pth
  input_size: 224
```

### Configuration convention

- `checkpoint_path` is relative to the repository root.
- Run project commands from the repository root so the relative path resolves consistently.
- Both Colorization and Captioning should read the encoder checkpoint path from this shared configuration rather than defining separate paths.
- Do not duplicate or override the shared checkpoint path in task-specific configs unless the team explicitly agrees to do so.
- `input_size` records the agreed initial image resolution. The data pipeline is responsible for resizing images; `VisualEncoder` itself does not read this YAML file or resize inputs automatically.

**Important implementation note:** This file establishes the shared configuration convention. Code that loads YAML and passes `checkpoint_path` into `VisualEncoder` must be connected by the relevant training/inference entry points as those are implemented. Until that integration is added, the encoder still needs its `checkpoint_path` argument explicitly.

Example direct encoder usage from the repository root:

```python
from src.models import VisualEncoder

encoder = VisualEncoder(
    checkpoint_path="checkpoints/finetuning_best_model.pth"
)
```

## 5. Environment preparation

Use the repository's existing dependency instructions and dependency files as the source of truth. Do not independently upgrade or replace core packages such as PyTorch or torchvision without coordinating with the team.

Before implementing your task:

- Activate the project's virtual environment.
- Install the repository dependencies using the documented project setup.
- Confirm that imports from `src` work when running commands from the repository root.
- Confirm that the shared checkpoint exists at the expected path.
- Run the relevant existing tests before making changes, so pre-existing failures can be distinguished from new ones.

Training can be performed in an environment with a compatible GPU. The local environment used by the team member for development does not have to be the same, provided dependencies and interfaces remain compatible.

## 6. Shared VisualEncoder rules

Use the existing implementation:

```text
src/models/visual_encoder.py
```

Do not create another copy of the shared encoder inside either task package.

Key conventions:

- Input images are RGB or grayscale tensors with values in `[0, 1]`.
- The encoder handles grayscale channel expansion and ImageNet normalization internally.
- Do not ImageNet-normalize the input a second time before passing it to `VisualEncoder`.
- Colorization targets remain RGB tensors in `[0, 1]`; do not ImageNet-normalize the target.
- Colorization may compare frozen and fine-tuned encoder experiments if agreed by its workstream.
- Captioning must keep the visual encoder frozen, as required by the assignment.
- Use the feature outputs and tensor shapes documented in `shared_encoder.md` and `interface_contracts.md`.

## 7. Workstream ownership

Follow the responsibilities recorded in `implementation_plan.md`:

| Team member | Main responsibility |
|---|---|
| Omar | Shared Encoder and integration |
| Hossam | Colorization model, decoder, and training |
| Mariam Ibrahim | Colorization dataset, paired transforms, and DataLoaders |
| Mariam Tarek | Captioning dataset, vocabulary, and preprocessing |
| Logy | Captioning decoder, training, and generation |

Coordinate before changing shared interfaces, common configuration, or files used by multiple workstreams.

## 8. Git and collaboration rules

- Work on the branch assigned or agreed for your workstream.
- Keep commits focused on your task.
- Do not commit datasets, model checkpoints, virtual environments, or generated training outputs.
- Do not modify Milestone 1 classification behavior as part of Milestone 2 work.
- Open a pull request and describe what changed, how it was tested, and whether it affects a shared interface.
- If you discover a mismatch between implementation and design documents, raise it before making a breaking change.

---

## Ready-to-start checklist

Before starting implementation, make sure you have:

- [ ] Pulled the latest repository changes.
- [ ] Read the relevant Milestone 2 design documents.
- [ ] Prepared and activated your local environment.
- [ ] Downloaded the shared M1 checkpoint from Google Drive.
- [ ] Placed it at `checkpoints/finetuning_best_model.pth`.
- [ ] Verified its SHA-256 hash against the team's expected value.
- [ ] Reviewed the shared configuration convention in `configs/milestone_2.yaml`.
- [ ] Understood your workstream responsibilities and the shared interface contracts.

**Start implementation only after completing the relevant setup and reading the design documents.**
