# Milestone 2 — Implementation Plan & Task Handoff

## 1. Purpose

This document defines the implementation roadmap for Milestone 2 and clarifies the responsibilities, expected deliverables, dependencies, and integration requirements for every team member.

The goal is to allow team members to work independently while maintaining compatibility with the shared architecture and interface contracts.

This document complements:

- `architecture_design.md`
- `interface_contracts.md`
- `shared_encoder.md`

---

# 2. Overall Development Strategy

Milestone 2 consists of two independent tasks sharing the same pretrained visual encoder:

1. Image Colorization.
2. Image-to-Text Generation (Captioning).

Both tasks will use the shared `VisualEncoder` implementation.

The development process will follow these stages:

| Stage | Description |
|---|---|
| Stage 1 | Shared encoder preparation and verification |
| Stage 2 | Independent dataset implementation |
| Stage 3 | Independent model architecture implementation |
| Stage 4 | Training and evaluation |
| Stage 5 | Task-level testing |
| Stage 6 | Integration |
| Stage 7 | Final evaluation and documentation |

Colorization and Captioning can be developed in parallel after their shared dependencies and interfaces are understood.

---

# 3. Team Responsibilities

## 3.1 Omar — Shared Encoder & Integration

### Main Responsibility

Maintain the shared visual encoder and coordinate the integration of both tasks.

### Tasks

- Maintain `src/models/visual_encoder.py`.
- Ensure the selected M1 checkpoint loads correctly.
- Maintain the agreed feature extraction interface.
- Verify encoder compatibility with both tasks.
- Coordinate integration with the other developers.
- Integrate the Colorization and Captioning pipelines.
- Preserve existing Milestone 1 functionality.
- Implement or coordinate CLI extensions.
- Run integration and regression tests.

### Expected Deliverables

- Stable shared encoder implementation.
- Updated integration documentation when required.
- Integrated Colorization pipeline.
- Integrated Captioning pipeline.
- Integration tests.
- Final Milestone 2 execution instructions.

### Dependencies

- Colorization model interface from Hossam.
- Colorization dataset interface from Mariam Ibrahim.
- Captioning dataset interface from Mariam Tarek.
- Captioning decoder interface from Logy.

---

## 3.2 Hossam — Image Colorization Model

### Main Responsibility

Design, implement, train, and evaluate the Colorization model.

### Tasks

1. Study the shared `VisualEncoder` implementation.
2. Design the decoder architecture.
3. Connect the encoder features to the decoder.
4. Implement the image-to-image model.
5. Define the loss function.
6. Implement the training and validation loops.
7. Experiment with encoder freezing and fine-tuning.
8. Save the best model checkpoint.
9. Implement inference and prediction visualization.
10. Document the final architecture and training configuration.

### Expected Deliverables

- Colorization model implementation.
- Decoder implementation.
- Training script or training module.
- Validation and evaluation results.
- Best model checkpoint.
- Sample colorized predictions.
- Model usage instructions.

### Dependencies

- Shared Visual Encoder from Omar.
- Grayscale/RGB dataset and DataLoaders from Mariam Ibrahim.

### Important Requirements

- Use the shared encoder instead of implementing another ResNet18.
- Accept grayscale input.
- Produce RGB output.
- Ensure predictions match the target dimensions.
- Keep the output compatible with the agreed `[0, 1]` target representation.

---

## 3.3 Mariam Ibrahim — Colorization Dataset & Evaluation

### Main Responsibility

Prepare the Colorization dataset and evaluation pipeline.

### Tasks

1. Inspect the original image dataset.
2. Generate grayscale/RGB image pairs.
3. Preserve the correspondence between each grayscale image and its original RGB image.
4. Implement the required dataset class.
5. Implement synchronized transformations.
6. Prepare training, validation, and test splits.
7. Implement DataLoaders.
8. Implement PSNR and MAE evaluation.
9. Generate visual comparisons.
10. Document preprocessing decisions.

### Expected Deliverables

- Colorization dataset implementation.
- Grayscale/RGB pair generation.
- Training and validation DataLoaders.
- Test DataLoader.
- Evaluation metrics.
- Visualization utilities.
- Dataset usage instructions.

### Dependencies

- Original dataset.
- Agreed interface contracts.
- Model input requirements from Hossam.

### Important Requirements

Every sample must provide:

```python
{
    "grayscale": grayscale_tensor,  # [1, H, W]
    "rgb": rgb_tensor               # [3, H, W]
}
```

Both tensors must use `float32` and pixel values in `[0, 1]`.

Geometric transformations must be synchronized.

---

## 3.4 Mariam Tarek — Captioning Dataset & Evaluation

### Main Responsibility

Prepare the Captioning dataset, caption preprocessing, and evaluation pipeline.

### Tasks

1. Inspect the image-caption dataset.
2. Load images and associated captions.
3. Implement caption preprocessing.
4. Build the vocabulary or tokenizer.
5. Define special tokens.
6. Implement tokenization.
7. Handle padding and sequence lengths.
8. Implement attention masks when required.
9. Implement the collate functionality.
10. Prepare DataLoaders.
11. Implement BLEU and ROUGE-L evaluation.
12. Document preprocessing decisions.

### Expected Deliverables

- Captioning dataset implementation.
- Vocabulary/tokenizer implementation.
- Special token definitions.
- Caption preprocessing utilities.
- DataLoaders and collate functionality.
- Evaluation metrics.
- Dataset usage instructions.

### Dependencies

- Original image-caption dataset.
- Agreed interface contracts.
- Selected decoder requirements from Logy.

### Important Requirements

The dataset must provide images and their associated captions.

The exact batch representation must be agreed upon with Logy before finalizing the DataLoader interface.

The implementation must support the selected decoder's requirements for padding, masks, and sequence lengths.

---

## 3.5 Logy — Captioning Decoder & Training

### Main Responsibility

Design, implement, train, and evaluate the Captioning model.

### Tasks

1. Review the shared Visual Encoder interface.
2. Select the decoder architecture.
3. Design the visual feature projection.
4. Connect the frozen encoder to the decoder.
5. Implement the decoder.
6. Implement autoregressive caption generation.
7. Implement the training procedure.
8. Implement validation.
9. Implement inference and decoding.
10. Save the best model checkpoint.
11. Evaluate generated captions.
12. Document the final architecture and training configuration.

### Expected Deliverables

- Captioning model implementation.
- Visual feature projection.
- Decoder implementation.
- Training and validation logic.
- Autoregressive inference implementation.
- Best model checkpoint.
- Sample generated captions.
- Training and evaluation results.
- Model usage instructions.

### Dependencies

- Shared Visual Encoder from Omar.
- Captioning dataset and DataLoaders from Mariam Tarek.

### Important Requirements

- The shared Visual Encoder must remain frozen.
- Projection layers and decoder parameters may be trainable.
- The model must support autoregressive generation.
- The implementation must support the agreed image feature representation.
- The decoder must use one of the architectures allowed by the assignment.

---

# 4. Suggested Development Order

## Phase 1 — Preparation

All team members:

- Read `architecture_design.md`.
- Read `interface_contracts.md`.
- Review their assigned responsibilities.
- Confirm dependencies with the relevant team members.

Omar:

- Verify the shared encoder is available on `main`.
- Confirm that the checkpoint path is correct.
- Provide the team with the encoder usage example.

## Phase 2 — Dataset Development

Mariam Ibrahim:

- Implement grayscale/RGB pairs.
- Implement transformations and DataLoaders.
- Verify sample dimensions and pixel ranges.

Mariam Tarek:

- Implement image-caption loading.
- Implement vocabulary/tokenization.
- Implement padding and collate functionality.
- Verify the output batch format with Logy.

## Phase 3 — Model Development

Hossam:

- Implement the Colorization architecture.
- Connect the shared encoder.
- Test a forward pass using a sample batch.

Logy:

- Select the Captioning decoder.
- Implement feature projection.
- Connect the frozen encoder.
- Test a forward pass using a sample batch.

## Phase 4 — Training and Evaluation

Hossam:

- Train the Colorization model.
- Compare the agreed encoder training configurations.
- Evaluate using PSNR and MAE.
- Save predictions and checkpoints.

Logy:

- Train the Captioning model.
- Validate autoregressive generation.
- Evaluate using BLEU and ROUGE-L.
- Save generated captions and checkpoints.

Mariam Ibrahim and Mariam Tarek:

- Support evaluation.
- Verify metrics.
- Prepare visualizations and results.

## Phase 5 — Integration

Omar coordinates:

- Integrating both task modules.
- Connecting datasets to their corresponding models.
- Verifying checkpoint loading.
- Testing inference.
- Preserving Milestone 1 behavior.
- Adding CLI functionality where required.

## Phase 6 — Final Testing

The team verifies:

- Both tasks run independently.
- Both tasks use the shared encoder.
- Encoder checkpoint loading works.
- Colorization produces RGB images.
- Captioning produces autoregressive captions.
- Evaluation metrics execute correctly.
- Existing Milestone 1 tests still pass.
- Documentation and execution instructions are complete.

---

# 5. Suggested Repository Structure

The following is a proposed organization. Existing working modules should be preserved where possible, and new files should follow the established repository conventions.

```text
src/
├── models/
│   ├── visual_encoder.py
│   └── ...
│
├── colorization/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── captioning/
│   ├── dataset.py
│   ├── vocabulary.py
│   ├── model.py
│   ├── decoder.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
└── ...
```

Additional directories may be introduced for checkpoints, experiment results, and generated predictions.

The final structure should be agreed upon before creating duplicate or overlapping modules.

---

# 6. Git and Collaboration Workflow

## 6.1 Branch Strategy

Each developer should work on a separate feature branch.

Suggested branches:

```text
main
│
├── milestone-2/shared-encoder
├── milestone-2/colorization-dataset
├── milestone-2/colorization-model
├── milestone-2/captioning-dataset
└── milestone-2/captioning-model
```

Branch names can be adjusted according to the actual Git workflow.

## 6.2 Pull Request Requirements

Before opening a Pull Request:

- Verify that the code runs.
- Run relevant tests.
- Avoid committing datasets.
- Avoid committing large model checkpoints unless explicitly required.
- Update relevant documentation.
- Explain the implemented functionality.
- Mention any changes to shared interfaces.

## 6.3 Integration Rules

- Do not directly modify shared interfaces without coordination.
- Do not duplicate the shared encoder.
- Keep Colorization and Captioning implementations independent.
- Avoid modifying unrelated Milestone 1 files.
- Resolve integration conflicts through communication and code review.

---

# 7. Definition of Done

A component is considered ready for integration when:

- Its implementation is complete.
- It follows the agreed interface contracts.
- Its dependencies are clearly documented.
- A basic forward pass or data-loading test succeeds.
- Relevant unit tests pass.
- Its usage is documented.
- Its owner has communicated any remaining limitations.

A task is considered complete when:

- Training and evaluation have been performed.
- The best checkpoint is saved.
- Inference works.
- Results are documented.
- The component passes integration testing.

---

# 8. Final Deliverables

## Image Colorization

- Dataset preparation pipeline.
- Colorization model.
- Training implementation.
- Best checkpoint.
- Evaluation metrics.
- Sample predictions.
- Documentation.

## Image Captioning

- Captioning dataset pipeline.
- Vocabulary/tokenization implementation.
- Captioning model.
- Training implementation.
- Best checkpoint.
- Autoregressive inference.
- Evaluation metrics.
- Sample generated captions.
- Documentation.

## Shared Integration

- Shared Visual Encoder.
- Integrated task pipelines.
- CLI integration.
- Integration tests.
- Updated project documentation.

---

# 9. Document Status

**Status:** Initial Implementation Plan

This document defines the proposed development workflow and team responsibilities.

Implementation-specific details may evolve, but changes affecting shared interfaces or dependencies must be communicated to the relevant team members.