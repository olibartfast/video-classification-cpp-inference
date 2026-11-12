# Specification-driven development

Start with the project constitution, then the dated packet for the work being changed. This structure follows [apply-spec-driven-development](https://github.com/olibartfast/skills/tree/master/apply-spec-driven-development).

## Project constitution

- [Mission](mission.md): product purpose and boundaries.
- [Technical stack](tech-stack.md): supported runtime and constraints.
- [Roadmap](roadmap.md): outcome slices and current evidence.

## Feature packets

| Created | Feature | Status |
| --- | --- | --- |
| 2026-11-12 | [Colab GPU smoke](2026-11-12-colab-gpu-smoke/requirements.md) · [plan](2026-11-12-colab-gpu-smoke/plan.md) · [validation](2026-11-12-colab-gpu-smoke/validation.md) | Harness/notebook prepared; runtime execution pending. |
| 2026-11-12 | [Real-model and temporal validation](2026-11-12-model-validation/requirements.md) · [plan](2026-11-12-model-validation/plan.md) · [validation](2026-11-12-model-validation/validation.md) | Specified; model parity, training, benchmark and integration remain planned. |

The date records when the specification work began. The corrected packets adopt existing work retrospectively; they do not claim validation-before-code occurred for the already committed smoke harness. The first new runtime checks must use the recorded validation criteria before execution.
