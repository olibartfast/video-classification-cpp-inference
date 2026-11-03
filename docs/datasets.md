# Action-recognition dataset shortlist

Research checked on 2026-11-03, starting from the [Hugging Face Papers with Code Space](https://huggingface.co/spaces/huggingface/paperswithcode) and its [Action Recognition task](https://paperswithcode.co/tasks/action-recognition). Dataset details below come from the publishers.

| Dataset | Use in this project | Source |
| --- | --- | --- |
| HMDB51 | First affordable six-model frozen-head experiment; use all three official splits | [Serre Lab release](https://huggingface.co/datasets/Serrelab/hmdb51/blob/main/README.md) |
| UCF101 | Broader general-action follow-up: 13,320 videos, 101 classes; preserve official group-separated splits | [UCF](https://www.crcv.ucf.edu/research/data-sets/ucf101/) |
| Something-Something V2 | Recommended temporal follow-up: 174 labels, 220,847 clips, fine-grained everyday-object interactions; evaluate on labeled validation rather than pretending hidden test labels are available | [Qualcomm](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) |
| EPIC-KITCHENS-100 | Later egocentric/robot-assistance direction: 100 hours, about 90K action segments; needs segment extraction and verb/noun handling | [Publisher](https://epic-kitchens.github.io/2026) |

Recommendation: HMDB51 first for implementation cost, then SSv2 to probe temporal discrimination. This is an engineering recommendation, not a claim about model rankings. Jester is another gesture-specific possibility ([publisher](https://www.qualcomm.com/developer/artificial-intelligence/datasets)).

For each experiment, keep the exact same ordered evaluation clips and class mapping across the six models. Use the same head training protocol, report frame counts/input sizes and upstream checkpoint supervision, and keep zero-shot and supervised results identifiable. Public checkpoint pretraining may overlap downstream datasets; frozen-head evaluation alone does not establish absence of pretraining overlap.

No dataset downloads or Brev instance provisioning have been started.
