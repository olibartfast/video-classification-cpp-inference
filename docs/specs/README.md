# Video classification SDD

These specifications define proposed real-model evaluations and a future boundary for temporal action recognition. Requirements are numbered and trace into the design and sequenced tasks.

- [Requirements](requirements.md)
- [Design](design.md)
- [Tasks and acceptance](tasks.md)

## Evidence baseline

This checkout's local code and tests establish the existing C++ OpenCV preprocessing and CPU ONNX Runtime path. The related [huggingface-playground video_classification project](https://github.com/olibartfast/huggingface-playground/tree/98dbfb5cb2161ea5ffa75e636fd73ac1e30cbce0/video_classification) was inspected at master commit 98dbfb5cb2161ea5ffa75e636fd73ac1e30cbce0 (2026-11-12). It documents a Triton C++ application and a separate Python HMDB-51 frozen-feature probe workflow; neither makes its models or reported results validated in this repository.

Roboflow's action-recognition announcement was published 2026-11-11 and inspected 2026-11-12. The public inference implementation/docs were inspected at [roboflow/inference commit fad10bfc](https://github.com/roboflow/inference/tree/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d), including model docs and temporal request/response code. These sources establish that both V-JEPA 2.1 and Cosmos 3 Edge have action-recognition adapters in that ecosystem. They do not make either model a drop-in ONNX graph for this CLI.

Source entry points: [upstream HMDB-51 benchmark protocol and caveats](https://github.com/olibartfast/huggingface-playground/blob/98dbfb5cb2161ea5ffa75e636fd73ac1e30cbce0/video_classification/python/hmdb51/README.md), [pinned HMDB model configs](https://github.com/olibartfast/huggingface-playground/tree/98dbfb5cb2161ea5ffa75e636fd73ac1e30cbce0/video_classification/python/hmdb51/configs), and [probe training](https://github.com/olibartfast/huggingface-playground/blob/98dbfb5cb2161ea5ffa75e636fd73ac1e30cbce0/video_classification/python/hmdb51/train_probe.py); Roboflow [V-JEPA 2.1 contract](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/docs/models/vjepa2-1-action-recognition.md), [Cosmos 3 Edge contract](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/docs/models/cosmos3.md), [V-JEPA adapter](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/inference_models/models/vjepa2_1/model.py), [Cosmos temporal adapter](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/inference_models/models/cosmos3/cosmos3_action_recognition.py), [shared window/span interface](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/inference_models/models/base/action_recognition.py), [HTTP request entity](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference/core/entities/requests/action_recognition.py), and [HTTP response entity](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference/core/entities/responses/action_recognition.py).

Terms: **implemented** means present here and covered by local tests; **proposed** means specified but not implemented/validated here; **external integration** means a separate serving or temporal-output contract.

The requirements make no accuracy, parity, performance, or model availability claim.
