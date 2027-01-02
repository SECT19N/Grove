---
title: Grove
---

# Grove

A machine learning library in plain C#, with no third-party packages. It covers the whole way from files to a trained model: loading data, splitting, augmentation, networks, training, metrics, saving and prediction. It runs on the CPU, and larger CNNs and transformers also on the graphics chip.

```csharp
Module model = Networks.Cnn(10);
model.Fit(training, new CrossEntropyLoss(), epochs: 5, validation: test);          // datasets, or tensors with validationShare: 0.2
Console.WriteLine(model.Evaluate(test, new CrossEntropyLoss()));
ModelFile.Save("digits.safetensors", model);                                       // weights and structure in one file

Module loaded = ModelFile.Load("digits.safetensors");                              // no code for the network needed
Tensor scores = loaded.Predict(images);
```

[Get started](guides/getting-started.md) or look at a [report of a real training run](example/mnist.html).

## Guides

- [Getting started](guides/getting-started.md): setup, all samples, projects and limits
- [What should I use?](guides/choosing.md): the right model, loss and score for your task
- [Images](guides/images.md): classes, pretrained networks, segmentation, detection, the shape of each object, and heatmaps of where a model looks
- [Sound and speech](guides/sound.md): WAV, FLAC and MP3 files, sorting sounds, reading speech, Whisper
- [Language models and texts](guides/language.md): chat models from a folder or a single GGUF file, long texts, fine-tuning, search by meaning, SigLIP
- [Searching](guides/search.md): keep vectors in a file, search by meaning and by words, very many texts
- [Tables and forecasts](guides/tables.md): CSV files with gaps, forecasts that know holidays and prices in advance, unusual rows
- [Training and reports](guides/training.md): progress, checkpoints, search for settings, HTML reports
- [Building networks](guides/networks.md): your own layers, shared weights, several inputs and outputs
- [Adapters and smaller models](guides/smaller-models.md): LoRA, DoRA and quantization
- [Working with other programs](guides/other-programs.md): ONNX files, also with 8 and 4 bits, and weights from elsewhere
- [Using the graphics chip](guides/graphics-chip.md): what gets faster, and what does not
- [Learning by trying](guides/learning-by-trying.md): reinforcement learning with PPO, DQN and SAC, with choices or amounts as actions
- [Drawing new images](guides/drawing-images.md): diffusion models, asking for a class, and changing images

## More

- [API reference](xref:Grove.Core): every public type, from the comments in the code
- [Source code and issues](https://github.com/SECT19N/Grove)
- [Contributing](https://github.com/SECT19N/Grove/blob/master/CONTRIBUTING.md)
