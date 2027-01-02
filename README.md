# Grove

A machine learning library in plain C#, with no third-party packages. It covers the whole way from files to a trained model: loading data, splitting, augmentation, networks, training, metrics, saving and prediction. It runs on the CPU, and larger CNNs and transformers also on the graphics chip.

**[Documentation](https://sect19n.github.io/Grove/)** | **[API reference](https://sect19n.github.io/Grove/api/Grove.Core.html)** | **[Example report](https://sect19n.github.io/Grove/example/mnist.html)**

## Try it

You need the .NET 10 SDK or a newer one. Grove is not on NuGet yet, so clone the repository and start a sample:

```
dotnet run -c Release --project Grove.Samples -- spirals
dotnet run -c Release --project Grove.Samples -- mnist
```

Without a name, it lists all samples. Always use `-c Release` for training. Debug builds are many times slower.

## The short way

```csharp
Module model = Networks.Cnn(10);
model.Fit(training, new CrossEntropyLoss(), epochs: 5, validation: test);          // datasets, or tensors with validationShare: 0.2
Console.WriteLine(model.Evaluate(test, new CrossEntropyLoss()));
ModelFile.Save("digits.safetensors", model);                                       // weights and structure in one file

Module loaded = ModelFile.Load("digits.safetensors");                              // no code for the network needed
Tensor scores = loaded.Predict(images);
```

`Fit` uses AdamW with a rate that rises and then falls, and shows a progress bar. Everything can be replaced: optimizer, metrics, augmentation, callbacks. [`Trainer`](docs/guides/images.md#your-own-images) offers more, such as checkpoints and gradient clipping.

`ModelFile` can also keep texts, such as class names: `ModelFile.Save(path, model, notes)` and `ModelFile.Open(path).Notes`.

## Guides

- [Getting started](docs/guides/getting-started.md): setup, all samples, projects and limits
- [What should I use?](docs/guides/choosing.md): the right model, loss and score for your task
- [Images](docs/guides/images.md): classes, pretrained networks, segmentation, detection, the shape of each object, and heatmaps of where a model looks
- [Sound and speech](docs/guides/sound.md): WAV, FLAC and MP3 files, sorting sounds, reading speech, Whisper
- [Language models and texts](docs/guides/language.md): chat models from a folder or a single GGUF file, long texts, fine-tuning, search by meaning, SigLIP
- [Searching](docs/guides/search.md): keep vectors in a file, search by meaning and by words, very many texts
- [Tables and forecasts](docs/guides/tables.md): CSV files with gaps, forecasts that know holidays and prices in advance, unusual rows
- [Training and reports](docs/guides/training.md): progress, checkpoints, search for settings, HTML reports
- [Building networks](docs/guides/networks.md): your own layers, shared weights, several inputs and outputs
- [Adapters and smaller models](docs/guides/smaller-models.md): LoRA, DoRA and quantization
- [Working with other programs](docs/guides/other-programs.md): ONNX files, also with 8 and 4 bits, and weights from elsewhere
- [Using the graphics chip](docs/guides/graphics-chip.md): what gets faster, and what does not
- [Learning by trying](docs/guides/learning-by-trying.md): reinforcement learning with PPO, DQN and SAC, with choices or amounts as actions
- [Drawing new images](docs/guides/drawing-images.md): diffusion models, asking for a class, and changing images

## Projects

| Project | What is inside |
|---|---|
| `Grove.Core` | Tensors, automatic gradients, linear algebra, signal processing |
| `Grove.Backends.OpenCl` | Runs large operations on the graphics chip |
| `Grove.Nn` | Layers, activations, losses |
| `Grove.Optim` | Optimizers, learning rate schedules, gradient clipping |
| `Grove.Data` | Datasets, loaders, splits, augmentation for images, audio, tokens and tables |
| `Grove.Text` | Tokenizers, also those of published models, padding, chat formats |
| `Grove.Train` | Training loop, callbacks, LoRA and DoRA, quantization-aware training, forecasts, reinforcement learning |
| `Grove.Reports` | Charts, HTML reports, comparison of runs |
| `Grove.Metrics` | Accuracy, F1, ROC, mAP and many more |
| `Grove.IO` | Checkpoints in the safetensors format, reading and writing ONNX, `.npy` and GGUF files |
| `Grove.Models` | CNNs, U-Net, transformers, GAN, diffusion, trees, k-means and other classic models, unusual rows |
| `Grove.Generate` | Published language models, text encoders and speech recognition, text generation, beam search, speculative decoding |
| `Grove.Search` | Saves vectors and texts, and finds the nearest ones, by meaning and by words |
| `Grove.Diagnostics` | Model summary, gradient report, loss landscape, heatmaps for vision models |

## Limits

- Made for one computer: its processor and integrated graphics. NVIDIA cards are not used in a special way, so very large networks will be slow.
- Images: JPEG, PNG, WebP, GIF, BMP, TIFF, Netpbm, QOI and TGA, and animations as WebP, GIF or PNG. Sound: WAV, FLAC and MP3. Video is not read.
- Training uses 32-bit floats. Token and class ids are stored as floats too, which is exact up to 16.7 million.

## Tests and benchmarks

```
dotnet test Grove.slnx
dotnet run -c Release --project Grove.Benchmarks
```

## Taking part

- [Contributing](CONTRIBUTING.md): how to build, test and send a change
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [Accessibility](ACCESSIBILITY.md)

Grove is licensed under [Apache 2.0](LICENSE.txt).
