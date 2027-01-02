# Getting started

Grove is not on NuGet yet. You need the .NET 10 SDK or a newer one, and a copy of the code:

```
git clone https://github.com/SECT19N/Grove.git
cd Grove
dotnet run -c Release --project Grove.Samples -- spirals
```

To use it in your own project, add a reference to the parts you need. `Grove.Models` is a good start:

```
dotnet add reference C:/path/to/Grove/Grove.Models/Grove.Models.csproj
```

## Samples

```
dotnet run -c Release --project Grove.Samples -- spirals
dotnet run -c Release --project Grove.Samples -- mnist
dotnet run -c Release --project Grove.Samples -- short
dotnet run -c Release --project Grove.Samples -- images C:\my\images 64 20
dotnet run -c Release --project Grove.Samples -- finetune C:\my\images
dotnet run -c Release --project Grove.Samples -- recognize photo.jpg
dotnet run -c Release --project Grove.Samples -- heatmap photo.jpg
dotnet run -c Release --project Grove.Samples -- detect masks
dotnet run -c Release --project Grove.Samples -- cells
dotnet run -c Release --project Grove.Samples -- table houses.csv price
dotnet run -c Release --project Grove.Samples -- sounds
dotnet run -c Release --project Grove.Samples -- speech
dotnet run -c Release --project Grove.Samples -- lora
dotnet run -c Release --project Grove.Samples -- compress
dotnet run -c Release --project Grove.Samples -- order
dotnet run -c Release --project Grove.Samples -- search
dotnet run -c Release --project Grove.Samples -- match
dotnet run -c Release --project Grove.Samples -- gpu
dotnet run -c Release --project Grove.Samples -- grokking
dotnet run -c Release --project Grove.Samples -- gpt book.txt
dotnet run -c Release --project Grove.Samples -- chat
dotnet run -c Release --project Grove.Samples -- chat-finetune
dotnet run -c Release --project Grove.Samples -- compare SmolLM3-3B reference.safetensors BFloat16
dotnet run -c Release --project Grove.Samples -- similar "public transport in winter"
dotnet run -c Release --project Grove.Samples -- similar-finetune
dotnet run -c Release --project Grove.Samples -- transcribe speech.mp3
dotnet run -c Release --project Grove.Samples -- forecast
dotnet run -c Release --project Grove.Samples -- bikes
dotnet run -c Release --project Grove.Samples -- unusual
dotnet run -c Release --project Grove.Samples -- cartpole
dotnet run -c Release --project Grove.Samples -- pendulum
dotnet run -c Release --project Grove.Samples -- draw digits.png
```

Always use `-c Release` for training. Debug builds are many times slower.

Experiments need no project. Put this in a file such as `try.cs` and start it with `dotnet run -c Release try.cs`:

```csharp
#:project C:/path/to/Grove/Grove.Models
using Grove.Core;
using Grove.Models;

Console.WriteLine(Networks.Mlp([8], 3).Forward(Tensor.Randn(2, 4)).Argmax(1).ToArray().Length);
```

## The short way

```csharp
Module model = Networks.Cnn(10);
model.Fit(training, new CrossEntropyLoss(), epochs: 5, validation: test);          // datasets, or tensors with validationShare: 0.2
Console.WriteLine(model.Evaluate(test, new CrossEntropyLoss()));
ModelFile.Save("digits.safetensors", model);                                       // weights and structure in one file

Module loaded = ModelFile.Load("digits.safetensors");                              // no code for the network needed
Tensor scores = loaded.Predict(images);
```

`Fit` uses AdamW with a rate that rises and then falls, and shows a progress bar. Everything can be replaced: optimizer, metrics, augmentation, callbacks. [`Trainer`](images.md#your-own-images) offers more, such as checkpoints and gradient clipping.

`ModelFile` can also keep texts, such as class names: `ModelFile.Save(path, model, notes)` and `ModelFile.Open(path).Notes`.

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
