# Adapters and smaller models

## Adapting large models: LoRA and DoRA

Instead of all weights, train small additions to some of them. They need little memory, their file is small, and taking them off brings the original model back.

```csharp
model.Build(sample);                                                 // or load a finished model
Adapters.Add(model, name => name.Contains("attention"), rank: 8);    // freezes everything else; learnLength: true makes it DoRA
// train as usual, then
Adapters.Save("task.safetensors", model);

Adapters.Load("task.safetensors", original);                         // put it on the same original model later
Adapters.Merge(original);                                            // optional: make it part of the weights
```

This works for every layer, including your own. `model.Summary(...)` and the error message list the weight names. A new head that you unfreeze is saved in the same file.

A training step with LoRA for a language model of the size of SmolLM2-135M, with 6 texts of 50 tokens, took 1.0 to 1.6 seconds on an i5-1135G7, depending on how hot the laptop was. It used about 3.1 GB of memory at most. Most of the time goes into the matrix products of the model itself.

## Smaller models

After training, store the weights in a smaller number type, the same one everywhere or a different one per layer:

```csharp
model.Quantize(NumberType.Int8);
model.Quantize(name => name.StartsWith("vision") ? NumberType.Float16 : NumberType.Int8);
Checkpoint.Save("small.safetensors", model);                         // loading it brings the types back
```

Measured with the sample `compress` on a laptop processor (i5-1135G7):

| Type | ResNet-18 | One photo | Same answer as 32 bits | LeNet on MNIST |
|---|---|---|---|---|
| `Float32` | 44.6 MB | 37 ms | | 99.29 % |
| `Float16`, `BFloat16` | 22.4 MB | 41 ms | 100 % | 99.29 % |
| `Int8` | 11.3 MB | 21 ms | 96 % | 99.30 % |
| `Int4` | 7.0 MB | 45 ms | 81 % | 99.21 % |
| `Nf4` | 6.3 MB | 44 ms | 71 % | 99.18 % |
| `Ternary` | | | | 90.35 %, or 98.95 % when trained for it |

Language models gain more. This is SmolLM2-135M on the same laptop, writing one token at a time and reading a prompt of 256 tokens:

| Type | Memory | Writes, tokens per second | Reads, tokens per second |
|---|---|---|---|
| `Float32` | 538 MB | 44 | 677 |
| `Float16` | 269 MB | 25 | 535 |
| `BFloat16` | 269 MB | 31 | 562 |
| `Int8` | 136 MB | 81 | 847 |
| `Int4` | 85 MB | 75 | 536 |
| `Nf4` | 77 MB | 82 | 655 |

- `Int8` saves time in dense layers and convolutions, `Int4` and `Nf4` only in dense layers. Both need a processor with the VNNI instructions, and layers as small as those of LeNet gain nothing.
- `Int4` and `Nf4` suit large language models better than CNNs. In this small model, the texts of `Int4` are already visibly worse than those of `Int8`.
- For `Ternary`, wrap the layers while training: `new QuantizationAware(new Dense(128), NumberType.Ternary)`.
- Packed weights cannot be trained, but adapters on top of them can. Quantize to `Nf4` first and then call `Adapters.Add`, which is QLoRA.

`LanguageModel.LoadGguf` runs the language models in llama.cpp files, see [Language models and texts](language.md). For other models, `GgufFile` reads the weights and settings (F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0 and Q4_1), and `WeightMap` helps to match their names with yours.
