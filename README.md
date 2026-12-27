# Grove

A machine learning library in plain C#, with no third-party packages. It covers the whole way from files to a trained model: loading data, splitting, augmentation, networks, training, metrics, saving and prediction. It runs on the CPU, and larger CNNs also on the graphics chip.

## Try it

```
dotnet run -c Release --project Grove.Samples -- spirals
dotnet run -c Release --project Grove.Samples -- mnist
dotnet run -c Release --project Grove.Samples -- short
dotnet run -c Release --project Grove.Samples -- images C:\my\images 64 20
dotnet run -c Release --project Grove.Samples -- finetune C:\my\images
dotnet run -c Release --project Grove.Samples -- recognize photo.jpg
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
dotnet run -c Release --project Grove.Samples -- similar "public transport in winter"
dotnet run -c Release --project Grove.Samples -- transcribe speech.wav
dotnet run -c Release --project Grove.Samples -- forecast
dotnet run -c Release --project Grove.Samples -- unusual
dotnet run -c Release --project Grove.Samples -- cartpole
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

`Fit` uses AdamW with a rate that rises and then falls, and shows a progress bar. Everything can be replaced: optimizer, metrics, augmentation, callbacks. `Trainer` below offers more, such as checkpoints and gradient clipping.

`ModelFile` can also keep texts, such as class names: `ModelFile.Save(path, model, notes)` and `ModelFile.Open(path).Notes`.

## Your own images

Make one folder per class, with JPEG, PNG or BMP files inside.

```
images/
  cats/  1.png  2.png  ...
  dogs/  1.png  2.png  ...
```

```csharp
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

Tensor.Seed(1);
ImageFolder images = new("images");
Subset<Sample>[] parts = DatasetSplit.Random(images, new Random(1), 0.7, 0.15, 0.15);     // training, validation, test

ITransform augment = new Compose(new RandomResizedCrop(64, 64, SmallestShare: 0.5f), new RandomHorizontalFlip(), new ColorJitter(0.2f, 0.2f, 0.2f));
ITransform plain = new Resize(64, 64);
DataLoader training = new(parts[0], 32, shuffle: true, transform: augment.OnInput(), workers: 4);
DataLoader validation = new(parts[1], 32, transform: plain.OnInput(), workers: 4);
DataLoader test = new(parts[2], 32, transform: plain.OnInput(), workers: 4);

Module model = Networks.Cnn(images.Classes.Length);
Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.003f), new TrainingOptions {
    Epochs = 20,
    Metrics = [new Accuracy()],
    Callbacks = [new ProgressBar(), new SaveBest("best.safetensors", "accuracy", higherIsBetter: true)]
});
trainer.Fit(training, validation);

// Later, or in another program: create the same network, build its layers, and load the weights.
Module loaded = Networks.Cnn(images.Classes.Length);
loaded.Build(Tensor.Zeros(1, 3, 64, 64));
Checkpoint.Load("best.safetensors", loaded);
Trainer tester = new(loaded, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Metrics = [new Accuracy()] });
Console.WriteLine($"Test data: {tester.Test(test)}");

Tensor photo = plain.Apply(ImageFile.Read("photo.png", channels: 3), new Random());
int best = (int) tester.Predict(photo.Unsqueeze(0)).Argmax(1).Item();
Console.WriteLine(images.Classes[best]);
```

Folders inside folders work too. Choose which one names the class:

```csharp
new ImageFolder("images");                                          // farm/cats/1.jpg is "farm"
new ImageFolder("images", classOf: ImageFolder.LastFolder);         // farm/cats/1.jpg is "cats", together with city/cats
new ImageFolder("images", classOf: ImageFolder.FolderPath);         // farm/cats/1.jpg is "farm/cats"
new ImageFolder("images", classOf: path => path.Contains("cat") ? "cat" : "other");
```

If validation images have their own folder, pass `classes: training.Classes` so that both use the same numbers. `images.Skipped` lists images that were left out, for example WebP files.

Any other format, such as video frames or medical scans, needs only a function that returns a tensor. Files are then read one by one while training:

```csharp
IDataset<string> files = new ListDataset<string>(Directory.GetFiles("scans"));
IDataset<Sample> scans = new MapDataset<string, Sample>(files, path => new Sample(ReadScan(path), Tensor.Full(ClassOf(path))));
```

**Large photos** should be shrunk only once. This writes one file and uses it again in later runs, until the images or the settings change:

```csharp
ImageFolder photos = new("images", shortSide: 96);                  // reads large JPEG files at reduced size
using PackedDataset packed = PackedDataset.Create("images.pack", photos, new ResizeShortSide(96, OnlyShrink: true).OnInput(), compact: true);
Subset<Sample>[] parts = DatasetSplit.Stratified(packed, photos.Labels, new Random(1), 0.7, 0.15, 0.15);     // keeps the mix of classes
```

Things worth knowing:

- Augmentation belongs on the training loader only. The validation loader should show the real images.
- Images are `[batch, channels, height, width]` with values from 0 to 1. Class targets are plain numbers: 0, 1, 2 and so on.
- Networks return raw scores. The losses apply softmax or sigmoid themselves.

## Starting from a pretrained network

With fewer than a few thousand images, start from a network that has already learned from many photos. Seven are available. This is what they reached on 278 photos of ants and bees, after 6 epochs at 160 by 160 pixels on a laptop CPU:

| `Pretrained.` | Best accuracy | Million weights | Training | Features |
|---|---|---|---|---|
| (from nothing) | 68.9% | 11.2 | 164 s | |
| `MobileNetV3` | 89.9% | 4.2 | 49 s | 1280 |
| `ConvNextAtto` | 95.0% | 3.4 | 66 s | 320 |
| `EfficientNetB0` | 94.1% | 4.0 | 81 s | 1280 |
| `VitTiny` | 95.0% | 5.5 | 85 s | 192 |
| `ResNet18` | 93.3% | 11.2 | 97 s | 512 |
| `ResNet34` | 94.1% | 21.3 | 176 s | 512 |
| `ResNet50` | 95.0% | 23.5 | 275 s | 2048 |

These are the best epochs on only 119 validation photos, where one photo is 0.8%. So differences of 1 or 2% mean nothing here. Compare them on your own images with `dotnet run -c Release --project Grove.Samples -- finetune <folder> 6 160 top all`. Training ResNet-50 needs several GB of memory.

```csharp
Sequential backbone = Pretrained.ResNet18(head: false, download: true);      // 512 features per image, without the last layer
backbone.FreezeUntil("stage2");                                              // the first layers stay as they are
Module model = new Sequential(backbone, new Dense(images.Classes.Length));

Callbacks = [new UnfreezeLater(3, rateScale: 0.1f, backbone["stage3"], backbone["stage4"])]     // 3 epochs only the new layer, then these too, but slowly
```

- `backbone.Until("stage3")` keeps only the first part. Add `new GlobalAvgPool()` after it. This can work better for images that look nothing like photos.
- Images go in with values from 0 to 1. The network shifts the colors itself.
- `VitTiny` needs to know the image size: `Pretrained.VitTiny(head: false, imageSize: 160)`. The others take any size from 32 pixels.
- Weights from other programs: `WeightMap.Load("file.safetensors", model, name => ...)` with a function that turns their names into yours.

## Marking objects pixel by pixel

Segmentation needs photos and one mask image for each. They belong together by name:

```csharp
MaskFolder photos = new("photos", "masks", maskEnding: "_mask");             // street.jpg and street_mask.png, the gray value of a pixel is its class
Subset<Sample>[] parts = DatasetSplit.Random(photos, new Random(1), 0.8, 0.2);
ITransform augment = new Compose(new RandomResizedCrop(192, 192, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.2f, 0.2f, 0.2f));
DataLoader training = new(parts[0], 8, shuffle: true, transform: augment.OnMask(), workers: 4);             // OnMask moves the mask along
DataLoader validation = new(parts[1], 8, transform: new Resize(192, 192).OnMask());

BackboneUNet model = UNet.On(Pretrained.ResNet18(head: false, download: true), classCount: 3);              // classes 0 to 2, where 0 is usually the background
Trainer trainer = new(model, new PixelOverlapLoss(), new AdamW(0.001f), new TrainingOptions {
    Epochs = 15, Metrics = [ConfusionMetric.MeanIou(3), ConfusionMetric.Iou(3, 1, "iou road")], Callbacks = [new ProgressBar()]
});
trainer.Fit(training, validation);
```

- `MaskKind.ObjectNumbers` is for masks with a number per object, and `MaskKind.Colors` for a color per class. Pixels with the number 255 do not count.
- `UNet.On` takes ResNet, EfficientNet, MobileNet and ConvNeXt. `new UNet(classCount)` starts from nothing.
- With `Examples` in `HtmlReport`, the report shows photo, true mask and the model's mask side by side.
- The sample `segment` marks pedestrians in 170 street photos. After 15 epochs, the mean overlap with the true masks was 73.9% from nothing and 82.2% from ResNet-18 (71.4% for the pedestrians alone).

## Finding objects

A detector draws a box around each object. The boxes can come from YOLO text files, a COCO file, or masks with a number per object:

```csharp
DetectionDataset photos = DetectionDataset.FromYolo("photos", "labels", ["cat", "dog"]);                    // or FromCoco, or FromMasks
Subset<Sample>[] parts = DatasetSplit.Random(photos, new Random(1), 0.8, 0.2);
ITransform augment = new Compose(new RandomResizedCrop(256, 256, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.3f, 0.3f, 0.3f));
DataLoader training = new(parts[0], 8, shuffle: true, transform: augment.OnBoxes(), collate: Collate.Boxes, workers: 4);     // OnBoxes moves the boxes along
DataLoader validation = new(parts[1], 8, transform: new Resize(256, 256).OnBoxes(), collate: Collate.Boxes);

Sequential backbone = Pretrained.ResNet18(head: false, download: true);
backbone.FreezeUntil("stage1");
Detector model = new(backbone, photos.Classes.Length);
Trainer trainer = new(model, new DetectionLoss(), new AdamW(0.001f), new TrainingOptions {
    Epochs = 20, ClipNorm = 10, Schedule = Schedulers.WarmupCosine(0.001, 2 * training.BatchCount), Metrics = [DetectionPrecision.AtHalf(), DetectionPrecision.Strict()]
});
trainer.Fit(training, validation);

foreach (Detection found in model.Find(validation.First().Input)) {
    Console.WriteLine($"photo {found.Image}: {photos.Classes[found.Class]} {found.Score:P0} at {string.Join(", ", found.Box)}");
}
```

- `map50` counts a box as right if it overlaps the real one by half. `map` also asks for exact boxes.
- `TransformExtensions.Mosaic` sometimes joins four photos into one, which helps with small datasets.
- With `Examples` in `HtmlReport`, the report shows the photos with their boxes.
- The sample `detect` finds pedestrians after training on 136 street photos. On 34 others it reached 0.91 for `map50` and 0.51 for `map` after 20 epochs, in about 8 minutes. These photos show mostly large, clearly visible people. Small objects in crowded scenes are harder and were not tested.

## Sounds and speech

One folder of WAV or FLAC files per class is enough. `AudioFile.ReadMono` reads a single one. All sounds are brought to one rate and length, and become pictures of their pitches over time:

```csharp
AudioFolder sounds = new("sounds", sampleRate: 16000, seconds: 2);
Subset<Sample>[] parts = DatasetSplit.Stratified(sounds, sounds.Labels, new Random(1), 0.8, 0.2);
LogMel picture = new(16000);
ITransform augment = new Compose(new SoundAugment(16000), picture, new HideBands());

Sequential model = Networks.AudioCnn(sounds.Classes.Length);
model.Fit(new DataLoader(parts[0], 32, shuffle: true, transform: augment.OnInput(), workers: 4), new CrossEntropyLoss(), 15,
    new DataLoader(parts[1], 64, transform: picture.OnInput()));
```

If several people or places are in the recordings, keep all sounds of some of them for validation. Otherwise the result looks better than it is.

`SpeechReader` writes down what somebody says, letter by letter. It learns from sounds and their texts, without knowing when each letter is spoken:

```csharp
LetterReader letters = new(" abcdefghijklmnopqrstuvwxyz'");
SpeechReader reader = new(letters.LetterCount);
// Samples hold a picture (LogMel with TimeFirst: true) and letters.Encode("some text"). Collate.Pad(targetValue: -1) joins them.
Trainer trainer = new(reader, new CtcLoss(), new AdamW(), new TrainingOptions { Epochs = 20, ClipNorm = 5, Metrics = [ReadingErrors.Words(letters), ReadingErrors.Letters(letters)] });
string[] texts = letters.ReadCarefully(reader.Predict(pictures));
```

Both samples use the Free Spoken Digit Dataset: 3,000 recordings of the English digits by six people. All sounds of one person are kept for validation, so the numbers are for a voice the network never heard:

| Sample | Result |
|---|---|
| `sounds`: which digit is it? 12 epochs, tried once for each of the six people | 82 % right on average, from 69 % to 92 % depending on the person |
| `speech`: several digits in a row, read as text. 20 epochs, one person | 14 % of the words wrong, 8 % of the letters |

Five voices are too few to learn from for all others, which is why the results differ so much. Record as many different people as you can.

## Watching the training

`ProgressBar` shows a moving bar and leaves one line per epoch. Both can be changed:

```csharp
new ProgressBar {
    Parts = [Show.Loss, Show.Score("accuracy"), Show.LearningRate, Show.TimeLeft, progress => $"step {progress.Trainer.Step}"],
    EpochLine = result => $"{result.Epoch}: {result.Metrics["accuracy"]:P1}"
}
```

Useful companions in `TrainingOptions`:

```csharp
ClipNorm = 1,
Schedule = Schedulers.WithWarmup(200, (step, total) => 0.001),                  // warm up, then stay
CheckpointPath = "run.safetensors", Resume = true,                               // continue after a stop
Metrics = [new Accuracy(), ConfusionMetric.MacroF1(classCount), new FunctionMetric("error", (prediction, target) => (prediction - target).Abs())],
Callbacks = [
    new ProgressBar(),
    new LowerRateOnPlateau(factor: 0.5f, patience: 3),
    new EarlyStopping(patience: 8, restoreBest: true),
    new CsvLog("history.csv")
]
```

`Console.WriteLine(model.Summary(sample))` prints a table of all layers with shapes, weights and times. It needs `using Grove.Diagnostics;`.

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

`LanguageModel.LoadGguf` runs the language models in llama.cpp files. For other models, `GgufFile` reads the weights and settings (F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0 and Q4_1), and `WeightMap` helps to match their names with yours.

## Pictures and texts together

`Siglip` tells how well texts describe a picture. It has an image part and a text part, so it can recognize things that were never a class in training:

```csharp
Siglip model = Siglip.Load("model.safetensors");                     // google/siglip2-base-patch16-224, 1.5 GB, not downloaded for you
JsonTokenizer tokenizer = JsonTokenizer.Load("tokenizer.json", lowerCase: true);
model.Quantize(name => name.StartsWith("vision.") ? NumberType.Float16 : NumberType.Int8);

string[] texts = ["a photo of a dog", "a photo of a cat"];
Tensor tokens = TextBatches.Pad([.. texts.Select(text => tokenizer.EncodeFixed(text, 64))], 0).Tokens;
Tensor photo = new Compose(new Resize(224, 224)).Apply(ImageFile.Read("dog.jpg", 3), new Random(0)).Unsqueeze(0);
Tensor chances = model.Compare(model.EmbedImages(photo), model.EmbedTexts(tokens)).Sigmoid();
```

- With this mix of types the model needs 471 MB instead of 1501 MB. `Float16` is about as fast as `Float32` for a network of this size, and `Int8` about 1.5 times as fast.
- Not tested with the published numbers yet. The calculation is tested against a second version written by hand, and the names and sizes against the header of the real file.
- To train your own, use `PairLoss`. The sample `match` does this with a small model.

## Using a layer more than once

Use the same object at several places. Its weights exist once, collect the gradients of all uses, and are stored once by `ModelFile`:

```csharp
Sequential block = new(new Dense(64), new LayerNorm(), new Gelu());
Sequential network = new(new Dense(64), block, block, block, new Dense(10));
```

All transformers have a setting for this. Here, six layers run, but only one has to be stored:

```csharp
Gpt small = new(vocabularySize: 1000, new TransformerOptions { Layers = 6, DistinctLayers = 1 }, modern: true);
```

- This saves memory for weights, not time. While training, the results of every use are still kept.
- A network with shared layers can learn less than one of the same depth with separate layers. `DistinctLayers = 2` or `3` is a middle way.
- Avoid `BatchNorm` in a shared block, because it mixes the statistics of all uses. Other norms are fine.
- `Repeat` is the opposite: it stacks copies that each have their own weights.

## Published language models

`LanguageModel` loads models built like Llama from a folder as on Hugging Face, with `config.json`, `tokenizer.json` and safetensors files:

```csharp
LanguageModel model = LanguageModel.Load("SmolLM2-135M-Instruct", NumberType.Int8);
ChatMessage[] messages = [new(ChatTemplate.User, "What is the capital of France?")];
foreach (string piece in model.Answer(messages, new Random(), new GenerationOptions { MaxTokens = 200, Temperature = 0.3f })) {
    Console.Write(piece);
}
```

A single GGUF file, the format of llama.cpp, works too. It brings its settings and its tokenizer along:

```csharp
LanguageModel model = LanguageModel.LoadGguf("SmolLM2-135M-Instruct-Q4_K_M.gguf", NumberType.Int4);
```

- Llama from version 3 on, SmolLM2, Qwen 2, 2.5 and 3 are supported. Files with a tokenizer of the kind `llama`, such as those of Llama 2 and Mistral, are refused.
- Most files with 4, 5, 6, 8, 16 or 32 bits can be read, but not `Q2_K`, `Q3_K` and `IQ`. The numbers are unpacked and packed again in the type that you choose, which loses a little more.
- Checked with the real SmolLM2-135M: from a file with 16 bits, all scores are the same as from the published files up to 0.0001.

To teach it something new, train small additions with conversations of your own. Only the words of the assistant are learned:

```csharp
Adapters.Add(model.Network, name => name.Contains("attention.query") || name.Contains("attention.value"), rank: 8);
ListDataset<Sample> training = new([model.Chat!.EncodeForTraining([new(ChatTemplate.User, "Who are you?"), new(ChatTemplate.Assistant, "I am Grove.")])]);
new Trainer(model.Network, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Epochs = 20, ClipNorm = 1 }).Fit(new DataLoader(training, 6, shuffle: true, collate: Collate.Pad()));
```

- Llama up to 3.3, SmolLM2, Qwen 2, 2.5 and 3, and Mistral are supported. The stretched rotary positions of Llama 3.1 and later work (`llama3` and `linear`), other kinds such as `yarn` do not. Settings that Grove cannot calculate give an error with their name.
- Tested with the real SmolLM2-135M and Qwen3-0.6B. For Qwen2.5-0.5B the tokenizer, the names and the sizes are checked with the real files, but it has not written a text yet. Llama and Mistral, and with them the stretched positions, are only checked against a second calculation written by hand.
- Weights are packed one by one while loading. Qwen3-0.6B as `Int8` takes 600 MB, and needed 4.7 GB for a moment while loading.
- Qwen 3 thinks aloud before it answers. Write `/no_think` at the end of a question to keep it short.
- `JsonTokenizer` reads the tokenizers of these models, of Gemma, and of BERT.
- The sample `chat-finetune` teaches SmolLM2 six facts about a made-up library with 18 questions, and then asks in other words. Before, no answer was right. After 20 epochs with LoRA (about 5 minutes on an i5-1135G7) four of six were, and with an `Nf4` base only two. It is a very small model, and it mixes up similar facts.

## Texts by meaning

`TextEncoder` loads a published BERT from a folder as on Hugging Face and turns texts into vectors. Texts with a similar meaning get similar vectors, even without a word in common:

```csharp
TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
Tensor vectors = encoder.Embed(["He broke his leg while skiing.", "Tomatoes need a lot of sun."]);
float[] scores = TextEncoder.Similarity(encoder.Embed(["I hurt myself during a holiday"]), vectors).ToArray();     // the first one is higher
```

It is also a good start for sorting texts into classes, because it already knows the language:

```csharp
TextClassifier model = new(encoder.Network, classCount: 3);
Tensor tokens = encoder.Tokens(texts);                               // then train as usual, with a small rate such as 0.00003
```

- Models of the type `bert` work. RoBERTa, MPNet and others do not.
- With the real all-MiniLM-L6-v2, the similarities are those that its authors publish, to all four digits. As `Int8` they differ by up to 0.007.
- The sample `similar` searches in ten sentences, or in the lines of your own file.

## Speech to text

`SpeechToText` loads a published Whisper model from a folder as on Hugging Face and writes down what is said:

```csharp
SpeechToText model = SpeechToText.Load("whisper-tiny");
(float[] samples, int rate) = AudioFile.ReadMono("interview.flac");           // or WAV
string text = model.Transcribe(samples, rate, language: "en");               // leave out the language to detect it
```

- whisper-tiny gets 8.5 % of the words wrong in 109 English recordings of LibriSpeech dev-clean (upper case and punctuation do not count). `Int8` weights change that by 0.1 points. A recording of 47 seconds takes 3 to 4 seconds on an i5-1135G7. Larger Whisper models have the same format but were not tested, and neither were other languages.
- Long recordings are cut at a quiet moment into pieces of at most 30 seconds. There are no times for the words, and it does not tell speakers apart.
- With noise instead of speech, the model can make up words. Silent pieces are skipped.
- The sample `transcribe` takes your own file. For a few fixed words, a small model of your own (sample `speech`) is enough.

## Weights from other programs

`WeightMap` fills a model from a file with other names:

```csharp
Dictionary<string, Tensor> tensors = WeightMap.Split(Safetensors.Load("other.safetensors").Tensors, "in_proj_(weight|bias)$", "q_proj.$1", "k_proj.$1", "v_proj.$1");
WeightMap.Load(tensors, model, WeightMap.Rules(("^encoder\\.", "layer"), ("num_batches_tracked", null)), outputsFirst: true);
```

- `Split` cuts tensors that hold several weights in one.
- `outputsFirst: true` is for PyTorch files. Grove keeps attention weights the other way round. They are often square, so without it a wrong order would go unnoticed.
- `TransformerEncoderLayer` has options for what published models do differently: `attentionBias`, `activation` and `epsilon`. `AttentionPooling` turns a sequence into one vector.
- `JsonTokenizer` reads the `tokenizer.json` of Gemma, SigLIP 2, GPT-2, Llama 3, Qwen, BERT and similar models. Files with other rules, such as those of T5, are refused.

## Using networks in other programs

`Onnx` saves a trained network as an ONNX file, which ONNX Runtime, OpenVINO and many other programs can run without Grove:

```csharp
OnnxFile file = Onnx.Save("network.onnx", model, Tensor.Zeros(1, 3, 224, 224));      // an example input; wholeNumbers: true for tokens
Console.WriteLine($"{file.Operations} steps, any batch size: {file.AnyBatchSize} {file.Reason}");
```

- It writes down what a network calculates instead of asking each layer, so networks of your own work too. All sizes except the batch are fixed in the file.
- Compared with ONNX Runtime: the pretrained image networks, U-Net, the detector, the transformers, the speech reader and SmolLM2 give the same outputs. The speech reader keeps the batch size of the example.
- An operation that ONNX does not have, or a network that reads values with `ToArray` or `Item`, gives an error. A decision such as "if the largest value is above 1" cannot always be noticed, so compare a few outputs if your network has one.
- On a processor, ONNX Runtime was 1.2 to 3 times as fast as Grove for the pretrained networks, and the difference is larger for small ones. Use it if a finished network has to be quick.

## Several inputs and outputs

Derive the model from `MultiModule` if it sees, for example, a photo and a table row, or gives more than one answer:

```csharp
class HouseModel : MultiModule {
    readonly Module photo, row, price, kind;

    public HouseModel() {
        photo = AddChild(Networks.Cnn(32), "photo");
        row = AddChild(new Dense(32), "row");
        price = AddChild(new Dense(1), "price");
        kind = AddChild(new Dense(4), "kind");
    }

    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
        Tensor both = Tensor.Cat(1, photo.Forward(inputs["photo"]), row.Forward(inputs["row"]));
        return new Dictionary<string, Tensor> { ["price"] = price.Forward(both), ["kind"] = kind.Forward(both) };
    }
}
```

The dataset gives `new MultiSample(inputs, targets)` with the same names. The rest stays as it is:

```csharp
MultiLoss loss = new(("price", new HuberLoss(), 1), ("kind", new CrossEntropyLoss(), 0.5f));       // the number says how much each one counts
Trainer trainer = new(new HouseModel(), loss, new AdamW(), new TrainingOptions { Metrics = [new OutputMetric("kind", new Accuracy())] });
trainer.Fit(new DataLoader(training, 32, shuffle: true, transform: new RandomHorizontalFlip().OnInput("photo")));
```

- `MultiTensorDataset` makes such a dataset from tensors. The short form works too: `new HouseModel().Fit(data, loss)`.
- To prepare each input in its own way, chain with `Then`: `new Resize(64, 64).OnInput("photo").Then(scale.OnInput("row"))`.
- `PackedDataset` keeps the names. With `compact: true` it shrinks only the images, and table rows stay exact.
- `MixUp` and `CutMix` also blend the table row and the numbers to predict: `new CutMix(4) { Image = "photo" }`. The number is the count of classes of the first target. Further targets with classes go into `OtherClasses`. Use `SoftCrossEntropyLoss` with them.
- `HtmlReport` shows a confusion matrix for each output that has a `ConfusionMetric`, and `OutputClasses` names the classes.

The sample `order` shows a complete run on made-up orders: digits are read with 99.2%, and the total price is off by 0.67 on average (8.1 without the table row). Mixing made this task worse (1.84), because a price is a product and cannot be blended well.

## Finding good settings

`SettingsSearch` trains with many settings and ends weak runs early. After the first few runs, a run stops once its best value is worse than that of half of the others at the same epoch:

```csharp
SearchSpace space = new SearchSpace().Range("rate", 1e-4, 0.1, logarithmic: true).Whole("size", 16, 256, logarithmic: true).Choice("batch", 32, 64);
SearchResult result = SettingsSearch.Run(space.Random(20, new Random(1)), settings => {
    Module model = Networks.Mlp([settings.Get<int>("size")], 3);
    Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(settings.Get<float>("rate")), new TrainingOptions { Epochs = 10, Metrics = [new Accuracy()] });
    return new SearchRun(trainer, new DataLoader(training, settings.Get<int>("batch"), shuffle: true), new DataLoader(validation, 256));
}, "accuracy", higherIsBetter: true, log: Console.Out);
SearchReport.Write("search.html", result);
```

`space.Grid()` tries every combination instead. The best value of a search is a little too good, because it was picked for being the best. Train once more with `result.Best.Settings` and measure that on test data. The sample `search` does this: 98.2 % in the search, 97.7 % on the test data.

## Long runs

```csharp
TrainingOptions options = new() { CheckpointPath = "run.safetensors", CheckpointEvery = 500, KeepCheckpoints = 3, Resume = true };
```

This saves after every epoch and also after every 500 updates, and keeps the last three files. If the program is stopped, start it again: it continues in the middle of the epoch, with the same result as without the pause.

## Using the graphics chip

`Grove.Backends.OpenCl` runs the large steps of CNNs on a graphics chip. It needs nothing but the normal graphics driver. Everything inside the block uses it, training and prediction alike:

```csharp
using Grove.Backends.OpenCl;

using (Device.Use(OpenCl.Default)) {
    trainer.Fit(training, validation);
}
```

Measured on a laptop with Intel Iris Xe graphics against its own processor (i5-1135G7). Times vary by a third or so between runs. One training step in milliseconds, with AdamW:

| Network | Processor | Graphics chip |
|---|---|---|
| ResNet-18, 8 photos of 160x160 | 580 | 200 |
| U-Net on ResNet-18, 4 photos of 160x160 | 480 | 230 |
| Detector on ResNet-18, 4 photos of 224x224 | 540 | 290 |
| EfficientNet-B0, 8 photos of 160x160 | 490 | 450 |
| SmolLM2 with LoRA, 6 texts of 80 tokens | 2530 | 2100 |

Small networks such as LeNet gain nothing.

The sample `gpu` trains a small ResNet on 10,000 CIFAR-10 photos for 5 epochs: 211 s and 62.2 % on the processor, 103 s and 61.9 % on the graphics chip. Rounding differs slightly between the two, so the runs drift apart like runs with different random numbers.

- On the graphics chip: convolution, matrix products, batch normalization, max pooling, ReLU, sigmoid, SiLU, GELU and tanh, upsampling, joining and cutting, sums, basic arithmetic and the updates of the weights. Everything else, and all small tensors, stay on the CPU. Numbers are copied between the two when needed.
- Convolution with one filter per channel also runs there, but gains little: a training step of EfficientNet-B0 takes about as long as on the CPU. Other kinds of groups and packed weights run on the CPU. Batched matrix products, as in attention, do too, so transformers gain little.
- `OpenCl.IsAvailable` tells whether there is a usable chip. Fast convolution and matrix products need Intel graphics. Other chips have not been tested.
- The choice belongs to one thread. Workers of a `DataLoader` stay on the CPU.

## Reports and charts

`HtmlReport` writes one HTML file per run and keeps it up to date. Open it in a browser and watch the training: loss, scores, learning rate, gradient size per layer, confusion matrix, example answers, the most confident mistakes, all settings and all layers. It needs `using Grove.Reports;`.

```csharp
HtmlReport report = new("runs/first.html", "First try") { Classes = images.Classes, SampleInput = Tensor.Zeros(1, 3, 64, 64) };
Callbacks = [new ProgressBar(), report]

RunOverview.Write("runs", "accuracy", higherIsBetter: true);         // compares all reports in a folder: runs/overview.html
```

Before training, `LearningRateFinder` suggests a learning rate. After training, `LossLandscape` shows how the loss changes around the weights:

```csharp
RateTrial trial = LearningRateFinder.Run(model, new CrossEntropyLoss(), () => new AdamW(), training);
trial.ToChart().Save("rates.svg");                                   // trial.Suggestion is the rate to start with

Sample batch = validation.First();
LossLandscape landscape = LossLandscape.Compute(model, new CrossEntropyLoss(), batch.Input, batch.Target, new Random(1));
report.Add(trainer, landscape.ToSurface());
```

`Chart` draws lines, points, bars, histograms, heat maps and image grids from your own numbers. `chart.Save("name.svg")` writes a picture.

## Your own tables

```csharp
CsvTable[] parts = CsvTable.Load("houses.csv").Split(new Random(1), 0.8, 0.2);
TablePreparation preparation = TablePreparation.Fit(parts[0], target: "price");    // from the training rows only
Console.WriteLine(preparation);                                                    // what it decided about each column

TableModel model = new(Networks.Mlp([64, 32], preparation.OutputCount), preparation);
model.Fit(parts[0], epochs: 60, validation: parts[1]);
Console.WriteLine($"{model.ScoreName} {model.Score(parts[1]):F3}");
model.Save("houses.safetensors");

string[] prices = TableModel.Load("houses.safetensors").Predict(CsvTable.Load("new.csv"));
```

- **Gaps:** numbers and dates get the median, and an extra input tells the model where a value was missing. Texts get a category of their own. Empty fields, `NA`, `N/A`, `NaN`, `null`, `?` and `-` count as missing.
- **Dates** become days, year, month, day and weekday. December is next to January. For dates such as 03/04/2024, name the format in `TableOptions.DateFormats`.
- **Texts** with few different values become categories. Rare ones are joined, and new ones do no harm later. Columns with too many different texts are left out.
- **The target** can be a class or a number. `TableOptions` overrides every automatic choice.
- `model.ColumnWorth(parts[1], new Random(1))` tells which columns matter.
- For small tables, `BoostedTrees` are often the better first try. They take the same `preparation.Samples(table)`. The sample `table` compares both.

For tables that do not fit into memory, `new CsvFile("large.csv").ToSamples(["size", "age"], "price")` reads rows only when they are used. `TextFile` does the same for lines of text.

## Forecasts

`Forecaster` continues a series of numbers at equal distances in time, such as sales per day:

```csharp
Tensor sales = CsvTable.Load("sales.csv").ToTensor("sold");                                       // one row per day, oldest first
ForecastOptions options = new() { Steps = 14, Season = 7 };                                       // two weeks ahead, with a weekly pattern
Console.WriteLine(Forecaster.Backtest(sales, options));

Forecast next = Forecaster.Fit(sales, options).Predict(sales);                                    // next.Middle, next.Low and next.High
```

- **Always look at the backtest first.** It trains on the start of the series only, predicts what follows, and repeats this later in time. It also shows the error of simply repeating the last season. If the model is not clearly better, use that instead.
- 80 % of the real values should lie between `Low` and `High`. The backtest shows how many really do.
- Several columns are predicted together. Holidays, prices and other things that are known in advance cannot be given. Fill gaps before.
- In the sample `forecast`, with made-up sales, the mean error is 6.3 instead of 7.3 for repeating the last week, and 75 % of the values lie in the range.

## Unusual rows and groups

These models need no labels:

```csharp
Tensor scores = IsolationForest.Fit(table, new Random(1)).Score(table);                           // above 0.6 is unusual
Tensor density = GaussianMixture.Fit(table, groups: 2, new Random(1)).LogDensity(table);          // the lowest values are the most unusual
Tensor groups = Dbscan.Fit(table, radius: 0.5f);                                                  // -1 for rows that belong to no group
```

- `IsolationForest` is a good first try for many columns. `GaussianMixture` also notices values that are fine alone but do not fit together. `Dbscan` finds groups of any shape. `KMeans` needs the number of groups.
- Bring the columns to the same scale first, for example with `ColumnScaler.Standard(table).Apply(table)`.
- In the sample `unusual`, with 40 broken machines among 2040 made-up ones, the forest finds 25 of them and the mixture all 40.

## Learning by trying

An agent learns a game, a control or a simulation by trying. Describe the task as an `IEnvironment`: `Reset` starts an episode, and `Step(action)` gives the new state and a reward. `CartPole`, a pole that must be balanced, is built in.

```csharp
Module Network(int outputs) => new Sequential(new Dense(64, Activations.Tanh), new Dense(64, Activations.Tanh), new Dense(outputs));

Agent agent = Agent.TrainPpo(() => new CartPole(), Network, new PpoOptions { Steps = 100_000 });
Console.WriteLine(agent.Evaluate(new CartPole(), 50, new Random()));                               // 500 is the best possible
int action = agent.Act(state);
```

- `Agent.TrainPpo` is the first choice: steady, but it needs many steps. `Agent.TrainDqn` learns from fewer steps, because it remembers old ones, and varies more. Give it a network with ReLU.
- Always train with several seeds. With ten seeds on `CartPole`, PPO with 100,000 steps reached 500 every time. DQN with 50,000 steps reached 500 nine times and 144 once.
- Only tasks with a fixed number of actions work. The states are lists of numbers.

## Drawing new images

A diffusion model learns to remove noise. Then it starts from pure noise and removes it step by step until a new image is left:

```csharp
TimeConditioned network = new(new UNet(1, filters: 16, depth: 3, groupNorm: true));                // one color channel
Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);
Tensor loss = process.Loss(images, random);                                                        // images from -1 to 1, one update of your own loop
Tensor drawn = process.Sample([32, 1, 28, 28], sampleSteps: 50);
```

- Use `groupNorm: true`. With batch norm, the images of a batch disturb each other, because each has a different amount of noise.
- Draw with a running average of the weights, as the sample `draw` does. After 2000 updates on MNIST, 10 minutes on an i5-1135G7, most of its digits can be read, but not all.
- Use `velocity: true` for images. Without it, a third of the digits in the sample came out almost white.
- You cannot ask for a certain digit or describe an image in words.

## Your own network

```csharp
// Simple stacks need no class.
Module small = new Sequential(new Dense(64), new Relu(), new Dropout(0.2f), new Dense(3));

// Anything else is a class with a Run method. AddChild makes the weights known to training and saving.
sealed class TwoPaths : Module {
    private readonly Conv2D fine, coarse;
    private readonly Dense head;

    public TwoPaths(int classes) {
        Remember(new { classes });                    // lets ModelFile save the structure
        fine = AddChild(new Conv2D(16, 3, padding: 1));
        coarse = AddChild(new Conv2D(16, 7, padding: 3));
        head = AddChild(new Dense(classes));
    }

    protected override Tensor Run(Tensor input) {
        Tensor both = Activations.Relu(fine.Forward(input) + coarse.Forward(input));
        return head.Forward(both.Mean(-1).Mean(-1));
    }
}
```

`ModelFile` makes a model again by calling the constructors with the same settings. It needs `Remember` with all constructor parameters, or private fields with the same names. A `Lambda` and functions of your own cannot be saved.

Layers find out their input size on the first call. Call `model.Build(sample)` when the weights must exist earlier: before `Checkpoint.Load`, and before `Optimizer.SetGroup`.

## Projects

| Project | What is inside |
|---|---|
| `Core` | Tensors, automatic gradients, linear algebra, signal processing |
| `Grove.Backends.OpenCl` | Runs large operations on the graphics chip |
| `Grove.Nn` | Layers, activations, losses |
| `Grove.Optim` | Optimizers, learning rate schedules, gradient clipping |
| `Grove.Data` | Datasets, loaders, splits, augmentation for images, audio, tokens and tables |
| `Grove.Text` | Tokenizers, padding, chat formats |
| `Grove.Train` | Training loop, callbacks, LoRA and DoRA, quantization-aware training, forecasts, reinforcement learning |
| `Grove.Reports` | Charts, HTML reports, comparison of runs |
| `Grove.Metrics` | Accuracy, F1, ROC, mAP and many more |
| `Grove.IO` | Checkpoints in the safetensors format, ONNX export, `.npy` and GGUF files |
| `Grove.Models` | CNNs, U-Net, transformers, GAN, diffusion, trees, k-means and other classic models, unusual rows |
| `Grove.Generate` | Published language models, text encoders and speech recognition, text generation, beam search, speculative decoding |
| `Grove.Diagnostics` | Model summary, gradient report |

## Limits

- Made for one computer: its processor and integrated graphics. NVIDIA cards are not used in a special way, so very large networks will be slow.
- Images: JPEG, PNG and BMP. Sound: WAV and FLAC. Video is not read.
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
