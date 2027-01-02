# What should I use?

Start from what you have and what you want to know. Every name links to its page in the API reference, which says when to use it. Most pages also have an example.

## By task

| I have | I want | Start with | Loss | Score |
|---|---|---|---|---|
| A table | a class or a number per row | <xref:Grove.Models.BoostedTrees>, then <xref:Grove.Train.TableModel> | chosen for you | chosen for you |
| A table without answers | groups of similar rows | <xref:Grove.Models.KMeans>, <xref:Grove.Models.Dbscan> | | |
| A table without answers | unusual rows | <xref:Grove.Models.IsolationForest> | | |
| Numbers over time | what comes next | <xref:Grove.Train.Forecaster> | chosen for you | its backtest |
| Numbers over time, and known holidays or prices | what comes next | <xref:Grove.Train.Forecaster> with a [second table](tables.md#things-known-in-advance) | chosen for you | its backtest |
| Up to a few thousand photos | one class per photo | <xref:Grove.Models.Pretrained> | <xref:Grove.Nn.CrossEntropyLoss> | <xref:Grove.Metrics.Accuracy> |
| Many small images | one class per image | <xref:Grove.Models.Networks> (`Cnn`, `ResNet`) | <xref:Grove.Nn.CrossEntropyLoss> | <xref:Grove.Metrics.Accuracy> |
| Photos | several labels per photo | <xref:Grove.Models.Pretrained> | <xref:Grove.Nn.BinaryCrossEntropyLoss> | <xref:Grove.Metrics.BinaryAccuracy> |
| Photos and masks | a class for every pixel | <xref:Grove.Models.UNet> | <xref:Grove.Nn.PixelOverlapLoss> | <xref:Grove.Metrics.ConfusionMetric> (`MeanIou`) |
| Photos and boxes | where objects are | <xref:Grove.Models.Detector> | <xref:Grove.Models.DetectionLoss> | <xref:Grove.Metrics.DetectionPrecision> |
| Photos and a number per object | the shape of each object | <xref:Grove.Models.MaskDetector> | <xref:Grove.Models.MaskDetectionLoss> | <xref:Grove.Metrics.MaskPrecision> |
| Photos, but no labels | to sort them by descriptions | <xref:Grove.Models.Siglip> | | |
| A photo and a question | an answer in words | <xref:Grove.Generate.LanguageModel> with [pictures](language.md#questions-about-a-picture) | | |
| Short sounds (WAV, FLAC or MP3) | one class per sound | <xref:Grove.Models.Networks> (`AudioCnn`) with <xref:Grove.Data.LogMel> | <xref:Grove.Nn.CrossEntropyLoss> | <xref:Grove.Metrics.Accuracy> |
| Recordings of speech (WAV, FLAC or MP3) | the text | <xref:Grove.Generate.SpeechToText> | | <xref:Grove.Metrics.SpeechMetrics> |
| Texts | to search by meaning | <xref:Grove.Generate.TextEncoder> with a <xref:Grove.Search.VectorIndex> | | <xref:Grove.Metrics.SearchMetrics> |
| Texts | to search for names, numbers and other exact words | <xref:Grove.Search.WordIndex>, which needs no model | | <xref:Grove.Metrics.SearchMetrics> |
| A question and a few texts | the best order of the texts | <xref:Grove.Generate.TextScorer> | | |
| A network from another program | to run or train it | <xref:Grove.IO.Onnx> (`Load`) | | |
| A small ONNX file with 8 or 4 bits | to run it | <xref:Grove.IO.Onnx> (`Load`), see [what works](other-programs.md#using-networks-from-other-programs) | | |
| Texts | one class per text | <xref:Grove.Models.TextClassifier> | <xref:Grove.Nn.CrossEntropyLoss> | <xref:Grove.Metrics.Accuracy> |
| A question | an answer in words | <xref:Grove.Generate.LanguageModel> | | |
| A GGUF file, as for llama.cpp | an answer in words | <xref:Grove.Generate.LanguageModel> (`LoadGguf`), see [which models](language.md#published-language-models) | | |
| Texts longer than a language model was made for | an answer in words | <xref:Grove.Generate.LanguageModel> with a [recipe for long texts](language.md#long-texts), such as <xref:Grove.Nn.YarnScaling> | | |
| A game or simulation | good decisions | <xref:Grove.Train.Agent> | | its rewards |
| A machine or simulation | amounts, such as how far to steer | <xref:Grove.Train.ContinuousAgent> | | its rewards |
| Images | new images like them, also of a wanted class | <xref:Grove.Models.Diffusion> | its own | your eyes |

## The loss

It depends only on the kind of answer:

- **Exactly one of several classes:** <xref:Grove.Nn.CrossEntropyLoss>
- **Yes or no, or several labels at once:** <xref:Grove.Nn.BinaryCrossEntropyLoss>
- **A number:** <xref:Grove.Nn.HuberLoss>, or <xref:Grove.Nn.MseLoss> if the data has no outliers
- **A range or a safe limit:** <xref:Grove.Nn.QuantileLoss>
- **A count:** <xref:Grove.Nn.PoissonLoss>

Networks end with raw scores. Do not put a softmax or sigmoid at the end, because these losses apply it themselves.

## The optimizer

Take <xref:Grove.Optim.AdamW>. Use a rate of 0.001 for a new network and about 0.0001 or less for a pretrained one, with <xref:Grove.Optim.Schedulers> `WarmupCosine`. If you are unsure about the rate, <xref:Grove.Train.LearningRateFinder> suggests one. Other optimizers rarely make the difference.

## The score

- If one class is much more frequent than the others, accuracy misleads. Look at `MacroF1` of <xref:Grove.Metrics.ConfusionMetric> too.
- For numbers, <xref:Grove.Metrics.MeanAbsoluteError> is the easiest to explain: it has the unit of the target.
- Decide on data that the model never saw. <xref:Grove.Data.DatasetSplit> makes the parts.

## When it does not work

| What you see | What usually helps |
|---|---|
| The loss does not fall | Another rate (<xref:Grove.Train.LearningRateFinder>), and a look at <xref:Grove.Diagnostics.GradientReport> |
| The loss jumps or becomes NaN | A lower rate, and `ClipNorm = 1` in <xref:Grove.Train.TrainingOptions> |
| Good on training data, bad on new data | More data, augmentation (<xref:Grove.Data.Compose>), <xref:Grove.Nn.Dropout>, <xref:Grove.Train.EarlyStopping> |
| Bad on both | A larger network, more epochs, or better inputs |
| A rare class is never found | <xref:Grove.Data.WeightedSampler>, or `classWeights` in <xref:Grove.Nn.CrossEntropyLoss> |
| Shapes do not fit | <xref:Grove.Diagnostics.ModelSummary> shows the shape after every layer |
| Right for the wrong reason, such as the background of a photo | <xref:Grove.Diagnostics.Heatmaps> shows where a vision model looks |
| Training is too slow | <xref:Grove.Core.OperationReport> shows what takes the time. Then: a Release build, `workers` in <xref:Grove.Data.DataLoader>, and for CNNs and transformers the [graphics chip](graphics-chip.md) |
| The model is too large | <xref:Grove.Nn.Compression> |
