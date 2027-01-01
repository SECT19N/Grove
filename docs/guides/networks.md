# Building networks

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

## Experts

`MixtureOfExperts` holds many small networks, and a learned router picks a few of them for each token. Only those run, so the layer can have many weights and still be fast:

```csharp
MixtureOfExperts layer = new(expertCount: 4, topCount: 2, () => new Sequential(new Dense(128), new Gelu(), new Dense(64)));
Tensor? balance = layer.AuxiliaryLoss;       // after a run: add a little of it to the loss, or few experts do all the work
```

A whole language model can have them in every layer:

```csharp
TransformerOptions options = new() { Details = new LayerDetails { Experts = new LayerExperts(Count: 8, PerToken: 2) } };
Gpt model = new(vocabularySize: 1000, options, modern: true);
```

- With the sizes of OLMoE (64 experts, 8 for each token), one layer with `Int8` weights took 83 ms for one token instead of 676 ms with all experts, on an i5-1135G7. With 64 tokens at once it is only 1.2 to 1.6 times as fast, because together they need nearly all experts.
- An expert that no token chose has no gradient after a step, and optimizers leave it alone.
- An ONNX file holds the same steps for every input, so there all experts run.

## Attention over long texts

A transformer with rotary positions can treat longer texts in another way than short ones. These blocks can be combined freely:

```csharp
TransformerOptions options = new() {
    Layers = 2, MaxLength = 8192, RotaryScaling = new YarnScaling(4) { OriginalLength = 2048 },     // stretches the positions of all layers
    LayerAttentions = [
        new LayerAttention(Window: 512, RotaryBase: 10000),                                         // sees only near tokens. With a base of its own, it does not stretch
        new LayerAttention()                                                                        // sees everything, stretched
    ],
    Details = new LayerDetails { QueryGrowth = new QueryGrowth(0.1f, Every: 2048) }                 // later tokens get larger queries
};
Gpt model = new(vocabularySize: 1000, options, modern: true);
```

- `LayerAttention.RotaryScaling` gives a single layer a recipe of its own.
- `MultiHeadAttention` takes the same blocks, for networks that you build yourself.
- All recipes, and how to write one, are in the guide on [language models](language.md#long-texts).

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

- If a loss or a score needs several outputs at once, derive from `NamedLoss` or `NamedMetric`. They get all outputs and targets by name.
- `MultiTensorDataset` makes such a dataset from tensors. The short form works too: `new HouseModel().Fit(data, loss)`.
- To prepare each input in its own way, chain with `Then`: `new Resize(64, 64).OnInput("photo").Then(scale.OnInput("row"))`.
- `PackedDataset` keeps the names. With `compact: true` it shrinks only the images, and table rows stay exact.
- `MixUp` and `CutMix` also blend the table row and the numbers to predict: `new CutMix(4) { Image = "photo" }`. The number is the count of classes of the first target. Further targets with classes go into `OtherClasses`. Use `SoftCrossEntropyLoss` with them.
- `HtmlReport` shows a confusion matrix for each output that has a `ConfusionMetric`, and `OutputClasses` names the classes.

The sample `order` shows a complete run on made-up orders: digits are read with 99.2%, and the total price is off by 0.67 on average (8.1 without the table row). Mixing made this task worse (1.84), because a price is a product and cannot be blended well.
