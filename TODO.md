# To do

Ideas that are agreed on or worth discussing, most useful first.

## Data

- [ ] Packed cache: decode and resize images once into one large file, then read samples straight from it. Faster epochs, and datasets can be larger than memory.
- [ ] Read CSV, TSV and text files piece by piece instead of all at once.
- [ ] Decode large photos at reduced size when they are resized anyway. A 12 megapixel JPEG takes about 0.3 s and 300 MB now.
- [ ] Interlaced PNG files.

Video and rare image formats stay outside. Users read them with a tool of their choice and pass tensors through `IDataset<Sample>`.

## Seeing results

- [ ] Charts written as SVG without any package: lines (loss per epoch), bars, scatter, histogram, confusion matrix, image grid.
- [ ] Run report: one HTML file per training run with settings, metrics, charts and sample predictions. This keeps results the way a notebook does.
- [ ] Callback that rewrites the report after every epoch, so an open browser tab follows the training.
- [ ] Notebook support: look at Jupyter with a C# kernel once charts exist. Building our own notebook editor is not planned.

## Easier API

- [ ] Short form on top of `Trainer`, similar to Keras: `model.Fit(...)`, `model.Evaluate(...)`, `model.Predict(...)` with sensible defaults.
- [ ] Save the network structure together with the weights, so loading needs no code.
- [ ] Fine-tuning helper: load weights, replace the last layer, freeze the rest.

## Training

- [ ] Learning rate finder: a short run with a rising rate that suggests a starting value.
- [ ] Search over settings, such as rate, batch size and layer sizes.
- [ ] Models with several inputs or outputs in `Trainer`.
- [ ] Load published weights, such as ResNet trained on ImageNet, by mapping their names to ours.
- [ ] Checkpoints within long epochs, and keeping the last few files.
- [ ] Show output shapes of the inner parts in `model.Summary()`.

## Speed

- [ ] Reuse memory between training steps, mostly for transformers.
- [ ] Integrated GPU support.
