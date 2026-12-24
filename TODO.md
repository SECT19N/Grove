# To do

Ideas that are agreed on or worth discussing, most useful first.

## Data

- [ ] Interlaced PNG files.

Video and rare image formats stay outside. Users read them with a tool of their choice and pass tensors through `IDataset<Sample>`.

## Seeing results

- [ ] Notebook support: look at Jupyter with a C# kernel now that charts exist. Building our own notebook editor is not planned.

## Easier API

- [ ] Short form on top of `Trainer`, similar to Keras: `model.Fit(...)`, `model.Evaluate(...)`, `model.Predict(...)` with sensible defaults.
- [ ] Save the network structure together with the weights, so loading needs no code.

## Training

- [ ] Search over settings, such as rate, batch size and layer sizes.
- [ ] Models with several inputs or outputs in `Trainer`.
- [ ] Checkpoints within long epochs, and keeping the last few files.

## Speed

- [ ] Reuse memory between training steps, mostly for transformers.
- [ ] Attention and other batched matrix products on the graphics chip.
