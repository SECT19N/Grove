# To do

Ideas that are agreed on or worth discussing, most useful first.

## Data

- [ ] Interlaced PNG files.

Video and rare image formats stay outside. Users read them with a tool of their choice and pass tensors through `IDataset<Sample>`.

## Seeing results

- [ ] Notebook support: look at Jupyter with a C# kernel now that charts exist. Building our own notebook editor is not planned.

## Models from elsewhere

- [ ] Run SigLIP 2 with its published weights (1.5 GB download) and check that the right text wins for several photos.
- [ ] `tokenizer.json` files of GPT-2, Llama 3 and Qwen (byte pairs) and of BERT (word pieces).

## Easier API

- [ ] Short form on top of `Trainer`, similar to Keras: `model.Fit(...)`, `model.Evaluate(...)`, `model.Predict(...)` with sensible defaults.
- [ ] Save the network structure together with the weights, so loading needs no code.

## Training

- [ ] Mixing batches and packed files for samples with named inputs.

## Speed

- [ ] Reuse memory between training steps, mostly for transformers.
- [ ] Attention and other batched matrix products on the graphics chip.
