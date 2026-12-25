# To do

Ideas that are agreed on or worth discussing, most useful first.

## Data

- [ ] Interlaced PNG files.

Video and rare image formats stay outside. Users read them with a tool of their choice and pass tensors through `IDataset<Sample>`.

## Seeing results

- [ ] Notebook support: look at Jupyter with a C# kernel now that charts exist. Building our own notebook editor is not planned.

## Models from elsewhere

- [ ] `tokenizer.json` files of GPT-2, Llama 3 and Qwen (byte pairs) and of BERT (word pieces).

## Training

- [ ] Mixing batches and packed files for samples with named inputs.

## Speed

- [ ] Reuse memory between training steps, mostly for transformers.
- [ ] Attention and other batched matrix products on the graphics chip.
