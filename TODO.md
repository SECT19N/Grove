# To do

Ideas that are agreed on or worth discussing, most useful first.

## Data

- [ ] Interlaced PNG files.

Video and rare image formats stay outside. Users read them with a tool of their choice and pass tensors through `IDataset<Sample>`.

## Seeing results

- [ ] Notebook support: look at Jupyter with a C# kernel now that charts exist. Building our own notebook editor is not planned.

## Models from elsewhere

- [ ] Stretched rotary positions (`rope_scaling`), which Llama 3.1 and later need.

## Speed

- [ ] Reuse memory between training steps of transformers. Collecting garbage takes 10 to 20 % of a SmolLM2 step, and next to nothing for CNNs. Settings of the garbage collector did not help.
- [ ] A faster kernel on the graphics chip for one filter per channel.
- [ ] Attention and other batched matrix products on the graphics chip.
