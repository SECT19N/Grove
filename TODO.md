# To do

Ideas that are agreed on or worth discussing, most useful first.

## Data

Video and rare image formats stay outside. Users read them with a tool of their choice and pass tensors through `IDataset<Sample>`.

- [ ] MP3 sounds, which most people have.
- [ ] Things that are known in advance as inputs of `Forecaster`, such as holidays and prices.

## Seeing results

- [ ] Notebook support: look at Jupyter with a C# kernel now that charts exist. Building our own notebook editor is not planned.

## Models from elsewhere

- [ ] Other ways to stretch rotary positions, such as `yarn`. The way of Llama 3.1 is only checked against a second calculation, because its models need a licence click.
- [ ] Whisper: times for the words, larger models, and other languages than English, which were never tested.
- [ ] Text encoders of other types than `bert`, such as RoBERTa and MPNet.
- [ ] Reading ONNX files. Writing them works.

## Models

- [ ] Diffusion that draws what is asked for, starting with a class.
- [ ] Actions that are numbers, such as a steering angle, for `Agent`.
- [ ] Telling apart objects of the same class that touch each other (instance segmentation).

## Speed

- [ ] NVIDIA cards.

- [ ] Reuse memory between training steps of transformers. Collecting garbage takes 10 to 20 % of a SmolLM2 step, and next to nothing for CNNs. Settings of the garbage collector did not help.
- [ ] A faster kernel on the graphics chip for one filter per channel.
- [ ] Transformers on the graphics chip. Tried on an Iris Xe: with batched matrix products, softmax, swapped dimensions and the gradients of slices on the chip, a LoRA step of SmolLM2 took 2.0 instead of 2.1 s with 6 texts of 80 tokens, and the same 3.4 to 3.6 s with one text of 512, so it was left out. The matrix products of the dense layers and of the output layer take most of the time. What may help: the softmax over the vocabulary on the chip, and the small sums of the norms, for which the CPU waits.
