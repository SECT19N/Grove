# Using the graphics chip

`Grove.Backends.OpenCl` runs the large steps of CNNs and transformers on a graphics chip. It needs nothing but the normal graphics driver. Everything inside the block uses it, training and prediction alike:

```csharp
using Grove.Backends.OpenCl;

using (Device.Use(OpenCl.Default)) {
    trainer.Fit(training, validation);
}
```

Measured on a laptop with Intel Iris Xe graphics against its own processor (i5-1135G7). Times vary by a tenth to a quarter between runs. One training step in milliseconds, with AdamW except for the U-Nets, which only calculate the gradients:

| Network | Processor | Graphics chip |
|---|---|---|
| ResNet-18, 8 photos of 160x160 | 480 | 170 |
| EfficientNet-B0, 8 photos of 160x160 | 430 | 340 |
| U-Net with batch norm, 2 images of 128x128 | 280 | 140 |
| U-Net with group norm, 2 images of 128x128 | 290 | 150 |
| SmolLM2 with LoRA, 6 texts of 80 tokens | 1870 | 1050 |
| The same with `Int8` weights | 2600 | 1020 |
| The same with `Nf4` weights | 2120 | 1280 |

Small networks such as LeNet gain nothing.

Predictions, in milliseconds:

| Network | Processor | Graphics chip |
|---|---|---|
| ModernBERT (modernbert-embed-base), 8 texts | 1310 | 510 |
| all-mpnet-base-v2 | 1040 | 450 |
| all-MiniLM-L6-v2 | 250 | 90 |
| Whisper tiny, one window | 430 | 210 |
| SmolLM2 writes 40 tokens | 1370 | 1410 |
| The same with `Int8` weights | more than 6000 | 3990 |

- **Writing text gains nothing.** One token is too little work for the chip, so only the prompt is read there, and the processor writes the tokens. Packed models write on the chip.
- The times with packed weights are from a processor without AVX-VNNI. It has to unpack the weights for every product. With these instructions the processor is much faster, and the chip may gain nothing. Measure both.

Comparing one question with 100,000 stored vectors gains nothing.

The sample `gpu` trains a small ResNet on 10,000 CIFAR-10 photos for 5 epochs: 211 s and 62.2 % on the processor, 103 s and 61.9 % on the graphics chip. Rounding differs slightly between the two, so the runs drift apart like runs with different random numbers.

- These run on the graphics chip:
  - convolution, also in groups and with one filter per channel
  - matrix products, also with a batch as in attention, and with weights packed as `Int8`, `Int4` or `Nf4`
  - batch, layer, group, instance and RMS norm, softmax, and max pooling
  - all activation functions, roots, powers, logarithms, sine, cosine and the other curves, arithmetic, comparing, rounding and `Where`
  - swapping dimensions, joining, cutting, picking rows and elements, sums, and the largest and smallest values
  - the weight updates of `Sgd`, `Adam`, `AdamW`, `Adagrad`, `RmsProp` and `Lion`, as one step each. Other optimizers are put together from the operations above, as far as they can be
- These stay on the CPU: sorting, running sums (`CumSum`), random numbers, convolutions whose stride or dilation differs between height and width, convolutions with very wide filters, and 4-bit weights that are stored with the outputs last. Small tensors stay there too, unless their numbers are already on the chip. Numbers are copied between the two when needed.
- Packed weights that the chip has used take memory twice, once for each side.
- `OpenCl.IsAvailable` tells whether there is a usable chip. Fast convolution and matrix products need Intel graphics. On cards from AMD and NVIDIA these steps stay on the CPU, and such cards have not been tested. The plans are in the issues [#26](https://github.com/SECT19N/Grove/issues/26) and [#40](https://github.com/SECT19N/Grove/issues/40).
- The choice belongs to one thread. Workers of a `DataLoader` stay on the CPU.

## What ran where

`OperationReport` shows which operations ran on the chip, which on the processor and why, and what was copied:

```csharp
using (Device.Use(OpenCl.Default)) {
    trainer.Fit(training);                                          // the first run also compiles the kernels
    Console.WriteLine(OperationReport.Of(() => trainer.Fit(training)));
}
```

A part of the report of one training step of ResNet-18 with 8 photos of 160x160:

```text
Total 183 ms: processor calculating 2.1, starting the chip 16.3, waiting for the chip 162, copying 0.1, everything else 2.2
Intel(R) Iris(R) Xe Graphics was busy for 126 ms (69 %)

Operation                      Chip runs    ms  Processor runs   ms  Waiting ms  MB to chip  MB back  Why on the processor
Outside of operations                  -   0.0               -  0.0         162           -      0.0
Conv (gradient)                       39  70.2               -  0.2         0.0           -        -
Conv                                  20  32.2               -  0.6         0.0           -        -
AdamStep                              62   6.2               -  0.1         0.0           -        -
BatchNormalization (gradient)         40   5.9               -  0.1         0.0           -        -
BatchNormalization                    20   4.8               -  0.1         0.0           -        -
Clip                                  17   0.9               1  0.0         0.0           -        -  too small
```

- The times in the first line add up to the total. The chip works while the processor goes on, so its own time stands apart from them. **If the chip is busy most of the time, only faster kernels help. If it is not, look for operations on the processor and for copies.**
- "Waiting" stands at the operation that needed a result, not at the one that took long. Here that is the program itself, which reads the loss at the end of the step. Everything else was only started until then.
- Why the processor did something: there is **no kernel** for it, it is **too small** to be worth it, or its **numbers are not on the chip** and copying them would cost more than it saves.
- A second table lists the time per kernel. One operation may need several.
- "MB created", left out of the table above, is the size of the new arrays in the memory of the processor.
- `MultiplyRows` is the matrix product of a dense layer, `MatMul` any other. `Clip` is what ReLU uses.
- Without a chip, the report has the runs and times of the processor alone.
- Without a report, nothing is measured. Each operation only checks for one, which takes a few nanoseconds.
