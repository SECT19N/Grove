# Using the graphics chip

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

Predictions gain too, also those of transformers. Measured on the same laptop in one short run, in milliseconds:

| Network | Processor | Graphics chip |
|---|---|---|
| ModernBERT (modernbert-embed-base), 8 texts | 1500 | 820 |
| all-mpnet-base-v2 | 960 | 610 |
| all-MiniLM-L6-v2 | 170 | 125 |
| U-Net, 2 images of 128x128 | 80 | 36 |
| VisionTransformer | 49 | 37 |
| AudioCnn | 24 | 12 |
| Whisper tiny, one window | 600 | 430 |

Comparing one question with 100,000 stored vectors gains nothing.

The sample `gpu` trains a small ResNet on 10,000 CIFAR-10 photos for 5 epochs: 211 s and 62.2 % on the processor, 103 s and 61.9 % on the graphics chip. Rounding differs slightly between the two, so the runs drift apart like runs with different random numbers.

- On the graphics chip: convolution, matrix products, batch normalization, max pooling, ReLU, sigmoid, SiLU, GELU and tanh, upsampling, joining and cutting, sums, basic arithmetic and the updates of the weights. Everything else, and all small tensors, stay on the CPU. Numbers are copied between the two when needed.
- Convolution with one filter per channel also runs there, but gains little: a training step of EfficientNet-B0 takes about as long as on the CPU. Other kinds of groups and packed weights run on the CPU. Batched matrix products, as in attention, do too, so training a transformer gains little.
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
Total 180 ms: processor calculating 4.4, starting the chip 10.8, waiting for the chip 164, copying 0.5, everything else 0.6
Intel(R) Iris(R) Xe Graphics was busy for 145 ms (81 %)

Operation                      Chip runs    ms  Processor runs   ms  Waiting ms  MB to chip  MB back  Why on the processor
BatchNormalization (gradient)         40  16.1               -  0.4        97.1         0.1      0.3
BatchNormalization                    20  14.6               -  0.7        57.5         0.1      0.3
Conv (gradient)                       39  70.8               -  0.1         0.0           -        -
Conv                                  20  33.1               -  0.1         0.1         2.5        -
Clip                                  17   1.0               1  0.0         0.0           -        -  too small
```

- The times in the first line add up to the total. The chip works while the processor goes on, so its own time stands apart from them. **If the chip is busy most of the time, only faster kernels help. If it is not, look for operations on the processor and for copies.**
- "Waiting" stands at the operation that needed a result, not at the one that took long. Here batch normalization reads a few sums back, and until they are there, the convolutions before it have to finish.
- Why the processor did something: there is **no kernel** for it, it is **too small** to be worth it, or its **numbers are not on the chip** and copying them would cost more than it saves.
- A second table lists the time per kernel. One operation may need several.
- `MultiplyRows` is the matrix product of a dense layer, `MatMul` any other. `Clip` is what ReLU uses.
- Without a chip, the report has the runs and times of the processor alone.
- Without a report, nothing is measured. Each operation only checks for one, which takes a few nanoseconds.
