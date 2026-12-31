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
