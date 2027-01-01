# Drawing new images

A diffusion model learns to remove noise. Then it starts from pure noise and removes it step by step until a new image is left:

```csharp
TimeConditioned network = new(new UNet(1, filters: 16, depth: 3, groupNorm: true));                // one color channel
Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);
Tensor loss = process.Loss(images, random);                                                        // images from -1 to 1, one update of your own loop
Tensor drawn = process.Sample([32, 1, 28, 28], sampleSteps: 50);
```

- Use `groupNorm: true`. With batch norm, the images of a batch disturb each other, because each has a different amount of noise.
- Draw with a running average of the weights, as the sample `draw` does. It trains with 2000 updates on MNIST, which took 6 to 7 minutes on an i5-1135G7.
- Use `velocity: true` for images. Without it, a third of the digits in the sample came out almost white.
- You cannot describe an image in words yet. Asking for a class works, as the next part shows.

## Asking for something

Wrap the network in a `ClassConditioned`, and give the classes to the loss as a wish:

```csharp
ClassConditioned network = new(new TimeConditioned(new UNet(1, filters: 16, depth: 3, groupNorm: true)), classCount: 10);
Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);
Tensor loss = process.Loss(images, random, wish: labels);                                          // one class per image, [batch]
Tensor sevens = process.Sample([32, 1, 28, 28], sampleSteps: 50, wish: Tensor.Full(7, 32), strength: 2);
```

In a tenth of the images, the training leaves the wish out. So the network can draw with and without one, and `strength` enlarges the difference between the two (classifier-free guidance). The sample `draw` lets a `LeNet`, which reads 99.0% of the real test digits, read 300 drawings for each strength:

| Strength | Wanted digit | Variety | Time |
|---|---|---|---|
| 0, no wish | 10% | 0.221 | 26 s |
| 1, only the wish | 75% | 0.205 | 13 s |
| 2 | 93% | 0.191 | 26 s |
| 3 | 95% | 0.183 | 26 s |
| 5 | 95% | 0.176 | 26 s |

Variety says how much the drawings of one digit differ from each other. Real digits have 0.221. More strength makes the wish clearer, but the drawings more alike, so 2 or 3 is a good start. Everything except 1 takes twice the time, because the network runs twice.

The training took about a tenth longer than without classes.

A wish does not have to be a class. `Diffusion` takes any function with noisy samples, time steps and a tensor with one row per sample. With `noWish`, you say what stands for nothing.

## Changing an image

`Redraw` starts from an image instead of pure noise:

```csharp
Tensor similar = process.Redraw(images, change: 0.5, sampleSteps: 50);                             // coarse shapes stay, details are new
Tensor mask = Tensor.Cat(2, Tensor.Zeros(1, 1, 14, 28), Tensor.Ones(1, 1, 14, 28));                // 1 where something new is drawn
Tensor completed = process.Redraw(images, change: 1, mask: mask, sampleSteps: 50, wish: labels, strength: 2);
```

With a mask, the rest of the image stays exactly the same. The sample `draw` gives real digits a new lower half in this way.
