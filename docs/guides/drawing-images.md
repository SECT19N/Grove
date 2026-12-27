# Drawing new images

A diffusion model learns to remove noise. Then it starts from pure noise and removes it step by step until a new image is left:

```csharp
TimeConditioned network = new(new UNet(1, filters: 16, depth: 3, groupNorm: true));                // one color channel
Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);
Tensor loss = process.Loss(images, random);                                                        // images from -1 to 1, one update of your own loop
Tensor drawn = process.Sample([32, 1, 28, 28], sampleSteps: 50);
```

- Use `groupNorm: true`. With batch norm, the images of a batch disturb each other, because each has a different amount of noise.
- Draw with a running average of the weights, as the sample `draw` does. After 2000 updates on MNIST, 10 minutes on an i5-1135G7, most of its digits can be read, but not all.
- Use `velocity: true` for images. Without it, a third of the digits in the sample came out almost white.
- You cannot ask for a certain digit or describe an image in words.
