using Grove.Core;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Models;

/// <summary>Two networks that compete: the generator makes samples from random codes, and the discriminator tells them from real ones.</summary>
/// <remarks>Makes sharp samples very quickly, but training easily gets out of balance. <see cref="Diffusion"/> is easier to train. More in the <see href="https://sect19n.github.io/Grove/guides/drawing-images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Gan" /></example>
public sealed class Gan : Module {
    private readonly int codeSize;

    /// <summary>Creates the pair.</summary>
    /// <param name="generator">Turns codes [batch, codeSize] into samples.</param>
    /// <param name="discriminator">Turns samples into one score each. Above 0 means real.</param>
    /// <param name="codeSize">Numbers per code.</param>
    public Gan(Module generator, Module discriminator, int codeSize) {
        Generator = AddChild(generator, "generator");
        Discriminator = AddChild(discriminator, "discriminator");
        this.codeSize = codeSize;
    }

    /// <summary>Makes samples.</summary>
    public Module Generator { get; }

    /// <summary>Scores samples.</summary>
    public Module Discriminator { get; }

    /// <summary>Turns codes into samples.</summary>
    /// <param name="input">Codes, [batch, codeSize].</param>
    /// <returns>Samples.</returns>
    protected override Tensor Run(Tensor input) => Generator.Forward(input);

    /// <summary>Makes new samples from random codes.</summary>
    /// <param name="count">Number of samples.</param>
    /// <returns>The samples.</returns>
    public Tensor Sample(int count) => Generator.Forward(Tensor.Randn(count, codeSize));

    /// <summary>Trains both networks once.</summary>
    /// <param name="real">A batch of real samples.</param>
    /// <param name="generatorOptimizer">Optimizer for the generator. Each network needs its own.</param>
    /// <param name="discriminatorOptimizer">Optimizer for the discriminator.</param>
    /// <returns>Both losses.</returns>
    public (float GeneratorLoss, float DiscriminatorLoss) TrainStep(Tensor real, Optimizer generatorOptimizer, Optimizer discriminatorOptimizer) {
        Tensor fake = Sample(real.Size(0));
        Tensor discriminatorLoss = Losses.DLoss(Discriminator.Forward(real), Discriminator.Forward(fake.Detach()));
        ZeroGrad();
        discriminatorLoss.Backward();
        discriminatorOptimizer.Step(Discriminator.Parameters());
        Tensor generatorLoss = Losses.GLoss(Discriminator.Forward(fake));
        ZeroGrad();
        generatorLoss.Backward();
        generatorOptimizer.Step(Generator.Parameters());
        ZeroGrad();
        return (generatorLoss.Item(), discriminatorLoss.Item());
    }
}

/// <summary>Gives a network the noise level as extra channels, so any network that maps samples to samples can be used for diffusion.</summary>
public sealed class TimeConditioned : Module {
    private readonly Module body;
    private readonly int timeFeatures;

    /// <summary>Creates the wrapper.</summary>
    /// <param name="body">Network whose input has <paramref name="timeFeatures"/> more channels than its output.</param>
    /// <param name="timeFeatures">Channels that describe the time. An even number.</param>
    public TimeConditioned(Module body, int timeFeatures = 16) {
        this.body = AddChild(body, "body");
        this.timeFeatures = timeFeatures;
    }

    /// <summary>Runs at time 0, for building the layers.</summary>
    /// <param name="input">Samples shaped [batch, channels, ...].</param>
    /// <returns>A tensor shaped like the input.</returns>
    protected override Tensor Run(Tensor input) => Run(input, Tensor.Zeros(input.Size(0)));

    /// <summary>Predicts the noise in samples.</summary>
    /// <param name="input">Samples shaped [batch, channels, ...].</param>
    /// <param name="timesteps">Noise step of each sample, [batch].</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor timesteps) => Observe(input, () => Run(input, timesteps));

    private Tensor Run(Tensor input, Tensor timesteps) {
        int batch = input.Size(0);
        float[] steps = timesteps.ToArray(), waves = new float[batch * timeFeatures];
        for (int row = 0; row < batch; row++) {
            for (int pair = 0; pair < timeFeatures / 2; pair++) {
                double angle = steps[row] / Math.Pow(10000, 2.0 * pair / timeFeatures);
                waves[row * timeFeatures + 2 * pair] = (float) Math.Sin(angle);
                waves[row * timeFeatures + 2 * pair + 1] = (float) Math.Cos(angle);
            }
        }
        int[] ones = [batch, timeFeatures, .. Enumerable.Repeat(1, input.Rank - 2)], full = [batch, timeFeatures, .. input.Shape[2..]];
        return body.Forward(Tensor.Cat(1, input, Tensor.FromArray(waves, batch, timeFeatures).Reshape(ones) + Tensor.Zeros(full)));
    }
}

/// <summary>Diffusion model: it learns to remove noise, and makes new samples by starting from pure noise.</summary>
/// <remarks>The first choice for making new images. Drawing takes many steps, so it is slower than a <see cref="Gan"/>. More in the <see href="https://sect19n.github.io/Grove/guides/drawing-images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Diffusion" /></example>
public sealed class Diffusion {
    private readonly Func<Tensor, Tensor, Tensor> model;
    private readonly double[] alphaBar;
    private readonly bool velocity;

    /// <summary>Creates the process.</summary>
    /// <param name="model">Predicts the noise from noisy samples and their timesteps, such as <see cref="TimeConditioned.Forward(Tensor, Tensor)"/>.</param>
    /// <param name="steps">Number of noise steps.</param>
    /// <param name="cosine">Use the cosine schedule, which suits small images, instead of the linear one of the DDPM paper.</param>
    /// <param name="velocity">The model predicts a mix of noise and image (v-prediction) instead of the noise. Steadier for images with few steps: in almost pure noise, a small error in the noise is a large one in the image.</param>
    public Diffusion(Func<Tensor, Tensor, Tensor> model, int steps = 1000, bool cosine = false, bool velocity = false) {
        if (steps < 2) {
            throw new ArgumentOutOfRangeException(nameof(steps), "Diffusion needs at least 2 steps.");
        }
        this.model = model;
        this.velocity = velocity;
        alphaBar = new double[steps];
        double kept = 1;
        for (int step = 0; step < steps; step++) {
            // The linear schedule was made for 1000 steps. Fewer steps need more noise each.
            double beta = cosine ? 1 - CosineCurve(step + 1) / CosineCurve(step) : (1e-4 + (0.02 - 1e-4) * step / (steps - 1)) * 1000 / steps;
            kept *= 1 - Math.Clamp(beta, 0, 0.999);
            alphaBar[step] = kept;
        }

        double CosineCurve(int step) => Math.Pow(Math.Cos(((double) step / steps + 0.008) / 1.008 * Math.PI / 2), 2);
    }

    /// <summary>Number of noise steps.</summary>
    public int Steps => alphaBar.Length;

    /// <summary>Share of the signal that is left after each step.</summary>
    public IReadOnlyList<double> AlphaBar => alphaBar;

    /// <summary>Loss for one batch, at a random noise level per sample.</summary>
    /// <param name="clean">Real samples, best scaled to about -1 to 1.</param>
    /// <param name="random">Random number source for the noise levels.</param>
    /// <returns>Error of the predicted noise.</returns>
    public Tensor Loss(Tensor clean, Random random) {
        int[] steps = [.. Enumerable.Range(0, clean.Size(0)).Select(_ => random.Next(Steps))];
        int[] shape = [steps.Length, .. Enumerable.Repeat(1, clean.Rank - 1)];
        Tensor kept = Tensor.FromArray(Array.ConvertAll(steps, step => (float) alphaBar[step]), shape), times = Tensor.FromArray(Array.ConvertAll(steps, step => (float) step), steps.Length);
        if (!velocity) {
            return Losses.DiffusionLoss(clean, kept, times, model);
        }
        Tensor noise = Tensor.Randn(clean.Shape), image = kept.Sqrt(), rest = (1f - kept).Sqrt();
        return Losses.Mse(model(image * clean + rest * noise, times), image * noise - rest * clean);
    }

    /// <summary>Makes new samples.</summary>
    /// <param name="shape">Shape of the result, [batch, channels, ...].</param>
    /// <param name="sampleSteps">Steps to take, or null for all. Fewer are faster.</param>
    /// <param name="noise">0 is DDIM, where the starting noise decides everything and few steps are enough. 1 is DDPM, which adds new noise at every step.</param>
    /// <param name="clip">Keep the guessed samples between -1 and 1 while working. Turn it off for data outside that range.</param>
    /// <returns>The samples.</returns>
    public Tensor Sample(int[] shape, int? sampleSteps = null, double noise = 0, bool clip = true) {
        int count = Math.Clamp(sampleSteps ?? Steps, 1, Steps);
        using IDisposable pause = Autograd.NoGrad();
        Tensor current = Tensor.Randn(shape);
        for (int i = count - 1; i >= 0; i--) {
            int step = StepAt(i);
            double now = alphaBar[step], next = i is 0 ? 1 : alphaBar[StepAt(i - 1)];
            Tensor predicted = model(current, Tensor.Full(step, shape[0]));
            float image = (float) Math.Sqrt(now), rest = (float) Math.Sqrt(1 - now);
            Tensor clean = velocity ? image * current - rest * predicted : (current - rest * predicted) / image;
            if (velocity) {
                predicted = rest * current + image * predicted;                  // the noise
            }
            if (clip) {
                clean = clean.Clamp(-1, 1);
                predicted = (current - image * clean) / rest;
            }
            double spread = noise * Math.Sqrt((1 - next) / (1 - now) * (1 - now / next));
            current = (float) Math.Sqrt(next) * clean + (float) Math.Sqrt(Math.Max(0, 1 - next - spread * spread)) * predicted;
            if (spread > 0) {
                current += (float) spread * Tensor.Randn(shape);
            }
        }
        return current;

        int StepAt(int i) => count is 1 ? Steps - 1 : (int) Math.Round((double) i * (Steps - 1) / (count - 1));
    }
}
