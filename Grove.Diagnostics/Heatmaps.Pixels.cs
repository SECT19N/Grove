using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

// Methods that look at single pixels.
public static partial class Heatmaps {
    /// <summary>Takes the mean slope of the score over several copies of the image with noise (SmoothGrad). The map has fewer scattered dots than that of a single image. It needs one run and one backward pass per copy.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="copies">Number of copies.</param>
    /// <param name="noise">Strength of the noise, as a share of the distance between the darkest and the brightest value.</param>
    /// <param name="random">Chooses the noise, or null for the same noise every time.</param>
    /// <returns>The map. It shows how strongly the score reacts to a pixel, no matter in which direction, so it has no numbers below zero.</returns>
    public static Heatmap SmoothGrad(Module model, Tensor image, int? classId = null, int copies = 25, float noise = 0.15f, Random? random = null)
        => ForClass(model, classId, score => SmoothGrad(model, image, score, copies, noise, random));

    /// <summary>Takes the mean slope of any score over several copies of the image with noise (SmoothGrad).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="copies">Number of copies.</param>
    /// <param name="noise">Strength of the noise, as a share of the distance between the darkest and the brightest value.</param>
    /// <param name="random">Chooses the noise, or null for the same noise every time.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap SmoothGrad(Module model, Tensor image, Func<Tensor, Tensor> score, int copies = 25, float noise = 0.15f, Random? random = null) {
        ArgumentOutOfRangeException.ThrowIfLessThan(copies, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(noise);
        CheckRecording();
        image = OneImage(image);
        random ??= new Random(0);
        return Evaluate(model, () => {
            float real = Measure(score, image);
            float[] pixels = image.ToArray();
            float width = noise * (pixels.Max() - pixels.Min());
            Tensor total = Tensor.Zeros(image.Shape);
            for (int copy = 0; copy < copies; copy++) {
                Tensor point = Tensor.FromArray(Array.ConvertAll(pixels, value => value + width * Normal(random)), image.Shape).TrackGradient();
                total = total + One(score(point)).GradientsOf(point)[0];
            }
            return new Heatmap((total / copies).Abs().Sum(1).Squeeze(0), real);
        });
    }

    /// <summary>Joins the dots of integrated gradients to regions that follow the edges in the image (XRAI). It needs twice as many runs as <c>IntegratedGradients</c>, because it starts from black and from white.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image with values from 0 to 1, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="steps">Points on each of the two ways.</param>
    /// <returns>The map. Each region has the mean of its pixels.</returns>
    public static Heatmap Xrai(Module model, Tensor image, int? classId = null, int steps = 16) => ForClass(model, classId, score => Xrai(model, image, score, steps));

    /// <summary>Joins the dots of integrated gradients of any score to regions (XRAI).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image with values from 0 to 1, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="steps">Points on each of the two ways.</param>
    /// <returns>The map. Each region has the mean of its pixels.</returns>
    public static Heatmap Xrai(Module model, Tensor image, Func<Tensor, Tensor> score, int steps = 16) {
        image = OneImage(image);
        Heatmap black = IntegratedGradients(model, image, score, steps), white = IntegratedGradients(model, image, score, steps, Tensor.Ones(image.Shape));
        float[] dots = ((black.Values + white.Values) / 2f).ToArray();
        return new Heatmap(Tensor.FromArray(JoinRegions(dots, [.. ((int[]) [12, 25, 50, 100]).Select(count => ImageRegions.Of(image, count))]), image.Size(2), image.Size(3)), black.Score);
    }

    /// <summary>Adds the region with the highest mean of new pixels, again and again. Large and small regions compete, and each pixel keeps the mean with which it was added.</summary>
    internal static float[] JoinRegions(float[] dots, ImageRegions[] sizes) {
        List<int[]> open = [.. sizes.SelectMany(regions => Enumerable.Range(0, dots.Length).GroupBy(pixel => regions.Ids[pixel]).Select(region => region.ToArray()))];
        float[] result = new float[dots.Length];
        bool[] done = new bool[dots.Length];
        while (open.Count > 0) {
            (int[] pixels, float mean) = open.Select(region => (region, region.Average(pixel => dots[pixel]))).MaxBy(entry => entry.Item2);
            foreach (int pixel in pixels) {
                result[pixel] = mean;
                done[pixel] = true;
            }
            open = [.. open.Select(region => Array.Exists(region, pixel => done[pixel]) ? Array.FindAll(region, pixel => !done[pixel]) : region).Where(region => region.Length > 0)];
        }
        return result;
    }

    static float Normal(Random random) => (float) (Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
}
