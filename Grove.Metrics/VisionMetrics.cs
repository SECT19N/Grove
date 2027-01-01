using Grove.Core;
using Grove.Nn;

namespace Grove.Metrics;

/// <summary>Scores for images and detections.</summary>
public static class VisionMetrics {
    /// <summary>Overlap of two boxes divided by their combined area.</summary>
    /// <param name="first">First box.</param>
    /// <param name="second">Second box.</param>
    /// <returns>Overlap from 0 to 1.</returns>
    public static float BoxIou(float[] first, float[] second) {
        float width = MathF.Max(0, MathF.Min(first[2], second[2]) - MathF.Max(first[0], second[0]));
        float height = MathF.Max(0, MathF.Min(first[3], second[3]) - MathF.Max(first[1], second[1]));
        float intersection = width * height;
        float firstArea = (first[2] - first[0]) * (first[3] - first[1]);
        float secondArea = (second[2] - second[0]) * (second[3] - second[1]);
        float union = firstArea + secondArea - intersection;
        return union <= 0 ? 0 : intersection / union;
    }

    /// <summary>All-point interpolation. isTruePositive is sorted by descending score; groundTruthCount counts the boxes of this class.</summary>
    /// <param name="isTruePositive">Whether each detection is correct.</param>
    /// <param name="groundTruthCount">Number of real boxes.</param>
    /// <returns>Area under the precision and recall curve.</returns>
    public static double AveragePrecision(bool[] isTruePositive, int groundTruthCount) {
        int detectionCount = isTruePositive.Length, truePositives = 0;
        double[] precision = new double[detectionCount]; double[] recall = new double[detectionCount];
        for (int i = 0; i < detectionCount; i++) {
            if (isTruePositive[i]) {
                truePositives++;
            }
            precision[i] = (double) truePositives / (i + 1);
            recall[i] = (double) truePositives / groundTruthCount;
        }
        for (int i = detectionCount - 2; i >= 0; i--) {
            precision[i] = Math.Max(precision[i], precision[i + 1]);
        }
        double area = 0, previousRecall = 0;
        for (int i = 0; i < detectionCount; i++) { area += (recall[i] - previousRecall) * precision[i]; previousRecall = recall[i]; }
        return area;
    }

    /// <summary>Dice overlap of two masks.</summary>
    /// <param name="prediction">Predicted mask.</param>
    /// <param name="groundTruth">True mask.</param>
    /// <returns>Overlap from 0 to 1.</returns>
    public static float Dice(Tensor prediction, Tensor groundTruth)
        => (2f * (prediction * groundTruth).Sum() / (prediction.Sum() + groundTruth.Sum())).Item();

    /// <summary>Peak signal-to-noise ratio in decibels.</summary>
    /// <param name="image">Image to score.</param>
    /// <param name="reference">Original image.</param>
    /// <param name="maxPixel">Largest possible pixel value.</param>
    /// <returns>Ratio in decibels. Higher is better.</returns>
    public static float Psnr(Tensor image, Tensor reference, float maxPixel = 1f)
        => 10f * MathF.Log10(maxPixel * maxPixel / Losses.Mse(image, reference).Item());

    /// <summary>SSIM over one global window. The standard form averages 11 x 11 Gaussian windows.</summary>
    /// <param name="image">Image to score.</param>
    /// <param name="reference">Original image.</param>
    /// <param name="maxPixel">Largest possible pixel value.</param>
    /// <returns>Structural similarity, 1 for identical images.</returns>
    public static float SsimGlobal(Tensor image, Tensor reference, float maxPixel = 1f) {
        float meanStabilizer = MathF.Pow(0.01f * maxPixel, 2), varianceStabilizer = MathF.Pow(0.03f * maxPixel, 2);
        Tensor imageMean = image.Mean(); Tensor referenceMean = reference.Mean();
        Tensor imageVariance = (image - imageMean).Square().Mean(); Tensor referenceVariance = (reference - referenceMean).Square().Mean();
        Tensor covariance = ((image - imageMean) * (reference - referenceMean)).Mean();
        Tensor numerator = (2f * imageMean * referenceMean + meanStabilizer) * (2f * covariance + varianceStabilizer);
        Tensor denominator = (imageMean.Square() + referenceMean.Square() + meanStabilizer)
                          * (imageVariance + referenceVariance + varianceStabilizer);
        return (numerator / denominator).Item();
    }

    /// <summary>Covariance matrix of a set of feature vectors.</summary>
    /// <param name="features">One row per sample.</param>
    /// <returns>The covariance matrix of the columns.</returns>
    public static Tensor Covariance(Tensor features) {
        Tensor centered = features - features.Mean(0, keepDim: true);
        return centered.T.MatMul(centered) / (features.Size(0) - 1);
    }

    /// <summary>Frechet distance on features [samples, size]. Video features give FVD.</summary>
    /// <param name="realFeatures">Features of real samples.</param>
    /// <param name="generatedFeatures">Features of generated samples.</param>
    /// <returns>Distance between the two sets. Lower is better.</returns>
    public static float Fid(Tensor realFeatures, Tensor generatedFeatures) {
        Tensor realCovariance = Covariance(realFeatures); Tensor generatedCovariance = Covariance(generatedFeatures);
        Tensor realRoot = Linalg.SqrtPsd(realCovariance);
        Tensor crossRoot = Linalg.SqrtPsd(realRoot.MatMul(generatedCovariance).MatMul(realRoot));
        Tensor meanDistance = (realFeatures.Mean(0) - generatedFeatures.Mean(0)).Square().Sum();
        return (meanDistance + Linalg.Trace(realCovariance) + Linalg.Trace(generatedCovariance) - 2f * Linalg.Trace(crossRoot)).Item();
    }

    /// <summary>Mean average precision over all classes that have real boxes.</summary>
    /// <param name="detections">Found objects of all images.</param>
    /// <param name="truths">Real objects of all images. Their score is not used.</param>
    /// <param name="overlap">Smallest overlap that counts as a hit.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double MeanAveragePrecision(IEnumerable<Detection> detections, IEnumerable<Detection> truths, float overlap = 0.5f)
        => MeanAveragePrecision(detections, truths, (found, truth) => BoxIou(found.Box, truth.Box), overlap);

    /// <summary>Mean average precision with any way to compare two objects, such as the overlap of their masks.</summary>
    /// <param name="detections">Found objects of all images.</param>
    /// <param name="truths">Real objects of all images. Their score is not used.</param>
    /// <param name="measure">Gets a found and a real object of the same image, and returns their overlap from 0 to 1.</param>
    /// <param name="overlap">Smallest overlap that counts as a hit.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double MeanAveragePrecision(IEnumerable<Detection> detections, IEnumerable<Detection> truths, Func<Detection, Detection, float> measure, float overlap = 0.5f) {
        ILookup<int, Detection> found = detections.ToLookup(detection => detection.Class);
        double[] scores = [.. truths.GroupBy(truth => truth.Class).Select(group => {
            Dictionary<int, List<Detection>> open = group.GroupBy(truth => truth.Image).ToDictionary(image => image.Key, image => image.ToList());
            bool[] hits = [.. found[group.Key].OrderByDescending(detection => detection.Score).Select(detection => {
                // Each real box can be found only once, so repeats count as mistakes.
                List<Detection> candidates = open.GetValueOrDefault(detection.Image, []);
                Detection? best = candidates.MaxBy(truth => measure(detection, truth));
                return best is not null && measure(detection, best) >= overlap && candidates.Remove(best);
            })];
            return AveragePrecision(hits, group.Count());
        })];
        return scores.Length is 0 ? 0 : scores.Average();
    }
}

/// <summary>An object in an image.</summary>
/// <param name="Image">Number of the image.</param>
/// <param name="Class">Class id.</param>
/// <param name="Score">How sure the model is.</param>
/// <param name="Box">Left, top, right and bottom.</param>
public sealed record Detection(int Image, int Class, float Score, float[] Box) {
    /// <summary>1 for each pixel that belongs to the object and 0 for all others, [height, width], or null if only the box is known.</summary>
    public Tensor? Mask { get; init; }

    /// <summary>Number of a real object in a picture that holds an object number per pixel, or 0 if there is none.</summary>
    public int Number { get; init; }
}
