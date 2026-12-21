using Grove.Core;
using Grove.Nn;

namespace Grove.Metrics;

public static class VisionMetrics {
    /// <summary>Boxes are [left, top, right, bottom].</summary>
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
    public static double AveragePrecision(bool[] isTruePositive, int groundTruthCount) {
        int detectionCount = isTruePositive.Length, truePositives = 0;
        var precision = new double[detectionCount]; var recall = new double[detectionCount];
        for (int i = 0; i < detectionCount; i++) {
            if (isTruePositive[i]) truePositives++;
            precision[i] = (double) truePositives / (i + 1);
            recall[i] = (double) truePositives / groundTruthCount;
        }
        for (int i = detectionCount - 2; i >= 0; i--) precision[i] = Math.Max(precision[i], precision[i + 1]);
        double area = 0, previousRecall = 0;
        for (int i = 0; i < detectionCount; i++) { area += (recall[i] - previousRecall) * precision[i]; previousRecall = recall[i]; }
        return area;
    }

    /// <summary>Takes binary masks.</summary>
    public static float Dice(Tensor prediction, Tensor groundTruth)
        => (2f * (prediction * groundTruth).Sum() / (prediction.Sum() + groundTruth.Sum())).Item();

    public static float Psnr(Tensor image, Tensor reference, float maxPixel = 1f)
        => 10f * MathF.Log10(maxPixel * maxPixel / Losses.Mse(image, reference).Item());

    /// <summary>SSIM over one global window. The standard form averages 11 x 11 Gaussian windows.</summary>
    public static float SsimGlobal(Tensor image, Tensor reference, float maxPixel = 1f) {
        float meanStabilizer = MathF.Pow(0.01f * maxPixel, 2), varianceStabilizer = MathF.Pow(0.03f * maxPixel, 2);
        var imageMean = image.Mean(); var referenceMean = reference.Mean();
        var imageVariance = (image - imageMean).Square().Mean(); var referenceVariance = (reference - referenceMean).Square().Mean();
        var covariance = ((image - imageMean) * (reference - referenceMean)).Mean();
        var numerator = (2f * imageMean * referenceMean + meanStabilizer) * (2f * covariance + varianceStabilizer);
        var denominator = (imageMean.Square() + referenceMean.Square() + meanStabilizer)
                          * (imageVariance + referenceVariance + varianceStabilizer);
        return (numerator / denominator).Item();
    }

    /// <summary>features [samples, size].</summary>
    public static Tensor Covariance(Tensor features) {
        var centered = features - features.Mean(0, keepDim: true);
        return centered.T.MatMul(centered) / (features.Size(0) - 1);
    }

    /// <summary>Frechet distance on features [samples, size]. Video features give FVD.</summary>
    public static float Fid(Tensor realFeatures, Tensor generatedFeatures) {
        var realCovariance = Covariance(realFeatures); var generatedCovariance = Covariance(generatedFeatures);
        var realRoot = Linalg.SqrtPsd(realCovariance);
        var crossRoot = Linalg.SqrtPsd(realRoot.MatMul(generatedCovariance).MatMul(realRoot));
        var meanDistance = (realFeatures.Mean(0) - generatedFeatures.Mean(0)).Square().Sum();
        return (meanDistance + Linalg.Trace(realCovariance) + Linalg.Trace(generatedCovariance) - 2f * Linalg.Trace(crossRoot)).Item();
    }
}
