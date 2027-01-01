using Grove.Core;

namespace Grove.Metrics.Tests;

/// <summary>Tests for the shapes of found objects.</summary>
public class MaskPrecisionTests {
    /// <summary>Two cells find two objects in an image of 4 x 8 pixels. Each takes one of two basic masks.</summary>
    static Dictionary<string, Tensor> Outputs(params float[] scores) {
        // The boxes cover the left and the right half.
        float[] rows = [0, 0, 4, 4, 2, 2, 4, scores[0], 4, 0, 8, 4, 6, 2, 4, scores[1]];
        // The first basic mask marks the two upper rows, and the second one the column at the far right.
        float[] shapes = [.. Enumerable.Range(0, 32).Select(i => i / 8 < 2 ? 1f : -1), .. Enumerable.Range(0, 32).Select(i => i % 8 is 7 ? 1f : -1)];
        return new() { ["objects"] = Tensor.FromArray(rows, 1, 2, 8), ["mixes"] = Tensor.FromArray([1, 0, 0, 1], 1, 2, 2), ["shapes"] = Tensor.FromArray(shapes, 1, 2, 4, 8) };
    }

    /// <summary>Each object mixes the basic masks, and the mix is cut to its box.</summary>
    [Fact]
    public void MasksAreMixedAndCut() {
        Dictionary<string, Tensor> outputs = Outputs(3, 2);
        List<Detection> found = DetectionOutput.ReadMasks(outputs["objects"], outputs["mixes"], outputs["shapes"], 4, 8);
        Assert.Equal([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], found[0].Mask!.ToArray());
        Assert.Equal(4, found[1].Mask!.Sum().Item());
        Assert.Equal(DetectionOutput.Read(outputs["objects"]).Select(detection => detection.Score), found.Select(detection => detection.Score));
        Assert.Equal([8, 16], DetectionOutput.ReadMasks(outputs["objects"], outputs["mixes"], outputs["shapes"], 8, 16)[0].Mask!.Shape);
    }

    /// <summary>The first mask shares 8 of 12 pixels with its object (0.67), and the second 4 of 16 (0.25). So one of two is found at half overlap.</summary>
    [Fact]
    public void PrecisionFollowsTheSharedPixels() {
        float[] numbers = [.. Enumerable.Range(0, 32).Select(i => i % 8 < 4 ? i / 8 < 3 ? 1f : 0 : 2)];
        Dictionary<string, Tensor> targets = new() {
            ["objects"] = Tensor.FromArray([0, 0, 0, 4, 3, 0, 4, 0, 8, 4, 0, 1, 1, 2, 2, -1, -1, -1, -1, -1], 1, 4, 5), ["masks"] = Tensor.FromArray(numbers, 1, 4, 8)               // the third one is hidden and does not count
        };
        MaskPrecision half = MaskPrecision.AtHalf(), strict = MaskPrecision.Strict();
        foreach (MaskPrecision metric in new[] { half, strict }) {
            metric.Update(Outputs(3, 2), targets);
        }
        Assert.Equal(0.5, half.Compute(), 0.01);                                                     // the surer one is right, and the other object is missed
        Assert.Equal(0.5 * 4 / 10, strict.Compute(), 0.01);                                          // 0.67 is enough for the limits 0.5, 0.55, 0.6 and 0.65
        half.Reset();
        half.Update(Outputs(2, 3), targets);
        half.Update(Outputs(2, 3), targets);
        Assert.InRange(half.Compute(), 0.2, 0.3);                                                    // now the wrong one is the surer
        half.Reset();
        Assert.True(double.IsNaN(half.Compute()));
        Assert.Throws<NotSupportedException>(() => half.Update(Tensor.Zeros(1), Tensor.Zeros(1)));
    }
}
