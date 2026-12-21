namespace Grove.Data.Tests;

public class ImageTransformTests {
    [Fact]
    public void Normalize()
        => Check.Close([1, -1], ImageTransforms.Normalize(Check.Of([3, 1], 2), Check.Of([2], 1), Check.Of([1], 1)));

    [Fact] public void BrightnessClamps() => Check.Close([0.4f, 1], ImageTransforms.Brightness(Check.Of([0.2f, 0.8f], 2), 2));
    [Fact] public void ContrastScalesAroundTheMean() => Check.Close([0.3f, 0.7f], ImageTransforms.Contrast(Check.Of([0.4f, 0.6f], 2), 2));
    [Fact] public void ZeroNoiseChangesNothing() => Check.Close([1, 2], ImageTransforms.AddNoise(Check.Of([1, 2], 2), 0));
}

public class AudioTransformTests {
    [Fact] public void Upsample() => Check.Close([0, 1, 2, 2], AudioTransforms.ResampleLinear([0, 2], 1, 2));
    [Fact] public void Downsample() => Check.Close([0, 2], AudioTransforms.ResampleLinear([0, 1, 2, 3], 2, 1));
}
