namespace Grove.Backends.Cuda.Tests;

/// <summary>Tests for 8-bit floating point scaling.</summary>
public class Fp8Tests {
    /// <summary>The largest value lands on the limit of the range.</summary>
    [Fact] public void LargestValueMapsToTheRangeLimit() => Check.Close(2, Fp8.Scale([1, -896]));

    /// <summary>A wider range changes the scale.</summary>
    [Fact] public void WiderRange() => Check.Close(1, Fp8.Scale([57344], 57344));

    /// <summary>All zeros give a scale of 1.</summary>
    [Fact] public void AllZerosScaleIsOne() => Check.Close(1, Fp8.Scale([0, 0]));
}
