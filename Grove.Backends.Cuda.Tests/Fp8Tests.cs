namespace Grove.Backends.Cuda.Tests;

public class Fp8Tests {
    [Fact] public void LargestValueMapsToTheRangeLimit() => Check.Close(2, Fp8.Scale([1, -896]));
    [Fact] public void WiderRange() => Check.Close(1, Fp8.Scale([57344], 57344));
    [Fact] public void AllZerosScaleIsOne() => Check.Close(1, Fp8.Scale([0, 0]));
}
