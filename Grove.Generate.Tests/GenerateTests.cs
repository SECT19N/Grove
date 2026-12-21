namespace Grove.Generate.Tests;

public class SamplingTests {
    static readonly float[] Logits = [1, 3, 2];

    [Fact] public void Greedy() => Assert.Equal(1, Sampling.Sample(Logits, new Random(0), temperature: 0));
    [Fact] public void TopOne() => Assert.Equal(1, Sampling.Sample(Logits, new Random(0), topK: 1));
    [Fact] public void SmallTopPKeepsOnlyTheBest() => Assert.Equal(1, Sampling.Sample(Logits, new Random(0), topP: 0.1f));

    [Fact]
    public void TopTwoNeverPicksTheWorst() {
        var random = new Random(3);
        for (int i = 0; i < 1000; i++) Assert.NotEqual(0, Sampling.Sample(Logits, random, topK: 2));
    }

    [Fact]
    public void BeamLengthPenalty() {
        Check.Close(-2, BeamSearch.Score(-2, 1));
        Check.Close(-2 / Math.Pow(2, 0.6), BeamSearch.Score(-2, 7));
    }
}

public class CacheTests {
    [Fact] public void EmptyCacheHasLengthZero() => Assert.Equal(0, new KvCache().Length);

    [Fact]
    public void AppendGrowsAlongTime() {
        var cache = new KvCache();
        cache.Append(Tensor.Zeros(1, 2, 3, 4), Tensor.Zeros(1, 2, 3, 4));
        var (keys, values) = cache.Append(Tensor.Ones(1, 2, 1, 4), Tensor.Ones(1, 2, 1, 4));
        Assert.Equal(new[] { 1, 2, 4, 4 }, keys.Shape);
        Assert.Equal(new[] { 1, 2, 4, 4 }, values.Shape);
        Assert.Equal(4, cache.Length);
    }

    [Fact] public void PagedAddress() => Assert.Equal((9, 1), PagedKv.Address([7, 9], 5, 4));
}

public class SpeculativeTests {
    [Fact]
    public void AgreementAlwaysAccepts()
        => Assert.Equal(1, Speculative.VerifyToken(1, [0.5f, 0.5f], [0.5f, 0.5f], new Random(0)));

    [Fact]
    public void RejectionSamplesTheResidual() {
        var random = new Random(4);
        for (int i = 0; i < 100; i++) Assert.Equal(1, Speculative.VerifyToken(0, [0, 1], [0.5f, 0.5f], random));
    }
}
