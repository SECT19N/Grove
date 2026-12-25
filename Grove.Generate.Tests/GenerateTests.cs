namespace Grove.Generate.Tests;

/// <summary>Tests for token sampling.</summary>
public class SamplingTests {
    static readonly float[] Logits = [1, 3, 2];

    /// <summary>Greedy sampling picks the best token.</summary>
    [Fact] public void Greedy() => Assert.Equal(1, Sampling.Sample(Logits, new Random(0), temperature: 0));

    /// <summary>Top-k of 1 picks the best token.</summary>
    [Fact] public void TopOne() => Assert.Equal(1, Sampling.Sample(Logits, new Random(0), topK: 1));

    /// <summary>A small top-p keeps one token.</summary>
    [Fact] public void SmallTopPKeepsOnlyTheBest() => Assert.Equal(1, Sampling.Sample(Logits, new Random(0), topP: 0.1f));

    /// <summary>Tokens outside the top two are never chosen.</summary>
    [Fact]
    public void TopTwoNeverPicksTheWorst() {
        Random random = new(3);
        for (int i = 0; i < 1000; i++) {
            Assert.NotEqual(0, Sampling.Sample(Logits, random, topK: 2));
        }
    }

    /// <summary>Beam scores are adjusted for length.</summary>
    [Fact]
    public void BeamLengthPenalty() {
        Check.Close(-2, BeamSearch.Score(-2, 1));
        Check.Close(-2 / Math.Pow(2, 0.6), BeamSearch.Score(-2, 7));
    }
}

/// <summary>Tests for the key and value cache.</summary>
public class CacheTests {
    /// <summary>A new cache holds nothing.</summary>
    [Fact] public void EmptyCacheHasLengthZero() => Assert.Equal(0, new KvCache().Length);

    /// <summary>Appending adds positions on the time dimension.</summary>
    [Fact]
    public void AppendGrowsAlongTime() {
        KvCache cache = new();
        cache.Append(Tensor.Zeros(1, 2, 3, 4), Tensor.Zeros(1, 2, 3, 4));
        (Tensor? keys, Tensor? values) = cache.Append(Tensor.Ones(1, 2, 1, 4), Tensor.Ones(1, 2, 1, 4));
        Assert.Equal([1, 2, 4, 4], keys.Shape);
        Assert.Equal([1, 2, 4, 4], values.Shape);
        Assert.Equal(4, cache.Length);
    }

    /// <summary>A position maps to a page and a slot.</summary>
    [Fact] public void PagedAddress() => Assert.Equal((9, 1), PagedKv.Address([7, 9], 5, 4));
}

/// <summary>Tests for checking drafted tokens.</summary>
public class SpeculativeTests {
    /// <summary>A token both models agree on is accepted.</summary>
    [Fact]
    public void AgreementAlwaysAccepts()
        => Assert.Equal(1, Speculative.VerifyToken(1, [0.5f, 0.5f], [0.5f, 0.5f], new Random(0)));

    /// <summary>A rejected token is replaced from the leftover probability.</summary>
    [Fact]
    public void RejectionSamplesTheResidual() {
        Random random = new(4);
        for (int i = 0; i < 100; i++) {
            Assert.Equal(1, Speculative.VerifyToken(0, [0, 1], [0.5f, 0.5f], random));
        }
    }
}
