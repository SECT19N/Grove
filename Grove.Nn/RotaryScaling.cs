namespace Grove.Nn;

/// <summary>The part of an attention head that rotary positions turn.</summary>
/// <param name="Size">How many numbers of each head are turned. Two of them make a pair.</param>
/// <param name="Base">Base of the rotation frequencies.</param>
public readonly record struct RotaryHead(int Size, float Base) {
    /// <summary>Number of pairs that turn together.</summary>
    public int Pairs => Size / 2;

    /// <summary>How many times a pair goes around in a text without any stretching. The first pair is the fastest.</summary>
    /// <param name="pair">Number of the pair. It need not be whole.</param>
    /// <param name="length">Length of the text.</param>
    /// <returns>Number of full turns.</returns>
    public double Turns(double pair, double length) => length * Math.Pow(Base, -2 * pair / Size) / (2 * Math.PI);

    /// <summary>Finds the pair that goes around this many times, the reverse of <see cref="Turns"/>.</summary>
    /// <param name="turns">Number of full turns.</param>
    /// <param name="length">Length of the text.</param>
    /// <returns>Place of the pair, which is usually between two whole numbers and can be outside of the head.</returns>
    public double PairWith(double turns, double length) => Size * Math.Log(length / (turns * 2 * Math.PI)) / (2 * Math.Log(Base));
}

/// <summary>A recipe that slows rotary positions down, so that a model can read longer texts than those it first learned from.</summary>
/// <remarks>
/// <para>Use the recipe that a published model was trained with. To read longer texts with a model that has none, <see cref="YarnScaling"/> is a good start.</para>
/// <para>For a recipe of your own, write a record with <see cref="Factors"/>. It then works in every layer and model, and <c>ModelFile</c> saves it if its settings are public properties. Keep caches in mind: a recipe that depends on the length must also have a <see cref="Stage"/>.
/// More in the <see href="https://sect19n.github.io/Grove/guides/language.html#long-texts">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="RotaryScaling" /></example>
public abstract record RotaryScaling {
    /// <summary>Calculates how fast each pair turns.</summary>
    /// <param name="head">The part of a head that is turned.</param>
    /// <param name="length">Length of the whole text, with the part that is in a cache.</param>
    /// <returns>One factor for each pair: 1 leaves its speed, 0.5 halves it, and 0 stops it.</returns>
    public abstract float[] Factors(RotaryHead head, int length);

    /// <summary>Texts in the same stage turn all their positions alike. When a text grows into another stage, what a cache holds no longer fits. Recipes that do not depend on the length have only one.</summary>
    /// <param name="length">Length of the whole text.</param>
    /// <returns>Any number that stands for the stage.</returns>
    public virtual int Stage(int length) => 0;

    /// <summary>Makes the turned queries and keys larger by this factor.</summary>
    /// <param name="length">Length of the whole text.</param>
    /// <returns>The factor, usually 1.</returns>
    public virtual float Growth(int length) => 1;

    /// <summary>Longest text that the recipe is meant for, or null if it does not say.</summary>
    public virtual int? LongestText => null;

    /// <summary>Goes evenly from 0 to 1 between two limits. Recipes use it to change some pairs fully, some not at all, and those in between a little.</summary>
    /// <param name="value">Place to look at.</param>
    /// <param name="from">Here it is still 0.</param>
    /// <param name="to">Here it is 1. Limits that are the same make a step.</param>
    /// <returns>A share from 0 to 1.</returns>
    public static double Ramp(double value, double from, double to) => from == to ? value > from ? 1 : 0 : Math.Clamp((value - from) / (to - from), 0, 1);

    /// <summary>Mixes the full speed with a slower one.</summary>
    /// <param name="kept">Share of the full speed, from 0 to 1.</param>
    /// <param name="factor">How many times slower the rest is.</param>
    /// <returns>The factor for a pair.</returns>
    public static float Mix(double kept, double factor) => (float) (kept + (1 - kept) / factor);

    /// <summary>Longest text after a stretch, without going beyond what a whole number can hold.</summary>
    private protected static int Stretched(int length, float factor) => (int) Math.Min(int.MaxValue, Math.Round((double) length * factor));
}

/// <summary>Slows all pairs down alike (<c>linear</c>), as Gemma 3 does.</summary>
/// <remarks>The simplest recipe. Without training with it, results get worse quickly, because tokens next to each other become hard to tell apart.</remarks>
/// <param name="Factor">How many times longer the texts may be.</param>
public sealed record LinearScaling(float Factor) : RotaryScaling {
    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) {
        float[] factors = new float[head.Pairs];
        Array.Fill(factors, 1 / Factor);
        return factors;
    }
}

/// <summary>Slows only the slow pairs down (<c>llama3</c>), as Llama 3.1 and later do. The fast ones, which tell near tokens apart, stay as they are.</summary>
/// <param name="Factor">How many times longer the texts may be.</param>
public sealed record Llama3Scaling(float Factor) : RotaryScaling {
    /// <summary>Pairs that turn less often than this in <see cref="OriginalLength"/> positions are fully slowed down.</summary>
    public float LowFactor { get; init; } = 1;

    /// <summary>Pairs that turn more often than this in <see cref="OriginalLength"/> positions stay as they are. Between the two limits, the change grows step by step.</summary>
    public float HighFactor { get; init; } = 4;

    /// <summary>Longest text that the model first learned from.</summary>
    public int OriginalLength { get; init; } = 8192;

    /// <inheritdoc/>
    public override int? LongestText => Stretched(OriginalLength, Factor);

    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) => [.. Enumerable.Range(0, head.Pairs).Select(pair => Mix(Ramp(head.Turns(pair, OriginalLength), LowFactor, HighFactor), Factor))];
}

/// <summary>Slows the slow pairs down, leaves the fast ones, and makes queries and keys a little larger (<c>yarn</c>), as OLMo 3 and Ministral 3 do.</summary>
/// <remarks>Of all recipes it works best for models that were not trained with it. Qwen 2.5 and 3 recommend it for texts beyond their usual length. Only turn it on for long texts, because short ones get slightly worse.</remarks>
/// <param name="Factor">How many times longer the texts may be.</param>
public sealed record YarnScaling(float Factor) : RotaryScaling {
    /// <summary>Longest text that the model first learned from.</summary>
    public int OriginalLength { get; init; } = 8192;

    /// <summary>Pairs that turn more often than this in <see cref="OriginalLength"/> positions stay as they are (<c>beta_fast</c>).</summary>
    public float FastTurns { get; init; } = 32;

    /// <summary>Pairs that turn less often than this in <see cref="OriginalLength"/> positions are fully slowed down (<c>beta_slow</c>).</summary>
    public float SlowTurns { get; init; } = 1;

    /// <summary>Move both limits outwards to a whole pair, as most models do (<c>truncate</c>).</summary>
    public bool WholePairs { get; init; } = true;

    /// <summary>Makes the turned queries and keys larger by this factor, or null for <see cref="UsualGrowth"/> (<c>attention_factor</c>).</summary>
    public float? SizeFactor { get; init; }

    /// <inheritdoc/>
    public override int? LongestText => Stretched(OriginalLength, Factor);

    /// <summary>The published rule for the size of queries and keys.</summary>
    /// <param name="factor">How many times longer the texts may be.</param>
    /// <param name="strength">How much the size follows the stretch (<c>mscale</c>).</param>
    /// <returns>A factor of at least 1.</returns>
    public static float UsualGrowth(float factor, float strength = 1) => factor <= 1 ? 1 : (float) (1 + 0.1 * strength * Math.Log(factor));

    /// <inheritdoc/>
    public override float Growth(int length) => SizeFactor ?? UsualGrowth(Factor);

    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) {
        double fast = head.PairWith(FastTurns, OriginalLength), slow = head.PairWith(SlowTurns, OriginalLength);
        if (WholePairs) {
            (fast, slow) = (Math.Floor(fast), Math.Ceiling(slow));
        }
        // The published code ends at the size of the head, although there are only half as many pairs.
        (fast, slow) = (Math.Max(fast, 0), Math.Min(slow, head.Size - 1));
        return [.. Enumerable.Range(0, head.Pairs).Select(pair => Mix(1 - Ramp(pair, fast, slow), Factor))];
    }
}

/// <summary>Has one list of factors for short texts and one for long ones (<c>longrope</c>), as Phi-4 mini does.</summary>
/// <param name="ShortDivisors">How many times slower each pair turns in texts up to <see cref="OriginalLength"/>.</param>
/// <param name="LongDivisors">How many times slower each pair turns in longer texts.</param>
public sealed record LongRopeScaling(IReadOnlyList<float> ShortDivisors, IReadOnlyList<float> LongDivisors) : RotaryScaling {
    /// <summary>Longest text for the first list.</summary>
    public int OriginalLength { get; init; } = 4096;

    /// <summary>Makes the turned queries and keys larger by this factor.</summary>
    public float SizeFactor { get; init; } = 1;

    /// <inheritdoc/>
    public override int Stage(int length) => length > OriginalLength ? 1 : 0;

    /// <inheritdoc/>
    public override float Growth(int length) => SizeFactor;

    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) {
        IReadOnlyList<float> divisors = length > OriginalLength ? LongDivisors : ShortDivisors;
        return divisors.Count == head.Pairs ? [.. divisors.Select(divisor => 1 / divisor)] : throw new ArgumentException($"There are {divisors.Count} divisors for {head.Pairs} pairs of features.", nameof(head));
    }
}

/// <summary>Slows down more and more as the text grows (<c>dynamic</c>). Texts up to the original length stay as they are.</summary>
/// <remarks>Each time the stretch grows, a text must be read again from its start. So it grows in steps and not with each token. Within a step, all lengths are treated like the longest one.</remarks>
/// <param name="Factor">How strongly the stretch follows the length.</param>
public sealed record DynamicScaling(float Factor) : RotaryScaling {
    /// <summary>Longest text that the model first learned from.</summary>
    public int OriginalLength { get; init; } = 2048;

    /// <summary>Number of tokens after which the stretch grows again. With 1 it is exactly the published formula, but writing long texts becomes very slow.</summary>
    public int Step { get; init => field = value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(value), "A step has at least one token."); } = 1024;

    /// <inheritdoc/>
    public override int? LongestText => Stretched(OriginalLength, Factor);

    /// <summary>The length that the stretch is made for.</summary>
    /// <param name="length">Length of the whole text.</param>
    /// <returns>The end of the step in which the text ends, or the original length.</returns>
    public override int Stage(int length) => length <= OriginalLength ? OriginalLength : (int) Math.Min(int.MaxValue, OriginalLength + ((long) length - OriginalLength + Step - 1) / Step * Step);

    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) {
        // The published formula makes the base larger. That slows the last pair by this number, and the others by a part of it.
        double slowest = (double) Factor * Stage(length) / OriginalLength - (Factor - 1);
        return [.. Enumerable.Range(0, head.Pairs).Select(pair => head.Pairs is 1 ? 1 : (float) Math.Pow(slowest, -(double) pair / (head.Pairs - 1)))];
    }
}

/// <summary>Turns only the fastest pairs and leaves the others without any position (<c>proportional</c>). Those compare only contents, however far apart two tokens are.</summary>
/// <remarks>Unlike <see cref="LayerDetails.RotarySize"/>, the speeds stay those of the whole head.</remarks>
/// <param name="Share">Share of the pairs that turn, from 0 to 1.</param>
public sealed record ProportionalScaling(float Share) : RotaryScaling {
    /// <summary>How many times slower the remaining pairs turn.</summary>
    public float Factor { get; init; } = 1;

    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) {
        int turning = (int) Math.Floor((double) Share * head.Size / 2);
        return [.. Enumerable.Range(0, head.Pairs).Select(pair => pair < turning ? 1 / Factor : 0)];
    }
}

/// <summary>Makes the queries of later tokens larger, as Ministral 3 does: by <c>1 + rate * ln(1 + n)</c> after <c>n</c> full blocks of tokens. In long texts this keeps the attention from spreading over too many tokens.</summary>
/// <remarks>It depends only on the place of each token, so caches stay valid. It can be used with any <see cref="RotaryScaling"/> or without one.</remarks>
/// <param name="Rate">How fast they grow.</param>
/// <param name="Every">Number of tokens in a block. The first block stays as it is.</param>
public sealed record QueryGrowth(float Rate, int Every) {
    /// <summary>The factors for some tokens.</summary>
    /// <param name="start">Place of the first one.</param>
    /// <param name="count">Number of tokens.</param>
    /// <returns>One factor for each.</returns>
    public float[] Factors(int start, int count) => [.. Enumerable.Range(start, count).Select(place => (float) (1 + Rate * Math.Log(1 + place / Every)))];
}
