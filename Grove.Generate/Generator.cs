using Grove.Core;
using Grove.Models;

namespace Grove.Generate;

/// <summary>How new tokens are chosen and when to stop.</summary>
/// <remarks>A <c>Temperature</c> of 0 gives the same, safest answer every time. 0.7 to 1 is more varied. Set <c>MaxTokens</c>, or a model may not stop. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="Generator" /></example>
public sealed record GenerationOptions {
    /// <summary>Largest number of new tokens.</summary>
    public int MaxTokens { get; init; } = 100;

    /// <summary>Higher is more random. 0 always takes the best token.</summary>
    public float Temperature { get; init; } = 1;

    /// <summary>Choose only from this many best tokens. 0 allows all.</summary>
    public int TopK { get; init; }

    /// <summary>Choose only from the best tokens up to this total probability.</summary>
    public float TopP { get; init; } = 1;

    /// <summary>Above 1 makes tokens that already appeared less likely.</summary>
    public float RepetitionPenalty { get; init; } = 1;

    /// <summary>Tokens that end the text. They are not returned.</summary>
    public IReadOnlyCollection<int> StopTokens { get; init; } = [];

    /// <summary>Keep keys and values of earlier tokens. Turning it off gives the same text, only slower.</summary>
    public bool UseCache { get; init; } = true;
}

/// <summary>Writes text with a trained language model.</summary>
/// <remarks>Use it with a <c>Gpt</c> that you trained. <c>Stream</c> gives the tokens one by one. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="Generator" /></example>
public static class Generator {
    /// <summary>Continues a text.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="prompt">Token ids to continue. At least one.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens, or null for the defaults.</param>
    /// <returns>The new tokens.</returns>
    public static int[] Generate(Gpt model, IReadOnlyList<int> prompt, Random random, GenerationOptions? options = null) => [.. Stream(model, prompt, random, options)];

    /// <summary>Continues a text and gives each token as soon as it is chosen.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="prompt">Token ids to continue. At least one.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens, or null for the defaults.</param>
    /// <param name="inserted">Vectors that take the place of some tokens of the prompt, such as those of pictures, or null.</param>
    /// <returns>The new tokens, one by one.</returns>
    public static IEnumerable<int> Stream(Gpt model, IReadOnlyList<int> prompt, Random random, GenerationOptions? options = null, IReadOnlyList<InsertedVectors>? inserted = null) {
        ModelReader.CheckPrompt(prompt);
        return Run(model, prompt, random, options ?? new GenerationOptions(), inserted);
    }

    /// <summary>Changes the scores of tokens that already appeared.</summary>
    /// <param name="logits">Score of each token. Changed in place.</param>
    /// <param name="tokens">Tokens so far.</param>
    /// <param name="penalty">Above 1 makes them less likely.</param>
    public static void PenalizeRepetition(float[] logits, IEnumerable<int> tokens, float penalty) {
        foreach (int token in tokens.Distinct()) {
            logits[token] = logits[token] > 0 ? logits[token] / penalty : logits[token] * penalty;
        }
    }

    private static IEnumerable<int> Run(Gpt model, IReadOnlyList<int> prompt, Random random, GenerationOptions options, IReadOnlyList<InsertedVectors>? inserted) {
        List<int> tokens = [.. prompt];
        ModelReader reader = new(model, options.UseCache, inserted);
        for (int i = 0; i < options.MaxTokens; i++) {
            float[] logits = reader.Read(tokens, 1)[0];
            if (options.RepetitionPenalty is not 1) {
                PenalizeRepetition(logits, tokens, options.RepetitionPenalty);
            }
            int token = Sampling.Sample(logits, random, options.Temperature, options.TopK, options.TopP);
            if (options.StopTokens.Contains(token)) {
                yield break;
            }
            tokens.Add(token);
            yield return token;
        }
    }
}

/// <summary>Feeds a growing token list to a model and runs only what is new.</summary>
sealed class ModelReader {
    private readonly Gpt model;
    private readonly KvCache[]? caches;
    private readonly IReadOnlyList<InsertedVectors> inserted;
    private readonly bool isPacked;
    private int start;                      // tokens before this no longer fit in the model
    private int read;                       // tokens before this are in the caches
    private int length;                     // length of the text when the caches were last filled

    /// <summary>Creates the reader.</summary>
    /// <param name="model">Model to run.</param>
    /// <param name="useCache">Keep keys and values between calls.</param>
    /// <param name="inserted">Vectors that take the place of tokens. Their places count from the start of the list.</param>
    public ModelReader(Gpt model, bool useCache = true, IReadOnlyList<InsertedVectors>? inserted = null) {
        this.model = model;
        this.inserted = inserted ?? [];
        isPacked = model.Parameters().Any(parameter => parameter.Packed is not null);
        caches = useCache ? [.. Enumerable.Range(0, model.LayerCount).Select(_ => new KvCache())] : null;
    }

    /// <summary>Refuses an empty prompt.</summary>
    /// <param name="prompt">Token ids.</param>
    public static void CheckPrompt(IReadOnlyList<int> prompt) {
        if (prompt.Count is 0) {
            throw new ArgumentException("The prompt needs at least one token, for example a start token.", nameof(prompt));
        }
    }

    /// <summary>Scores for the tokens after the last ones.</summary>
    /// <param name="tokens">The whole list. Apart from <see cref="Forget"/>, it may only grow between calls.</param>
    /// <param name="count">Number of positions wanted, counted from the end.</param>
    /// <returns>One row of scores for each position.</returns>
    public float[][] Read(List<int> tokens, int count) {
        if (tokens.Count - start > model.MaxLength) {
            // Keep the newer half. Dropping one token at a time would mean starting over at every step.
            start = tokens.Count - Math.Max(count, model.MaxLength / 2);
            Forget(0);
        }
        if (!model.KeepsCache(length, tokens.Count - start)) {
            // All positions turn in another way from here on, so the earlier tokens must be read again.
            Forget(0);
        }
        length = tokens.Count - start;
        int first = caches is null ? start : Math.Max(read, start);
        float[] ids = [.. tokens.Skip(first).Select(token => (float) token)];
        bool wasTraining = model.IsTraining;
        model.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            // One token is too little work for a graphics chip: starting its kernels takes longer than calculating on the processor. Packed weights would have to be unpacked there.
            bool isOneStep = ids.Length is 1 && caches is not null && !isPacked;
            using IDisposable use = Device.Use(isOneStep ? null : Device.Current);
            float[] logits = model.Forward(Tensor.FromArray(ids, 1, ids.Length), caches, count, Inserted(first)).ToArray();
            read = tokens.Count;
            return [.. Enumerable.Range(0, count).Select(row => logits[(row * model.VocabularySize)..((row + 1) * model.VocabularySize)])];
        } finally {
            model.SetTraining(wasTraining);
        }
    }

    /// <summary>The vectors for the tokens from a place on. If a long text lost its start, a picture may have lost its first part.</summary>
    private InsertedVectors[] Inserted(int first)
        => [.. inserted.Where(entry => entry.Start + entry.Vectors.Size(0) > first).Select(entry => entry.Start >= first ? entry with { Start = entry.Start - first }
            : new InsertedVectors(0, entry.Vectors.Slice(0, first - entry.Start, entry.Vectors.Size(0))))];

    /// <summary>Takes back the last tokens.</summary>
    /// <param name="count">Number of tokens at the start of the list that stay.</param>
    public void Forget(int count) {
        if (count >= read) {
            return;
        }
        // What is left must still be turned as in a text of this length. Otherwise nothing of it can be used.
        count = model.KeepsCache(length, Math.Max(0, count - start)) ? count : 0;
        read = count;
        foreach (KvCache cache in caches ?? []) {
            cache.Truncate(Math.Max(0, count - start));
        }
    }
}
