using Grove.Core;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Writes down speech: a picture of the pitches goes in, and scores for the next token of the text come out. Built like the published Whisper models.</summary>
public sealed class Whisper : Module {
    private readonly Conv1D firstConvolution;
    private readonly Conv1D secondConvolution;
    private readonly PositionalEmbedding soundPositions;
    private readonly PositionalEmbedding textPositions;
    private readonly TransformerEncoderLayer[] encoder;
    private readonly TransformerDecoderLayer[] decoder;
    private readonly LayerNorm encoderNorm;
    private readonly LayerNorm decoderNorm;
    private readonly Parameter table;

    /// <summary>Creates the model.</summary>
    /// <param name="vocabularySize">Number of tokens.</param>
    /// <param name="sound">Sizes of the part that listens. The longest sound has twice as many moments as MaxLength, because the model halves them. Uses Features, Heads, Layers, MaxLength, HiddenSize and Dropout.</param>
    /// <param name="text">Sizes of the part that writes. It needs the same number of features.</param>
    public Whisper(int vocabularySize, TransformerOptions sound, TransformerOptions text) {
        Remember(new { vocabularySize, sound, text });
        if (sound.Features != text.Features) {
            throw new ArgumentException($"Both parts need the same number of features, not {sound.Features} and {text.Features}.", nameof(text));
        }
        MaxLength = text.MaxLength;
        firstConvolution = AddChild(new Conv1D(sound.Features, 3, padding: 1), "firstConvolution");
        secondConvolution = AddChild(new Conv1D(sound.Features, 3, stride: 2, padding: 1), "secondConvolution");
        soundPositions = AddChild(new PositionalEmbedding(sound.MaxLength), "soundPositions");
        encoder = TransformerParts.Layers(sound, i => AddChild(new TransformerEncoderLayer(sound.Features, sound.Heads, sound.HiddenSize, sound.Dropout, attentionBias: true), $"encoder{i}"));
        encoderNorm = AddChild(new LayerNorm(), "encoderNorm");
        table = AddParameter("tokens", Initializers.Normal([vocabularySize, text.Features], 0, 0.02f));
        textPositions = AddChild(new PositionalEmbedding(text.MaxLength), "textPositions");
        decoder = TransformerParts.Layers(text, i => AddChild(new TransformerDecoderLayer(text.Features, text.Heads, text.HiddenSize, text.Dropout, attentionBias: true), $"decoder{i}"));
        decoderNorm = AddChild(new LayerNorm(), "decoderNorm");
    }

    /// <summary>Most tokens of one text.</summary>
    public int MaxLength { get; }

    /// <summary>Number of layers that write. Each needs its own caches.</summary>
    public int DecoderLayerCount => decoder.Length;

    /// <summary>Scores of the token after a text that holds only token 0. Useful for creating the weights. Use <see cref="Encode"/> and <see cref="Decode"/> for everything else.</summary>
    /// <param name="input">Pitches over time, [batch, bands, moments].</param>
    /// <returns>Scores shaped [batch, 1, vocabulary].</returns>
    protected override Tensor Run(Tensor input) => Decode(Tensor.Zeros(input.Size(0), 1), Encode(input));

    /// <summary>Listens to a sound.</summary>
    /// <param name="pitches">Pitches over time, [batch, bands, moments].</param>
    /// <returns>One vector for every two moments, [batch, moments / 2, features].</returns>
    public Tensor Encode(Tensor pitches) {
        Tensor hidden = Activations.Gelu(secondConvolution.Forward(Activations.Gelu(firstConvolution.Forward(pitches))));
        hidden = soundPositions.Forward(hidden.Transpose(1, 2));
        foreach (TransformerEncoderLayer layer in encoder) {
            hidden = layer.Forward(hidden);
        }
        return encoderNorm.Forward(hidden);
    }

    /// <summary>Scores the next token after each position of a text.</summary>
    /// <param name="tokens">Text so far, [batch, time]. With caches, only the new tokens.</param>
    /// <param name="sound">Output of <see cref="Encode"/>.</param>
    /// <param name="caches">One cache per layer for the text and one for the sound, or null.</param>
    /// <returns>Scores shaped [batch, time, vocabulary].</returns>
    public Tensor Decode(Tensor tokens, Tensor sound, IReadOnlyList<(IKeyValueCache Text, ContextCache Sound)>? caches = null) {
        if (caches is not null && caches.Count != decoder.Length) {
            throw new ArgumentException($"The model needs caches for {decoder.Length} layers, not {caches.Count}.", nameof(caches));
        }
        int past = caches is { Count: > 0 } ? caches[0].Text.Length : 0;
        TransformerParts.CheckLength(past + tokens.Size(1), MaxLength);
        Tensor hidden = textPositions.Forward(table.Lookup(tokens), past);
        for (int i = 0; i < decoder.Length; i++) {
            hidden = decoder[i].Forward(hidden, sound, null, caches?[i].Text, caches?[i].Sound);
        }
        return table.Multiply(decoderNorm.Forward(hidden));
    }
}
