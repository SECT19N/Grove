using Grove.Core;
using Grove.Data;

namespace Grove.Text;

/// <summary>Texts of different lengths in one tensor.</summary>
/// <param name="Tokens">Token ids, [batch, time].</param>
/// <param name="Mask">1 for real tokens and 0 for padding, [batch, time]. Pass it to Attention.PaddingMask.</param>
public sealed record TokenBatch(Tensor Tokens, Tensor Mask);

/// <summary>Bringing token lists to the same length.</summary>
public static class TextBatches {
    /// <summary>Pads and cuts texts so they fit in one tensor.</summary>
    /// <param name="texts">Token ids of each text.</param>
    /// <param name="paddingId">Id that fills the empty places.</param>
    /// <param name="maxLength">Longer texts lose their end. Null keeps everything.</param>
    /// <param name="padLeft">Put the padding in front, so that all texts end at the same place.</param>
    /// <returns>The batch, as long as its longest text.</returns>
    public static TokenBatch Pad(IReadOnlyList<int[]> texts, int paddingId, int? maxLength = null, bool padLeft = false) {
        int length = Math.Min(texts.Count is 0 ? 0 : texts.Max(text => text.Length), maxLength ?? int.MaxValue);
        float[] tokens = new float[texts.Count * length], mask = new float[tokens.Length];
        Array.Fill(tokens, paddingId);
        for (int row = 0; row < texts.Count; row++) {
            int count = Math.Min(texts[row].Length, length), start = row * length + (padLeft ? length - count : 0);
            for (int i = 0; i < count; i++) {
                tokens[start + i] = texts[row][i];
                mask[start + i] = 1;
            }
        }
        return new TokenBatch(Tensor.FromArray(tokens, texts.Count, length), Tensor.FromArray(mask, texts.Count, length));
    }
}

/// <summary>Cuts a long text into pieces for training a language model. The target is the input moved by one token.</summary>
public sealed class LanguageModelDataset : IDataset<Sample> {
    private readonly float[] tokens;
    private readonly int length;
    private readonly int stride;

    /// <summary>Creates the dataset.</summary>
    /// <param name="tokens">The whole text as token ids.</param>
    /// <param name="length">Tokens per sample.</param>
    /// <param name="stride">Distance between the starts of two samples, or null for no overlap.</param>
    public LanguageModelDataset(IReadOnlyCollection<int> tokens, int length, int? stride = null) {
        if (length < 1 || stride < 1) {
            throw new ArgumentOutOfRangeException(nameof(length), "Length and stride must be at least 1.");
        }
        this.tokens = [.. tokens.Select(token => (float) token)];
        this.length = length;
        this.stride = stride ?? length;
    }

    /// <inheritdoc/>
    public int Count => tokens.Length <= length ? 0 : (tokens.Length - length - 1) / stride + 1;

    /// <inheritdoc/>
    public Sample this[int index] {
        get {
            if (index < 0 || index >= Count) {
                throw new ArgumentOutOfRangeException(nameof(index), $"There are {Count} samples, not {index + 1}.");
            }
            int start = index * stride;
            return new Sample(Tensor.FromArray(tokens[start..(start + length)], length), Tensor.FromArray(tokens[(start + 1)..(start + length + 1)], length));
        }
    }
}

/// <summary>One message of a conversation.</summary>
/// <param name="Role">Who speaks: <see cref="ChatTemplate.System"/>, <see cref="ChatTemplate.User"/> or <see cref="ChatTemplate.Assistant"/>.</param>
/// <param name="Text">What they say.</param>
public sealed record ChatMessage(string Role, string Text);

/// <summary>Writes conversations as tokens. Each message is a role token, the text and an end token. Text can never imitate these tokens.</summary>
public sealed class ChatTemplate {
    /// <summary>Role of the instructions.</summary>
    public const string System = "system";

    /// <summary>Role of the person.</summary>
    public const string User = "user";

    /// <summary>Role of the model.</summary>
    public const string Assistant = "assistant";

    private readonly ITokenizer tokenizer;

    /// <summary>Creates the template.</summary>
    /// <param name="tokenizer">Must have the special tokens of <see cref="Tokens"/>.</param>
    public ChatTemplate(ITokenizer tokenizer) {
        this.tokenizer = tokenizer;
        EndId = tokenizer.SpecialId("<end>");
    }

    /// <summary>Special tokens to give to the tokenizer: the default ones, one per role, and the end of a message.</summary>
    public static IReadOnlyList<string> Tokens { get; } = [.. SpecialTokens.Default, $"<{System}>", $"<{User}>", $"<{Assistant}>", "<end>"];

    /// <summary>Token that ends a message. Use it as stop token when generating.</summary>
    public int EndId { get; }

    /// <summary>Writes a conversation for the model to continue.</summary>
    /// <param name="messages">Messages so far.</param>
    /// <param name="startReply">Add the assistant's role token, so the model answers next.</param>
    /// <returns>Token ids.</returns>
    public int[] Encode(IEnumerable<ChatMessage> messages, bool startReply = true) {
        IEnumerable<int> ids = messages.SelectMany(Parts).SelectMany(part => part.Ids);
        return startReply ? [.. ids, RoleId(Assistant)] : [.. ids];
    }

    /// <summary>Makes a training sample in which only the assistant's words count.</summary>
    /// <param name="messages">A complete conversation.</param>
    /// <returns>Input ids, and as target the next id where the assistant speaks and -100 elsewhere, which cross-entropy skips.</returns>
    public Sample EncodeForTraining(IEnumerable<ChatMessage> messages) {
        List<float> tokens = [], targets = [];
        foreach ((int[] ids, bool learn) in messages.SelectMany(Parts)) {
            foreach (int id in ids) {
                tokens.Add(id);
                targets.Add(learn ? id : -100);
            }
        }
        if (tokens.Count < 2) {
            throw new ArgumentException("The conversation is empty.", nameof(messages));
        }
        return new Sample(Tensor.FromArray([.. tokens[..^1]], tokens.Count - 1), Tensor.FromArray([.. targets[1..]], tokens.Count - 1));
    }

    private IEnumerable<(int[] Ids, bool Learn)> Parts(ChatMessage message) {
        yield return ([RoleId(message.Role)], false);
        yield return ([.. tokenizer.Encode(message.Text), EndId], message.Role is Assistant);
    }

    private int RoleId(string role) => tokenizer.SpecialId($"<{role}>");
}
