using Grove.Core;
using Grove.Data;

namespace Grove.Text;

/// <summary>Texts of different lengths in one tensor.</summary>
/// <param name="Tokens">Token ids, [batch, time].</param>
/// <param name="Mask">1 for real tokens and 0 for padding, [batch, time]. Pass it to Attention.PaddingMask.</param>
public sealed record TokenBatch(Tensor Tokens, Tensor Mask);

/// <summary>Bringing token lists to the same length.</summary>
/// <remarks>Use it to give several texts to a model at once. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="TextBatches" /></example>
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
/// <remarks>Use it to train a <c>Gpt</c>. A smaller <c>stride</c> gives more pieces, which overlap. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="LanguageModelDataset" /></example>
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

/// <summary>How a model marks the messages of a conversation. The marks are special tokens of its tokenizer.</summary>
public sealed record ChatFormat {
    /// <summary>Token at the very beginning, or null.</summary>
    public string? Beginning { get; init; }

    /// <summary>Token before the name of the speaker.</summary>
    public required string BeforeRole { get; init; }

    /// <summary>Token after the name of the speaker, or null.</summary>
    public string? AfterRole { get; init; }

    /// <summary>Text between the name of the speaker and the message.</summary>
    public required string BeforeText { get; init; }

    /// <summary>Token after a message.</summary>
    public required string End { get; init; }

    /// <summary>Text after that token.</summary>
    public string AfterEnd { get; init; } = "";

    /// <summary>Instructions to use if a conversation has none, or null.</summary>
    public string? UsualSystem { get; init; }

    /// <summary>The format of Qwen, SmolLM2 and many others (ChatML).</summary>
    /// <param name="usualSystem">Instructions to use if a conversation has none, or null. Models answer best with those from their training.</param>
    /// <returns>The format.</returns>
    public static ChatFormat ChatMl(string? usualSystem = null) => new() { BeforeRole = "<|im_start|>", BeforeText = "\n", End = "<|im_end|>", AfterEnd = "\n", UsualSystem = usualSystem };

    /// <summary>The format of Llama 3.</summary>
    public static ChatFormat Llama3 { get; } = new() { Beginning = "<|begin_of_text|>", BeforeRole = "<|start_header_id|>", AfterRole = "<|end_header_id|>", BeforeText = "\n\n", End = "<|eot_id|>" };
}

/// <summary>Writes conversations as tokens. Each message is a role token, the text and an end token. Text can never imitate these tokens. A <see cref="ChatFormat"/> writes them as a published model expects.</summary>
/// <remarks>Use it to train a model on conversations. <c>LanguageModel</c> uses it by itself. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="ChatTemplate" /></example>
public sealed class ChatTemplate {
    /// <summary>Role of the instructions.</summary>
    public const string System = "system";

    /// <summary>Role of the person.</summary>
    public const string User = "user";

    /// <summary>Role of the model.</summary>
    public const string Assistant = "assistant";

    private readonly ITokenizer tokenizer;
    private readonly ChatFormat? format;

    /// <summary>Creates the template.</summary>
    /// <param name="tokenizer">Must have the special tokens of <see cref="Tokens"/>, or those of the format.</param>
    /// <param name="format">Format of a published model, or null for the simple one of this library with one token per role.</param>
    public ChatTemplate(ITokenizer tokenizer, ChatFormat? format = null) {
        this.tokenizer = tokenizer;
        this.format = format;
        EndId = tokenizer.SpecialId(format?.End ?? "<end>");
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
        IEnumerable<int> ids = AllParts(messages).SelectMany(part => part.Ids);
        return startReply ? [.. ids, .. Opening(Assistant)] : [.. ids];
    }

    /// <summary>Makes a training sample in which only the assistant's words count.</summary>
    /// <param name="messages">A complete conversation.</param>
    /// <returns>Input ids, and as target the next id where the assistant speaks and -100 elsewhere, which cross-entropy skips.</returns>
    public Sample EncodeForTraining(IEnumerable<ChatMessage> messages) {
        List<float> tokens = [], targets = [];
        foreach ((int[] ids, bool learn) in AllParts(messages)) {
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

    private IEnumerable<(int[] Ids, bool Learn)> AllParts(IEnumerable<ChatMessage> messages) {
        ChatMessage[] all = [.. messages];
        if (format?.UsualSystem is string usual && all is not [{ Role: System }, ..]) {
            all = [new ChatMessage(System, usual), .. all];
        }
        IEnumerable<(int[], bool)> parts = all.SelectMany(Parts);
        return format?.Beginning is string beginning && all.Length > 0 ? parts.Prepend(([tokenizer.SpecialId(beginning)], false)) : parts;
    }

    private IEnumerable<(int[] Ids, bool Learn)> Parts(ChatMessage message) {
        if (message.Role is Assistant) {
            yield return (Opening(message.Role), false);
            yield return ([.. tokenizer.Encode(message.Text), EndId], true);
        } else {
            yield return ([.. Opening(message.Role, message.Text), EndId], false);
        }
        if (format is { AfterEnd.Length: > 0 }) {
            yield return (tokenizer.Encode(format.AfterEnd), false);
        }
    }

    /// <summary>The start of a message. The text goes along, because a line break at its beginning may join the one before it.</summary>
    private int[] Opening(string role, string text = "") => format is null ? [tokenizer.SpecialId($"<{role}>"), .. tokenizer.Encode(text)]
        : format.AfterRole is null ? [tokenizer.SpecialId(format.BeforeRole), .. tokenizer.Encode(role + format.BeforeText + text)]
        : [tokenizer.SpecialId(format.BeforeRole), .. tokenizer.Encode(role), tokenizer.SpecialId(format.AfterRole), .. tokenizer.Encode(format.BeforeText + text)];
}
