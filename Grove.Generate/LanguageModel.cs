using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>A published language model with its tokenizer, ready to write or to be trained further.</summary>
/// <remarks>
/// <para>Use it to chat or to write with a published model on your own computer. It also is the starting point for teaching one new facts with <c>Adapters</c>.</para>
/// <para>It reads Llama, Mistral, Qwen 2, 2.5 and 3 (also with experts), SmolLM2 and 3, Gemma 2 and 3 (text), Phi-3, Phi-4 mini, OLMo 2 and 3, OLMoE, Ministral 3 (text), Granite 3 and GPT-2. They lie in a folder with config.json, tokenizer.json and safetensors files, as on Hugging Face. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="LanguageModel" /></example>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="PictureQuestions" /></example>
public sealed partial class LanguageModel {
    private readonly ConditionalWeakTable<Tensor, Tensor> known = [];
    private readonly PictureMarks? marks;

    private LanguageModel(Gpt network, JsonTokenizer tokenizer, ChatTemplate? chat, int[] stopTokens, PictureReader? pictures, PictureMarks? marks) {
        Network = network;
        Tokenizer = tokenizer;
        Chat = chat;
        StopTokens = stopTokens;
        Pictures = pictures;
        this.marks = marks;
    }

    /// <summary>The network. Train it like any other.</summary>
    public Gpt Network { get; }

    /// <summary>The network that turns pictures into vectors for <see cref="Network"/>, or null if the model only reads texts.</summary>
    public PictureReader? Pictures { get; }

    /// <summary>Turns text into tokens.</summary>
    public JsonTokenizer Tokenizer { get; }

    /// <summary>Writes conversations the way the model knows them, or null if its tokenizer has no known marks for messages.</summary>
    public ChatTemplate? Chat { get; }

    /// <summary>Tokens after which the model has nothing more to say.</summary>
    public IReadOnlyList<int> StopTokens { get; }

    /// <summary>Loads a model.</summary>
    /// <param name="folder">Folder with config.json, tokenizer.json and one or several safetensors files.</param>
    /// <param name="type">Number type to keep the weights in, or null for 32-bit floats. Smaller types save memory, and only the parts around them can still be trained, for example with LoRA.</param>
    /// <param name="scaling">Recipe to stretch the positions with, instead of that of the file, or null. With it, a model can read longer texts than it was made for.</param>
    /// <param name="maxLength">Longest text, or null for what the recipe or the file says.</param>
    /// <returns>The model.</returns>
    public static LanguageModel Load(string folder, NumberType? type = null, RotaryScaling? scaling = null, int? maxLength = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = Read(configPath);
        DecoderPlan plan = ReadPlan(config.RootElement, configPath, scaling, maxLength);
        Gpt network = CreateNetwork(plan, type);
        Dictionary<string, WeightSource> tensors = Tensors(folder);
        WeightMap.Load(plan.Prepare?.Invoke(tensors) ?? tensors, network, plan.Rename, folder, outputsFirst: true);
        PictureReader? pictures = plan.Pictures is null ? null : CreatePictures(plan.Pictures, plan.Options.Features, type);
        pictures?.Load(tensors, folder);
        JsonTokenizer tokenizer = JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json"));
        // The template is a small program. Only the usual instructions are of interest, and they stand in it as plain text.
        string settings = Path.Combine(folder, "tokenizer_config.json");
        using JsonDocument? json = File.Exists(settings) ? Read(settings) : null;
        string own = Path.Combine(folder, "chat_template.jinja");            // newer models keep it in a file of its own
        string? template = json is not null && json.RootElement.TryGetProperty("chat_template", out JsonElement inside) && inside.ValueKind is JsonValueKind.String ? inside.GetString() : File.Exists(own) ? File.ReadAllText(own) : null;
        return Create(network, tokenizer, template, Stops(folder, config.RootElement), pictures, plan.Pictures?.Marks);
    }

    /// <summary>Loads a model from a GGUF file, the format of llama.cpp. It holds the settings, the tokenizer and the weights.</summary>
    /// <param name="path">File to read. The same families are supported as for <see cref="Load"/>.</param>
    /// <param name="type">Number type for the weights, or null for 32-bit floats. The packed numbers of the file are unpacked first, so packing them again loses a little.</param>
    /// <param name="scaling">Recipe to stretch the positions with, instead of that of the file, or null. With it, a model can read longer texts than it was made for.</param>
    /// <param name="maxLength">Longest text, or null for what the recipe or the file says.</param>
    /// <returns>The model.</returns>
    public static LanguageModel LoadGguf(string path, NumberType? type = null, RotaryScaling? scaling = null, int? maxLength = null) {
        using GgufFile file = new(path);
        GgufSettings settings = new(file, path);
        if (!GgufFamilies.All.TryGetValue(settings.Kind, out GgufFamily? family)) {
            throw new NotSupportedException($"{path} holds a model of the type '{settings.Kind}'. Supported are {string.Join(", ", GgufFamilies.All.Keys.Order(StringComparer.Ordinal))}.");
        }
        using JsonDocument config = JsonDocument.Parse(GgufFamilies.Config(settings, family, path).ToJsonString());
        DecoderPlan plan = ReadPlan(config.RootElement, path, scaling, maxLength);
        Gpt network = CreateNetwork(plan, type);
        Dictionary<string, WeightSource> tensors = GgufFamilies.Weights(settings, family);
        WeightMap.Load(plan.Prepare?.Invoke(tensors) ?? tensors, network, plan.Rename, path, outputsFirst: true);
        return Create(network, JsonTokenizer.FromGguf(file.Metadata), file.Metadata.GetValueOrDefault("tokenizer.chat_template") as string,
                      new[] { "eos", "eot" }.Select(name => file.Metadata.GetValueOrDefault($"tokenizer.ggml.{name}_token_id")).OfType<object>().Select(Convert.ToInt32));
    }

    /// <summary>Weights are created only to be replaced. One token is enough for that. They are packed at once, and so are the real ones as they arrive.</summary>
    static Gpt CreateNetwork(DecoderPlan plan, NumberType? type) => Compression.CreateEmpty(type, name => !name.EndsWith(".scale", StringComparison.Ordinal) && !name.EndsWith("Bias", StringComparison.Ordinal) && !name.EndsWith("routerWeights", StringComparison.Ordinal), () => {
        Gpt network = plan.CreateNetwork();
        network.Build(Tensor.Zeros(1, 1));
        return network;
    });

    static PictureReader CreatePictures(PicturePlan plan, int features, NumberType? type)
        => Compression.CreateEmpty(type, name => !name.EndsWith(".scale", StringComparison.Ordinal) && !name.EndsWith(".shift", StringComparison.Ordinal) && !name.EndsWith("ias", StringComparison.Ordinal) && !name.EndsWith("positions.table", StringComparison.Ordinal), () => {
            PictureReader network = new(plan.Options, plan.Marks.Count, features);
            network.BuildQuickly();
            return network;
        });

    static LanguageModel Create(Gpt network, JsonTokenizer tokenizer, string? template, IEnumerable<int> stops, PictureReader? pictures = null, PictureMarks? marks = null) {
        stops = [.. stops];
        ChatFormat? format = FindFormat(tokenizer, template, stops);
        format = format is null || marks is null ? format : format with { Pictures = marks };
        ChatTemplate? chat = format is null ? null : new ChatTemplate(tokenizer, format);
        return new LanguageModel(network, tokenizer, chat, [.. stops.Concat(chat is null ? [] : [chat.EndId]).Distinct()], pictures, marks);
    }

    /// <summary>Answers a conversation, piece by piece.</summary>
    /// <param name="messages">The conversation so far. The last message is usually from the user.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens, or null for the defaults.</param>
    /// <returns>Pieces of the answer as soon as they are known.</returns>
    public IEnumerable<string> Answer(IEnumerable<ChatMessage> messages, Random random, GenerationOptions? options = null) {
        ChatMessage[] all = [.. messages];
        return Write((Chat ?? throw new InvalidOperationException("This model knows no marks for messages. Use Continue instead.")).Encode(all), random, options, isNewText: true, [.. all.SelectMany(message => message.Images)]);
    }

    /// <summary>Turns a picture into vectors for the language model. <see cref="Answer"/> does it by itself. Call it earlier if there is time before the question.</summary>
    /// <param name="image">Picture with three colors from 0 to 1, [3, height, width]. It is brought to the size that the model needs, which changes its proportions.</param>
    /// <returns>Vectors shaped [count, features]. They are remembered as long as the tensor of the picture is in use, so later questions about it are quick.</returns>
    public Tensor ReadPicture(Tensor image) {
        if (Pictures is null) {
            throw new NotSupportedException("This model cannot see pictures.");
        }
        if (image.Shape is not [3, > 0, > 0]) {
            throw new ArgumentException($"A picture must be shaped [3, height, width], not [{string.Join(", ", image.Shape)}]. ImageFile.Read(path, 3) gives this shape.", nameof(image));
        }
        return known.GetValue(image, _ => {
            using IDisposable pause = Autograd.NoGrad();
            return Pictures.Forward(new Compose(new Resize(Pictures.ImageSize, Pictures.ImageSize)).Apply(image, new Random(0)).Unsqueeze(0)).Squeeze(0);
        });
    }

    /// <summary>Continues a text, piece by piece.</summary>
    /// <param name="text">Start of the text.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens, or null for the defaults.</param>
    /// <returns>Pieces of the new text as soon as they are known.</returns>
    public IEnumerable<string> Continue(string text, Random random, GenerationOptions? options = null) => Write([.. Tokenizer.StartIds, .. Tokenizer.Encode(text)], random, options, isNewText: false);

    /// <param name="prompt">Tokens before the new ones.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens.</param>
    /// <param name="isNewText">The new tokens start a text of their own, so the space that some tokenizers put in front of a text is not part of it.</param>
    /// <param name="images">Pictures in the order in which their marks stand in the prompt.</param>
    private IEnumerable<string> Write(int[] prompt, Random random, GenerationOptions? options, bool isNewText, Tensor[]? images = null) {
        const char Broken = '\uFFFD';
        const int LongestCharacter = 4;
        options ??= new GenerationOptions();
        List<int> waiting = [];
        InsertedVectors[] inserted = images is null or { Length: 0 } ? [] : [.. prompt.Index().Where(entry => entry.Index > 0 && entry.Item == marks!.Token && prompt[entry.Index - 1] == marks.Beginning)
            .Zip(images, (entry, image) => new InsertedVectors(entry.Index, ReadPicture(image)))];
        foreach (int token in Generator.Stream(Network, prompt, random, options with { StopTokens = [.. options.StopTokens, .. StopTokens] }, inserted)) {
            waiting.Add(token);
            string piece = Decode();
            // A character of several bytes can be spread over several tokens.
            if (!piece.EndsWith(Broken) || waiting.Count >= LongestCharacter) {
                waiting.Clear();
                isNewText = false;
                yield return piece;
            }
        }
        if (waiting.Count > 0) {
            yield return Decode();
        }

        string Decode() => isNewText ? Tokenizer.Decode(waiting) : Tokenizer.DecodePiece(waiting);
    }

    /// <summary>Finds out how to build a published model.</summary>
    /// <param name="config">Content of config.json.</param>
    /// <param name="source">Where it comes from, for error messages.</param>
    /// <returns>The plan.</returns>
    static DecoderPlan ReadPlan(JsonElement config, string source, RotaryScaling? scaling, int? maxLength) {
        ModelSettings settings = new(config, source);
        DecoderPlan plan = settings.Choose(DecoderFamilies.All)(settings);
        settings.Refuse(plan.Options.BothDirections, "attention in both directions (use_bidirectional_attention). Such a model cannot write, but TextEncoder can load it");
        settings.Check();
        return plan with { Options = RotaryRecipes.Stretch(plan.Options, plan.IsModern, scaling, maxLength) };
    }

    /// <summary>Reads all weights. Large models are spread over several files, and an index names them.</summary>
    internal static Dictionary<string, WeightSource> Tensors(string folder) {
        Dictionary<string, WeightSource> all = [];
        foreach (string file in WeightFiles(folder)) {
            foreach ((string name, WeightSource value) in Safetensors.Sources(file)) {
                all[name] = value;
            }
        }
        return all;
    }

    /// <summary>The files that hold the weights. Large models have several.</summary>
    internal static string[] WeightFiles(string folder) {
        string single = Path.Combine(folder, "model.safetensors"), index = single + ".index.json";
        if (!File.Exists(index)) {
            return [single];
        }
        using JsonDocument parts = Read(index);
        string[] files = [.. parts.RootElement.GetProperty("weight_map").EnumerateObject().Select(entry => entry.Value.GetString()!).Distinct()];
        return Array.Find(files, part => part != Path.GetFileName(part)) is string outside ? throw new InvalidDataException($"{index} names a file outside its folder: {outside}.")
            : Array.ConvertAll(files, part => Path.Combine(folder, part));
    }

    static ChatFormat? FindFormat(JsonTokenizer tokenizer, string? template, IEnumerable<int> stops) {
        // Later versions of Mistral have the same tokens, but write no space after them or have others for instructions.
        if (tokenizer.HasSpecial("[INST]") && tokenizer.HasSpecial("[/INST]")) {
            return (template is null || template.Contains("[INST] ")) && !tokenizer.HasSpecial("[SYSTEM_PROMPT]") ? ChatFormat.Mistral : null;
        }
        if (tokenizer.HasSpecial("<|start_header_id|>") && tokenizer.HasSpecial("<|eot_id|>")) {
            return ChatFormat.Llama3;
        }
        if (tokenizer.HasSpecial("<start_of_turn>") && tokenizer.HasSpecial("<end_of_turn>") && tokenizer.HasSpecial("<bos>")) {
            return ChatFormat.Gemma;
        }
        if (tokenizer.HasSpecial("<|start_of_role|>") && tokenizer.HasSpecial("<|end_of_role|>")) {
            return ChatFormat.Granite;
        }
        if (tokenizer.HasSpecial("<|user|>") && tokenizer.HasSpecial("<|assistant|>") && tokenizer.HasSpecial("<|end|>")) {
            return ChatFormat.Phi3;
        }
        // OLMo 2 also has the tokens of ChatML, but its template does not use them.
        if (template is not null && template.Contains("<|user|>") && !template.Contains("<|im_start|>")) {
            // OLMoE has the token of OLMo 2 as well, but ends its texts with another one, and starts them with it too.
            string?[] ends = [.. stops.Select(tokenizer.SpecialName).Where(name => name is not null)];
            string end = ends.Length is 0 || ends.Contains(ChatFormat.Olmo2.End) ? ChatFormat.Olmo2.End : ends[0]!;
            return tokenizer.HasSpecial(end) && !tokenizer.HasSpecial("<|user|>") ? ChatFormat.Olmo2 with { Beginning = end, End = end } : null;
        }
        if (!tokenizer.HasSpecial("<|im_start|>") || !tokenizer.HasSpecial("<|im_end|>")) {
            return null;
        }
        return ChatFormat.ChatMl(template is not null && UsualSystem().Match(template) is { Success: true } match ? match.Groups[1].Value : null);
    }

    [GeneratedRegex(@"<\|im_start\|>system(?:\n|\\n)([^<{']+)<\|im_end\|>")]
    private static partial Regex UsualSystem();

    /// <summary>End tokens from the settings for generating, or else from those of the model. There may be one or several.</summary>
    static IEnumerable<int> Stops(string folder, JsonElement config) {
        string path = Path.Combine(folder, "generation_config.json");
        using JsonDocument? own = File.Exists(path) ? Read(path) : null;
        JsonElement ends = own is not null && own.RootElement.TryGetProperty("eos_token_id", out JsonElement found) || config.TryGetProperty("eos_token_id", out found) ? found : default;
        return ends.ValueKind switch {
            JsonValueKind.Number => [ends.GetInt32()],
            JsonValueKind.Array => [.. ends.EnumerateArray().Select(end => end.GetInt32())],
            _ => []
        };
    }

    internal static JsonDocument Read(string path) {
        try {
            return JsonDocument.Parse(File.ReadAllBytes(path));
        } catch (JsonException error) {
            throw new InvalidDataException($"{path} is damaged: {error.Message}", error);
        }
    }
}
