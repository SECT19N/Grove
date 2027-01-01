using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Grove.Text;

public sealed partial class JsonTokenizer {
    const string Words = @"[^\r\n\p{L}\p{N}]?\p{L}+", Rest = @" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", Endings = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";

    /// <summary>Words that are also cut where a small letter is followed by a capital one, as for GPT-4o and Phi-4 mini.</summary>
    const string Capitals = $@"[^\r\n\p{{L}}\p{{N}}]?[\p{{Lu}}\p{{Lt}}\p{{Lm}}\p{{Lo}}\p{{M}}]*[\p{{Ll}}\p{{Lm}}\p{{Lo}}\p{{M}}]+{Endings}?|[^\r\n\p{{L}}\p{{N}}]?[\p{{Lu}}\p{{Lt}}\p{{Lm}}\p{{Lo}}\p{{M}}]+[\p{{Ll}}\p{{Lm}}\p{{Lo}}\p{{M}}]*{Endings}?";

    /// <summary>Kinds of tokens in GGUF.</summary>
    private enum GgufToken { Normal = 1, Unknown, Control, Added, Unused, Byte }

    /// <summary>Makes a tokenizer from the settings of a GGUF file. Two kinds can be used: joined bytes ("gpt2"), as in Llama 3, Qwen and SmolLM2, and joined characters with "▁" for spaces ("llama"), as in Gemma and Phi-3.</summary>
    /// <param name="metadata">All settings of the file.</param>
    /// <returns>The tokenizer.</returns>
    /// <exception cref="NotSupportedException">The file follows other rules.</exception>
    public static JsonTokenizer FromGguf(IReadOnlyDictionary<string, object> metadata) {
        string kind = Text("tokenizer.ggml.model"), rules = Text("tokenizer.ggml.pre");
        if (kind is not ("gpt2" or "llama")) {
            throw new NotSupportedException($"The file has a tokenizer of the kind '{kind}'. Supported are 'gpt2', which joins bytes, and 'llama', which joins characters.");
        }
        bool joinsBytes = kind is "gpt2", isLlama3 = joinsBytes && rules is "llama-bpe" or "llama3" or "llama-v3";
        JsonObject? cutter = joinsBytes ? CutterOf(rules) : null;
        string[] tokens = [.. List("tokenizer.ggml.tokens").Cast<string>()];
        GgufToken[] kinds = [.. List("tokenizer.ggml.token_type").Select(own => (GgufToken) Convert.ToInt32(own))];
        if (kinds.Length != tokens.Length) {
            throw new InvalidDataException("The lists of tokens and of their kinds have different lengths.");
        }
        if (!joinsBytes) {
            // llama.cpp writes the spaces of added tokens as they are in a text. In a tokenizer.json they are "▁".
            tokens = [.. tokens.Zip(kinds, (token, own) => own is GgufToken.Added ? token.Replace(" ", Space) : token)];
        }
        // The same content as in a tokenizer.json, so there is one place that knows the rules.
        JsonObject vocabulary = [];
        JsonArray added = [];
        foreach ((int id, string token) in tokens.Index()) {
            vocabulary[token] = id;
            if (kinds[id] is GgufToken.Control or GgufToken.Added) {
                added.Add((JsonNode) new JsonObject { ["id"] = id, ["content"] = token, ["special"] = kinds[id] is GgufToken.Control });
            }
        }
        JsonObject model = new() { ["type"] = "BPE", ["vocab"] = vocabulary };
        JsonObject? normalizer = null;
        if (joinsBytes) {
            model["merges"] = new JsonArray([.. List("tokenizer.ggml.merges").Select(merge => (JsonNode) (string) merge)]);
            model["ignore_merges"] = isLlama3;
            normalizer = rules is "qwen2" or "olmo" ? new JsonObject { ["type"] = "NFC" } : null;
        } else {
            int unknown = Id("unknown") ?? Array.IndexOf(kinds, GgufToken.Unknown);
            model["merges"] = MergesOf(tokens, kinds, [.. List("tokenizer.ggml.scores").Select(Convert.ToSingle)]);
            model["byte_fallback"] = true;
            model["unk_token"] = unknown < 0 || unknown >= tokens.Length ? throw new InvalidDataException("The tokenizer has no token for unknown text.") : tokens[unknown];
            JsonObject spaces = new() { ["type"] = "Replace", ["pattern"] = new JsonObject { ["String"] = " " }, ["content"] = Space };
            normalizer = !Flag("tokenizer.ggml.add_space_prefix", true) ? spaces : new JsonObject { ["type"] = "Sequence", ["normalizers"] = new JsonArray(new JsonObject { ["type"] = "Prepend", ["prepend"] = Space }, spaces) };
        }
        JsonObject content = new() {
            ["added_tokens"] = added, ["normalizer"] = normalizer, ["pre_tokenizer"] = cutter, ["model"] = model,
            ["post_processor"] = Around(Flag("tokenizer.ggml.add_bos_token", !joinsBytes || isLlama3) ? Id("bos") : null, Flag("tokenizer.ggml.add_eos_token", false) ? Id("eos") : null)
        };
        try {
            using JsonDocument json = JsonDocument.Parse(content.ToJsonString());
            return new JsonTokenizer(json.RootElement, lowerCase: false);
        } catch (Exception error) when (error is KeyNotFoundException or InvalidOperationException or FormatException) {
            throw new InvalidDataException($"The tokenizer in the file cannot be read: {error.Message}", error);
        }

        string Text(string name) => metadata.GetValueOrDefault(name) as string ?? "";
        bool Flag(string name, bool usual) => metadata.GetValueOrDefault(name) as bool? ?? usual;
        int? Id(string name) => metadata.TryGetValue($"tokenizer.ggml.{name}_token_id", out object? id) ? Convert.ToInt32(id) : null;
        object[] List(string name) => metadata.GetValueOrDefault(name) as object[] ?? throw new InvalidDataException($"The file has no list '{name}'.");
    }

    /// <summary>How a text is cut into words. GGUF only holds a name for the rules.</summary>
    private static JsonObject CutterOf(string rules) {
        return rules switch {
            // llama.cpp cuts "refact" before each digit, but the published tokenizers with this name do not. It matters for signs such as "①".
            "gpt-2" or "gpt2" or "refact" or "olmo" => Bytes(true),
            "smollm" => Sequence(new JsonObject { ["type"] = "Digits", ["individual_digits"] = true }, Bytes(true)),
            "llama-bpe" or "llama3" or "llama-v3" or "dbrx" or "smaug-bpe" => Sequence(Split($@"{Endings}|{Words}|\p{{N}}{{1,3}}|{Rest}"), Bytes(false)),
            "qwen2" => Sequence(Split($@"{Endings}|{Words}|\p{{N}}|{Rest}"), Bytes(false)),
            "gpt-4o" => Sequence(Split($@"{Capitals}|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"), Bytes(false)),
            _ => throw new NotSupportedException($"The file cuts text by the rules '{rules}'. Known are gpt-2, olmo, smollm, refact, llama-bpe, dbrx, smaug-bpe, qwen2 and gpt-4o.")
        };

        static JsonObject Bytes(bool cuts) => new() { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["use_regex"] = cuts };
        static JsonObject Split(string pattern) => new() { ["type"] = "Split", ["pattern"] = new JsonObject { ["Regex"] = pattern }, ["behavior"] = "Isolated", ["invert"] = false };
        static JsonObject Sequence(params JsonNode[] steps) => new() { ["type"] = "Sequence", ["pretokenizers"] = new JsonArray(steps) };
    }

    /// <summary>Makes the list of merges, which this kind of file leaves out. Two pieces can be joined if the result is a piece too, and the best score goes first.</summary>
    /// <remarks>With equal scores, the longer first part goes first, and then the longer second one. This is the order in the published tokenizer.json files.</remarks>
    private static JsonArray MergesOf(string[] tokens, GgufToken[] kinds, float[] scores) {
        if (scores.Length != tokens.Length) {
            throw new InvalidDataException("The lists of tokens and of their scores have different lengths.");
        }
        HashSet<string> known = [.. tokens];
        List<(float Score, int Left, int Right, string Token, int Cut)> merges = [];
        foreach ((int id, string token) in tokens.Index()) {
            int length = token.EnumerateRunes().Count(), left = 0, cut = 0;
            foreach (Rune letter in token.EnumerateRunes()) {
                if (cut > 0 && known.Contains(token[..cut]) && known.Contains(token[cut..])) {
                    // Added tokens have a score of 0, better than all others. llama.cpp writes another one into the file.
                    merges.Add((kinds[id] is GgufToken.Added ? 0 : scores[id], left, length - left, token, cut));
                }
                cut += letter.Utf16SequenceLength;
                left++;
            }
        }
        return new JsonArray([.. merges.OrderByDescending(merge => merge.Score).ThenByDescending(merge => merge.Left).ThenByDescending(merge => merge.Right)
            .Select(merge => (JsonNode) new JsonArray(merge.Token[..merge.Cut], merge.Token[merge.Cut..]))]);
    }

    /// <summary>The tokens around each text.</summary>
    private static JsonObject? Around(int? start, int? end) {
        if (start is null && end is null) {
            return null;
        }
        JsonArray single = [];
        JsonObject special = [];
        Add("start", start);
        single.Add((JsonNode) new JsonObject { ["Sequence"] = new JsonObject { ["id"] = "A", ["type_id"] = 0 } });
        Add("end", end);
        return new JsonObject { ["type"] = "TemplateProcessing", ["single"] = single, ["special_tokens"] = special };

        void Add(string name, int? id) {
            if (id is int token) {
                single.Add((JsonNode) new JsonObject { ["SpecialToken"] = new JsonObject { ["id"] = name, ["type_id"] = 0 } });
                special[name] = new JsonObject { ["ids"] = new JsonArray(token) };
            }
        }
    }
}
