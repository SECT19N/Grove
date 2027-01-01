using System.Text;
using System.Text.RegularExpressions;

namespace Grove.Generate.Tests;

/// <summary>Writes GGUF files the way llama.cpp does, from weights with their published names.</summary>
internal static class GgufFiles {
    /// <summary>Writes a file with 32-bit numbers.</summary>
    /// <param name="path">File to write.</param>
    /// <param name="kind">Family in GGUF.</param>
    /// <param name="settings">Settings with their full names: whole numbers, floats, texts, yes or no, or arrays of these.</param>
    /// <param name="tensors">Weights with their published names.</param>
    /// <param name="heads">Number of query heads.</param>
    /// <param name="groups">Number of key heads.</param>
    /// <param name="own">Weights that only GGUF has.</param>
    public static void Write(string path, string kind, Dictionary<string, object> settings, IReadOnlyDictionary<string, Tensor> tensors, int heads, int groups, Dictionary<string, Tensor>? own = null) {
        tensors = WithJoinedExperts(tensors);
        List<(string Name, Tensor Value)> weights = [.. tensors.Where(entry => !entry.Key.EndsWith(".attn.bias")).Select(entry => (NameOf(kind, entry.Key), Changed(kind, entry.Key, entry.Value, heads, groups)))];
        weights.AddRange(own?.Select(entry => (entry.Key, entry.Value)) ?? []);
        using BinaryWriter writer = new(File.Create(path));
        writer.Write("GGUF"u8);
        writer.Write(3u);
        writer.Write((ulong) weights.Count);
        writer.Write((ulong) settings.Count + 1);
        WriteSetting("general.architecture", kind);
        foreach ((string name, object value) in settings) {
            WriteSetting(name, value);
        }
        ulong offset = 0;
        foreach ((string name, Tensor value) in weights) {
            WriteText(name);
            writer.Write((uint) value.Rank);
            foreach (int size in value.Shape.Reverse()) {
                writer.Write((ulong) size);
            }
            writer.Write(0u);
            writer.Write(offset);
            offset += (ulong) (value.ToArray().Length * 4 + 31) / 32 * 32;
        }
        foreach ((_, Tensor value) in weights) {
            writer.Write(new byte[(32 - writer.BaseStream.Position % 32) % 32]);
            Array.ForEach(value.ToArray(), writer.Write);
        }

        void WriteSetting(string name, object value) {
            WriteText(name);
            writer.Write(TypeOf(value));
            if (value is Array { Length: var count } list) {
                writer.Write(list is string[] ? 8u : list is float[] ? 6u : list is bool[] ? 7u : 5u);
                writer.Write((ulong) count);
                foreach (object entry in list) {
                    WriteValue(entry);
                }
            } else {
                WriteValue(value);
            }
        }

        void WriteValue(object value) {
            switch (value) {
                case int number: writer.Write(number); break;
                case float number: writer.Write(number); break;
                case bool flag: writer.Write(flag); break;
                case string text: WriteText(text); break;
                default: throw new ArgumentException(value.GetType().Name);
            }
        }

        void WriteText(string text) {
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            writer.Write((ulong) bytes.Length);
            writer.Write(bytes);
        }
    }

    /// <summary>One weight for all experts of a layer, [experts, outputs, inputs].</summary>
    static Dictionary<string, Tensor> WithJoinedExperts(IReadOnlyDictionary<string, Tensor> tensors) {
        Dictionary<string, Tensor> result = tensors.Where(entry => !entry.Key.Contains(".experts.")).ToDictionary();
        foreach (IGrouping<string, KeyValuePair<string, Tensor>> group in tensors.Where(entry => entry.Key.Contains(".experts.")).GroupBy(entry => Regex.Replace(entry.Key, "experts\\.\\d+", "experts"))) {
            result[group.Key] = Tensor.Cat(0, [.. group.OrderBy(entry => int.Parse(Regex.Match(entry.Key, "experts\\.(\\d+)").Groups[1].Value)).Select(entry => entry.Value.Unsqueeze(0))]);
        }
        return result;
    }

    static uint TypeOf(object value) => value switch { int => 5, float => 6, bool => 7, string => 8, Array => 9, _ => throw new ArgumentException(value.GetType().Name) };

    static string NameOf(string kind, string name) {
        (string, string)[] names = kind is "gpt2" ? [("^transformer\\.", ""), ("^wte", "token_embd"), ("^wpe", "position_embd"), ("^ln_f", "output_norm"), ("^h\\.", "blk."), ("ln_1", "attn_norm"), ("ln_2", "ffn_norm"),
                ("attn\\.c_attn", "attn_qkv"), ("attn\\.c_proj", "attn_output"), ("mlp\\.c_fc", "ffn_up"), ("mlp\\.c_proj", "ffn_down")]
            : [("^model\\.embed_tokens", "token_embd"), ("^model\\.norm", "output_norm"), ("^lm_head", "output"), ("^model\\.layers", "blk"), ("input_layernorm", "attn_norm"), ("pre_feedforward_layernorm", "ffn_norm"),
                ("post_attention_layernorm", kind is "gemma2" or "gemma3" or "olmo2" ? "post_attention_norm" : "ffn_norm"), ("post_feedforward_layernorm", "post_ffw_norm"), ("self_attn\\.([qk])_norm", "attn_$1_norm"),
                ("self_attn\\.(q|k|v|qkv)_proj", "attn_$1"), ("self_attn\\.o_proj", "attn_output"), ("mlp\\.gate_up_proj", "ffn_up"), ("mlp\\.(gate|up|down)_proj", "ffn_$1"), ("mlp\\.gate\\.", "ffn_gate_inp."), ("mlp\\.experts\\.(gate|up|down)_proj", "ffn_$1_exps")];
        return names.Aggregate(name, (text, pair) => Regex.Replace(text, pair.Item1, pair.Item2));
    }

    /// <summary>What llama.cpp changes: it adds 1 to the norms of Gemma, turns the matrices of GPT-2, and rearranges queries and keys of Llama and its closest relatives.</summary>
    static Tensor Changed(string kind, string name, Tensor value, int heads, int groups) {
        if (kind is "gemma2" or "gemma3" && name.EndsWith("norm.weight") || kind is "gpt2" && Regex.IsMatch(name, "\\.c_.*weight$")) {
            return kind is "gpt2" ? value.T : value + 1f;
        }
        int parts = kind is not ("llama" or "granite" or "smollm3" or "mistral3") ? 0 : name.EndsWith("q_proj.weight") ? heads : name.EndsWith("k_proj.weight") ? groups : 0;
        if (parts is 0) {
            return value;
        }
        // Row 0 of a head stays, then comes the first row of its second half, and so on.
        int width = value.Size(1), head = value.Size(0) / parts;
        float[] source = value.ToArray(), turned = new float[source.Length];
        for (int row = 0; row < value.Size(0); row++) {
            int place = row % head, target = row / head * head + (place < head / 2 ? 2 * place : 2 * (place - head / 2) + 1);
            source.AsSpan(row * width, width).CopyTo(turned.AsSpan(target * width));
        }
        return Tensor.FromArray(turned, value.Shape);
    }
}
