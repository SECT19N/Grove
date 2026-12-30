using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Grove.Text;

/// <summary>Prepares text in the way that a tokenizer.json file asks for (its "normalizer"), before it is cut into tokens.</summary>
sealed class TextCleaner {
    private readonly List<Func<string, string>> steps = [];

    /// <summary>Reads the steps. Unknown ones are refused, because leaving them out would give wrong tokens.</summary>
    /// <param name="normalizer">The step or the list of steps. An undefined element or null means none.</param>
    public TextCleaner(JsonElement normalizer) => Add(normalizer);

    /// <summary>Whether something is put in front of every text.</summary>
    public bool Prepends { get; private set; }

    /// <summary>Prepares a text.</summary>
    /// <param name="text">The text.</param>
    /// <returns>What the tokenizer wants to see.</returns>
    public string Clean(string text) => steps.Aggregate(text, (current, step) => step(current));

    private void Add(JsonElement step) {
        if (step.ValueKind is not JsonValueKind.Object) {
            return;
        }
        string kind = step.GetProperty("type").GetString() ?? "";
        switch (kind) {
            case "Sequence":
                foreach (JsonElement part in step.GetProperty("normalizers").EnumerateArray()) {
                    Add(part);
                }
                break;
            case "NFC":
                steps.Add(text => text.Normalize(NormalizationForm.FormC));
                break;
            case "NFD":
                steps.Add(text => text.Normalize(NormalizationForm.FormD));
                break;
            case "NFKC":
                steps.Add(text => text.Normalize(NormalizationForm.FormKC));
                break;
            case "NFKD":
                steps.Add(text => text.Normalize(NormalizationForm.FormKD));
                break;
            case "Lowercase":
                steps.Add(text => text.ToLowerInvariant());
                break;
            case "StripAccents":
                steps.Add(text => string.Concat(text.EnumerateRunes().Where(letter => Rune.GetUnicodeCategory(letter) is not UnicodeCategory.NonSpacingMark)));
                break;
            case "Strip":
                bool left = IsTrue("strip_left"), right = IsTrue("strip_right");
                steps.Add(text => left ? right ? text.Trim() : text.TrimStart() : right ? text.TrimEnd() : text);
                break;
            case "Prepend":
                string front = step.GetProperty("prepend").GetString()!;
                Prepends = true;
                steps.Add(text => text.Length is 0 ? text : front + text);
                break;
            case "Replace":
                JsonElement pattern = step.GetProperty("pattern");
                string content = step.GetProperty("content").GetString()!;
                if (pattern.TryGetProperty("String", out JsonElement plain)) {
                    string old = plain.GetString()!;
                    steps.Add(text => text.Replace(old, content, StringComparison.Ordinal));
                } else {
                    Regex regex = new(pattern.GetProperty("Regex").GetString()!, RegexOptions.CultureInvariant);
                    steps.Add(text => regex.Replace(text, _ => content));
                }
                break;
            case "Precompiled":
                steps.Add(new CharacterTable(step.GetProperty("precompiled_charsmap").GetBytesFromBase64()).Clean);
                break;
            default:
                throw new FormatException($"It prepares text with '{kind}', which is not supported.");
        }

        bool IsTrue(string name) => step.TryGetProperty(name, out JsonElement value) && value.ValueKind is JsonValueKind.True;
    }

    /// <summary>The table of SentencePiece that replaces letters, for example "ﬁ" with "fi" and wide letters with usual ones.</summary>
    /// <remarks>
    /// The file holds a search tree of 32-bit numbers (a double array, as in the library darts-clone), and after it the replacements as UTF-8 texts that end with a 0.
    /// Reading it follows the library spm_precompiled of Hugging Face (Apache License 2.0), also in that the first, shortest match counts.
    /// </remarks>
    private sealed class CharacterTable {
        const int LongestCluster = 6;

        private readonly uint[] tree;
        private readonly byte[] replacements;

        public CharacterTable(byte[] content) {
            int size = content.Length < 4 ? -1 : BinaryPrimitives.ReadInt32LittleEndian(content);
            if (size < 4 || size % 4 is not 0 || size > content.Length - 4) {
                throw new FormatException("Its table of letters is damaged.");
            }
            tree = new uint[size / 4];
            for (int i = 0; i < tree.Length; i++) {
                tree[i] = BinaryPrimitives.ReadUInt32LittleEndian(content.AsSpan(4 + 4 * i));
            }
            replacements = content[(4 + size)..];
        }

        public string Clean(string text) {
            StringBuilder result = new(text.Length);
            TextElementEnumerator clusters = StringInfo.GetTextElementEnumerator(text);
            while (clusters.MoveNext()) {
                string cluster = clusters.GetTextElement();
                // A letter with its accents is looked up as a whole first.
                if (Encoding.UTF8.GetByteCount(cluster) < LongestCluster && Find(cluster) is string whole) {
                    result.Append(whole);
                    continue;
                }
                foreach (Rune letter in cluster.EnumerateRunes()) {
                    string own = letter.ToString();
                    result.Append(Find(own) ?? own);
                }
            }
            return result.ToString();
        }

        private string? Find(string text) {
            uint place = Offset(tree[0]);
            foreach (byte value in Encoding.UTF8.GetBytes(text)) {
                place ^= value;
                if (value is 0 || place >= tree.Length || (tree[place] & 0x800000FF) != value) {
                    return null;
                }
                uint unit = tree[place];
                place ^= Offset(unit);
                if ((unit >> 8 & 1) is 1) {
                    int start = place < tree.Length ? (int) (tree[place] & 0x7FFFFFFF) : int.MaxValue;
                    if (start >= replacements.Length) {
                        throw new InvalidDataException("The table of letters of the tokenizer is damaged.");
                    }
                    int length = replacements.AsSpan(start).IndexOf((byte) 0);
                    return Encoding.UTF8.GetString(replacements, start, length < 0 ? replacements.Length - start : length);
                }
            }
            return null;
        }

        static uint Offset(uint unit) => unit >> 10 << (int) ((unit & 1 << 9) >> 6);
    }
}
