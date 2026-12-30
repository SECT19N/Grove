using System.Text;

namespace Grove.Text;

/// <summary>Cuts text into the known pieces whose scores add up to the most, as SentencePiece does for XLM-RoBERTa and T5.</summary>
/// <remarks>The method follows the unigram model of the Hugging Face tokenizers library (Apache License 2.0), so that ties and unknown letters come out the same.</remarks>
sealed class UnigramTokens {
    /// <summary>How much worse than the worst piece an unknown letter is.</summary>
    const double UnknownPenalty = 10;

    private readonly Dictionary<string, (int Id, double Score)> pieces;
    private readonly int longest;
    private readonly int unknownId;
    private readonly double unknownScore;

    /// <summary>Creates the tokenizer.</summary>
    /// <param name="scores">Score of each piece. Its place is its id.</param>
    /// <param name="unknownId">Id for letters that are in no piece.</param>
    public UnigramTokens(IReadOnlyList<(string Piece, double Score)> scores, int unknownId) {
        if (unknownId < 0 || unknownId >= scores.Count) {
            throw new FormatException("There is no token for unknown text.");
        }
        this.unknownId = unknownId;
        pieces = new Dictionary<string, (int, double)>(scores.Count);
        foreach ((int id, (string piece, double score)) in scores.Index()) {
            pieces[piece] = (id, score);
        }
        longest = scores.Max(entry => entry.Piece.Length);
        unknownScore = scores.Min(entry => entry.Score) - UnknownPenalty;
    }

    /// <summary>Finds the best way to cut a text. Neighbouring unknown letters become one token.</summary>
    /// <param name="text">The text.</param>
    /// <returns>Token ids.</returns>
    public int[] Encode(string text) {
        // For each place, the best way to get there: where its last piece starts, and the id of that piece.
        (double Score, int Start, int Id)[] best = new (double, int, int)[text.Length + 1];
        Array.Fill(best, (double.NegativeInfinity, -1, -1));
        best[0] = (0, 0, -1);
        Dictionary<string, (int Id, double Score)>.AlternateLookup<ReadOnlySpan<char>> known = pieces.GetAlternateLookup<ReadOnlySpan<char>>();
        for (int start = 0; start < text.Length;) {
            int letter = Rune.TryGetRuneAt(text, start, out Rune rune) ? rune.Utf16SequenceLength : 1;
            double score = best[start].Score;
            bool hasLetter = false;
            for (int length = letter; length <= longest && start + length <= text.Length; length++) {
                if (known.TryGetValue(text.AsSpan(start, length), out (int Id, double Score) piece)) {
                    Offer(start + length, score + piece.Score, start, piece.Id);
                    hasLetter |= length == letter;
                }
            }
            if (!hasLetter) {
                Offer(start + letter, score + unknownScore, start, unknownId);
            }
            start += letter;
        }
        List<int> found = [];
        for (int end = text.Length; end > 0; end = best[end].Start) {
            if (best[end].Id != unknownId || found.Count is 0 || found[^1] != unknownId) {
                found.Add(best[end].Id);
            }
        }
        found.Reverse();
        return [.. found];

        void Offer(int end, double score, int start, int id) {
            if (score > best[end].Score) {
                best[end] = (score, start, id);
            }
        }
    }
}
