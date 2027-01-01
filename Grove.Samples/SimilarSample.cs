using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Generate;
using Grove.Search;

namespace Grove.Samples;

/// <summary>Searches in sentences by meaning instead of by words.</summary>
static class SimilarSample {
    static readonly string[] Sentences = [
        "The trains are late again because of the snow.", "She baked a cake for her brother's birthday.", "The company lost a lot of money last year.", "My laptop does not turn on anymore.",
        "A fox crossed the garden at night.", "The concert was sold out within minutes.", "He broke his leg while skiing.", "Tomatoes need a lot of sun.", "The new law will be discussed in parliament on Monday.", "They moved to a smaller flat near the sea."
    ];

    /// <summary>Shows the sentences that fit a question best.</summary>
    /// <param name="arguments">A question, and a text file with one sentence per line. Both optional. The vectors of the file are kept next to it, so only new lines are read the next time. With "words" as one of them, it also searches by words and joins both. With "sort", a second model reads the best finds again together with the question.</param>
    public static void Run(string[] arguments) {
        bool sorts = arguments.Contains("sort"), usesWords = arguments.Contains("words");
        arguments = [.. arguments.Where(argument => argument is not ("sort" or "words"))];
        string[] questions = arguments.Length > 0 ? [arguments[0]] : ["animals", "problems with a computer", "I hurt myself during a holiday", "public transport in winter"];
        string[] sentences = arguments.Length > 1 ? [.. File.ReadLines(arguments[1]).Where(line => !string.IsNullOrWhiteSpace(line))] : Sentences;
        TextEncoder encoder = TextEncoder.Load(MiniLm());
        TextScorer? scorer = sorts ? TextScorer.Load(Reranker()) : null;
        Stopwatch watch = Stopwatch.StartNew();
        VectorIndex index = Read(sentences, encoder, arguments.Length > 1 ? arguments[1] + ".index" : Path.Combine(Download.DefaultFolder("models"), "similar.index"), out int added);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{added} new sentences read in {watch.Elapsed.TotalMilliseconds:F0} ms, {index.Count} in the index\n"));
        WordIndex? words = usesWords ? new WordIndex() : null;
        words?.Add([.. index.Ids.Select(index.TextOf)], [.. index.Ids]);
        IReadOnlyList<IReadOnlyList<SearchHit>> all = index.SearchAll(encoder.Embed(questions), sorts || usesWords ? 20 : 2);
        foreach ((string text, IReadOnlyList<SearchHit> near) in questions.Zip(all)) {
            Console.WriteLine(text);
            IReadOnlyList<SearchHit> found = words is null ? near : SearchHits.Combine(20, near, words.Search(text, 20));
            IEnumerable<(float Score, string Sentence)> best = scorer is null ? found.Select(result => (result.Score, result.Text))
                : scorer.Score(text, [.. found.Select(result => result.Text)]).Zip(found.Select(result => result.Text)).OrderByDescending(entry => entry.First);
            foreach ((float score, string sentence) in best.Take(2)) {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {score:F2}  {sentence}"));
            }
        }
    }

    /// <summary>Loads the index of an earlier run, adds the sentences that are new, and removes those that are gone.</summary>
    static VectorIndex Read(string[] sentences, TextEncoder encoder, string path, out int added) {
        VectorIndex index = File.Exists(path) ? VectorIndex.Load(path) : new VectorIndex(encoder.Embed(["a"]).Size(1));
        HashSet<string> wanted = [.. sentences];
        foreach (int id in index.Ids.Where(id => !wanted.Remove(index.TextOf(id))).ToArray()) {
            index.Remove(id);
        }
        string[] missing = [.. wanted];
        if (missing.Length > 0) {
            index.Add(missing, encoder.Embed(missing));
        }
        index.Save(path);
        added = missing.Length;
        return index;
    }

    /// <summary>ms-marco-MiniLM-L6-v2 (Apache 2.0), 91 MB.</summary>
    static string Reranker() {
        string folder = Path.Combine(Download.DefaultFolder("models"), "ms-marco-MiniLM-L6-v2");
        foreach ((string file, string checksum) in new[] {
            ("config.json", "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc"), ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
            ("model.safetensors", "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae")
        }) {
            Download.Fetch(folder, "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/main/" + file, checksum, allowed: true);
        }
        return folder;
    }

    /// <summary>all-MiniLM-L6-v2 (Apache 2.0), 91 MB.</summary>
    internal static string MiniLm() {
        const string Address = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/";
        string folder = Path.Combine(Download.DefaultFolder("models"), "all-MiniLM-L6-v2");
        foreach ((string file, string checksum) in new[] {
            ("config.json", "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41"), ("modules.json", "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf"),
            ("sentence_bert_config.json", "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7"), ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
            ("model.safetensors", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db")
        }) {
            Download.Fetch(folder, Address + file, checksum, allowed: true);
        }
        Download.Fetch(Path.Combine(folder, "1_Pooling"), Address + "1_Pooling/config.json", "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23", allowed: true);
        return folder;
    }
}
