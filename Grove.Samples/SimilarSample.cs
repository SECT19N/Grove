using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Generate;

namespace Grove.Samples;

/// <summary>Searches in sentences by meaning instead of by words.</summary>
static class SimilarSample {
    static readonly string[] Sentences = [
        "The trains are late again because of the snow.", "She baked a cake for her brother's birthday.", "The company lost a lot of money last year.", "My laptop does not turn on anymore.",
        "A fox crossed the garden at night.", "The concert was sold out within minutes.", "He broke his leg while skiing.", "Tomatoes need a lot of sun.", "The new law will be discussed in parliament on Monday.", "They moved to a smaller flat near the sea."
    ];

    /// <summary>Shows the sentences that fit a question best.</summary>
    /// <param name="arguments">A question, and a text file with one sentence per line. Both optional. With "sort" as one of them, a second model reads the best finds again together with the question.</param>
    public static void Run(string[] arguments) {
        bool sorts = arguments.Contains("sort");
        arguments = [.. arguments.Where(argument => argument is not "sort")];
        string[] questions = arguments.Length > 0 ? [arguments[0]] : ["animals", "problems with a computer", "I hurt myself during a holiday", "public transport in winter"];
        string[] sentences = arguments.Length > 1 ? [.. File.ReadLines(arguments[1]).Where(line => !string.IsNullOrWhiteSpace(line))] : Sentences;
        TextEncoder encoder = TextEncoder.Load(MiniLm());
        TextScorer? scorer = sorts ? TextScorer.Load(Reranker()) : null;
        Stopwatch watch = Stopwatch.StartNew();
        Tensor vectors = encoder.Embed(sentences);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{sentences.Length} sentences read in {watch.Elapsed.TotalMilliseconds:F0} ms\n"));
        float[][] scores = [.. TextEncoder.Similarity(encoder.Embed(questions), vectors).ToArray().Chunk(sentences.Length)];
        foreach ((int question, string text) in questions.Index()) {
            Console.WriteLine(text);
            IEnumerable<(float Score, string Sentence)> best = scores[question].Zip(sentences).OrderByDescending(entry => entry.First).Take(sorts ? 20 : 2);
            if (scorer is not null) {
                string[] found = [.. best.Select(entry => entry.Sentence)];
                best = scorer.Score(text, found).Zip(found).OrderByDescending(entry => entry.First).Take(2);
            }
            foreach ((float score, string sentence) in best) {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {score:F2}  {sentence}"));
            }
        }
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
