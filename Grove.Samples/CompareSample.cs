using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Generate;
using Grove.IO;

namespace Grove.Samples;

/// <summary>Compares a published model with the numbers that another program calculated for it.</summary>
static class CompareSample {
    /// <summary>Prints for each text how far the numbers are apart.</summary>
    /// <param name="arguments">Folder or GGUF file of the model, a safetensors file with tokens.0, scores.0 and so on, and the number type of the weights. The guide has a script that writes such a file.</param>
    public static void Run(string[] arguments) {
        if (arguments.Length < 2) {
            throw new ArgumentException("Name the folder or GGUF file of a model, and a safetensors file with the numbers to compare with.");
        }
        NumberType type = arguments.Length > 2 ? Enum.Parse<NumberType>(arguments[2], ignoreCase: true) : NumberType.Float32;
        Dictionary<string, WeightSource> reference = Safetensors.Sources(arguments[1]);
        string[] texts = [.. reference.Keys.Where(name => name.StartsWith("tokens.", StringComparison.Ordinal)).Select(name => name["tokens.".Length..])];
        if (texts.Length is 0) {
            throw new InvalidDataException($"{arguments[1]} has no tokens.0.");
        }
        bool isEncoder = reference.ContainsKey($"vectors.{texts[0]}");
        Stopwatch watch = Stopwatch.StartNew();
        Func<Tensor, Tensor> run = Load(arguments[0], type is NumberType.Float32 ? null : type, isEncoder);
        Console.WriteLine(Invariant($"Loaded as {type} in {watch.Elapsed.TotalSeconds:F0} s. Most memory so far: {Process.GetCurrentProcess().PeakWorkingSet64 / 1e9:F1} GB"));
        Console.WriteLine($"{"Text",-6}{"Tokens",8}{"Largest difference",20}{"Usual difference",18}{"Largest number",16}{(isEncoder ? "Least alike" : "Same best token"),17}");
        foreach (string text in texts) {
            Tensor tokens = reference[$"tokens.{text}"].Read();
            float[] wanted = reference[$"{(isEncoder ? "vectors" : "scores")}.{text}"].Read().ToArray(), found;
            using (Autograd.NoGrad()) {
                found = run(tokens.Reshape(1, -1)).ToArray();
            }
            if (found.Length != wanted.Length) {
                throw new InvalidDataException($"Text {text}: {wanted.Length} numbers to compare with, but the model gives {found.Length}.");
            }
            int places = tokens.Shape.Aggregate(1, (product, size) => product * size), size = found.Length / places;
            float[] apart = [.. found.Zip(wanted, (own, other) => MathF.Abs(own - other)).Order()];
            Console.WriteLine(Invariant($"{text,-6}{places,8}{apart[^1],20:G3}{apart[apart.Length / 2],18:G3}{wanted.Max(MathF.Abs),16:G4}{(isEncoder ? $"{LeastAlike():F6}" : $"{SameBest()} of {places}"),17}"));

            int SameBest() => Enumerable.Range(0, places).Count(place => Row(found, place).IndexOf(Largest(Row(found, place))) == Row(wanted, place).IndexOf(Largest(Row(wanted, place))));
            // 1 means that both vectors of a token point in the same direction.
            double LeastAlike() => Enumerable.Range(0, places).Min(place => {
                (double product, double own, double other) = (0, 0, 0);
                for (int i = place * size; i < (place + 1) * size; i++) {
                    (product, own, other) = (product + (double) found[i] * wanted[i], own + (double) found[i] * found[i], other + (double) wanted[i] * wanted[i]);
                }
                return product / Math.Sqrt(own * other);
            });
            ReadOnlySpan<float> Row(float[] all, int place) => all.AsSpan(place * size, size);
        }

        static string Invariant(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);
        static float Largest(ReadOnlySpan<float> row) {
            float best = float.NegativeInfinity;
            foreach (float value in row) {
                best = MathF.Max(best, value);
            }
            return best;
        }
    }

    static Func<Tensor, Tensor> Load(string path, NumberType? type, bool isEncoder) {
        if (isEncoder) {
            TextEncoder encoder = TextEncoder.Load(path, type);
            return tokens => encoder.Network.Encode(tokens);
        }
        LanguageModel model = File.Exists(path) ? LanguageModel.LoadGguf(path, type) : LanguageModel.Load(path, type);
        model.Network.SetTraining(false);
        return model.Network.Forward;
    }
}
