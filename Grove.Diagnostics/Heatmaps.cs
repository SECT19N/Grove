using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

/// <summary>Shows where a vision model looks. It works on one image at a time and leaves the model and its gradients as they were.</summary>
/// <remarks>
/// <para>For convolutional networks, start with <c>GradCam</c>. For transformers, start with <c>Occlusion</c>, which works with every model, because <c>GradCam</c> often misses there. <c>IntegratedGradients</c> shows single pixels.
/// <c>AttentionRollout</c> is quick, but only for transformers, and it does not know about classes.</para>
/// <para>A heatmap shows what influenced a score. It does not prove that the model has a good reason. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Heatmaps" /></example>
public static class Heatmaps {
    /// <summary>Finds the regions that raised the score of a class (Grad-CAM). It needs one run and one backward pass. For transformers it is unreliable, so compare it with <c>Occlusion</c>.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="layer">Name of the layer whose output is read, such as "stage3", or null to choose it. Earlier layers give finer but less meaningful maps.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap GradCam(Module model, Tensor image, int? classId = null, string? layer = null) {
        ClassScore score = new(model, classId);
        return GradCam(model, image, score.Of, layer) with { ClassId = score.ClassId };
    }

    /// <summary>Finds the regions that raised any score (Grad-CAM), for models with other outputs than one score per class.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap GradCam(Module model, Tensor image, Func<Tensor, Tensor> score, string? layer = null) {
        CheckRecording();
        image = OneImage(image);
        return Evaluate(model, () => {
            List<ModuleCall> calls = [];
            Tensor result;
            using (model.Watch(calls.Add)) {
                result = One(score(image.TrackGradient()));             // tracked, so that it also works with frozen weights
            }
            Tensor seen = layer is null ? ChooseLayer(model, calls) : Named(calls, layer);
            using IDisposable pause = Autograd.NoGrad();
            (Tensor features, Tensor slopes) = (ToGrid(seen, calls), ToGrid(result.GradientsOf(seen)[0], calls));
            if (Array.TrueForAll(slopes.ToArray(), value => value is 0)) {      // a class token in front may still have a slope
                throw new InvalidOperationException("The score does not depend on the layer that was read. Name another one with 'layer', or use Occlusion.");
            }
            Tensor importance = slopes.Mean(-1, keepDim: true).Mean(-2, keepDim: true);
            Tensor map = (features * importance).Sum(0).Maximum(Tensor.Zeros(1));
            return new Heatmap(Resize(map, image.Size(2), image.Size(3)), result.Item());
        });
    }

    /// <summary>Follows the attention of a transformer from its answer back to the patches, through all layers (attention rollout). It shows where information came from, but not for which class.</summary>
    /// <param name="model">Transformer with a <see cref="PatchEmbedding"/> and <see cref="TransformerEncoderLayer"/> layers.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <returns>The map. The numbers are shares of the whole attention.</returns>
    public static Heatmap AttentionRollout(Module model, Tensor image) => AttentionRollout(model, image, model.Forward);

    /// <summary>Follows the attention of a transformer that is part of a larger model, such as the image half of SigLIP.</summary>
    /// <param name="model">Model with a <see cref="PatchEmbedding"/> and <see cref="TransformerEncoderLayer"/> layers.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="run">Runs the part that sees the image, such as <c>model.EmbedImages</c>. Its result is not used.</param>
    /// <returns>The map. The numbers are shares of the whole attention.</returns>
    public static Heatmap AttentionRollout(Module model, Tensor image, Func<Tensor, Tensor> run) {
        image = OneImage(image);
        return Evaluate(model, () => {
            using IDisposable pause = Autograd.NoGrad();
            List<ModuleCall> calls = [];
            List<(string Name, Tensor Weights)> looks = [];
            List<IDisposable> watching = [model.Watch(calls.Add)];
            try {
                foreach ((string name, Module module) in Walk(model, "")) {
                    if (module is MultiHeadAttention attention) {
                        watching.Add(attention.WatchWeights(weights => looks.Add((name, weights))));
                    }
                }
                run(image);
            } finally {
                watching.ForEach(watcher => watcher.Dispose());
            }
            List<ModuleCall> layers = EncoderCalls(calls);
            if (layers.Count is 0) {
                throw new ArgumentException("The model has no transformer layers that look at patches of an image. Use GradCam or Occlusion.", nameof(model));
            }
            HashSet<string> names = [.. layers.Select(layer => $"{layer.Name}.attention".TrimStart('.'))];
            (int rows, int columns) = Grid(calls)!.Value;
            int tokens = layers[0].Input.Size(1), patches = rows * columns;
            Tensor flow = Tensor.Eye(tokens);
            Tensor? pooling = null;
            string scope = Scope(calls);
            foreach ((string name, Tensor weights) in looks) {
                Tensor shares = weights.Mean(1).Squeeze(0);             // the mean of all heads
                if (names.Contains(name)) {
                    flow = ((shares + Tensor.Eye(tokens)) / 2f).MatMul(flow);       // the shortcut around the attention keeps each token
                } else if (IsInside(name, scope) && shares.Size(0) is 1 && shares.Size(1) == tokens) {
                    pooling = shares;
                }
            }
            // The answer is read by a pooling query, from a class token in front, or from the mean of all patches.
            Tensor read = pooling is not null ? pooling.MatMul(flow) : tokens > patches ? flow.Slice(0, 0, 1) : flow.Mean(0, keepDim: true);
            return new Heatmap(Resize(read.Slice(1, tokens - patches, tokens).Reshape(rows, columns), image.Size(2), image.Size(3)));
        });
    }

    /// <summary>Finds the pixels that raised or lowered the score of a class, on the way from an empty image to the real one (integrated gradients). It needs one run and one backward pass per step.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score.</param>
    /// <param name="steps">Points on the way. More are more exact and take longer.</param>
    /// <param name="baseline">The empty image in the shape of the real one, or null for black. Pixels that are equal in both count nothing, so give another one if black matters.</param>
    /// <returns>The map. Its sum is about the score of the image minus the score of the baseline.</returns>
    public static Heatmap IntegratedGradients(Module model, Tensor image, int? classId = null, int steps = 32, Tensor? baseline = null) {
        ClassScore score = new(model, classId);
        return IntegratedGradients(model, image, score.Of, steps, baseline) with { ClassId = score.ClassId };
    }

    /// <summary>Finds the pixels that raised or lowered any score (integrated gradients), for models with other outputs than one score per class.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="steps">Points on the way. More are more exact and take longer.</param>
    /// <param name="baseline">The empty image in the shape of the real one, or null for black.</param>
    /// <returns>The map. Its sum is about the score of the image minus the score of the baseline.</returns>
    public static Heatmap IntegratedGradients(Module model, Tensor image, Func<Tensor, Tensor> score, int steps = 32, Tensor? baseline = null) {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        CheckRecording();
        image = OneImage(image);
        Tensor empty = baseline is null ? Tensor.Zeros(image.Shape) : OneImage(baseline);
        if (!empty.Shape.AsSpan().SequenceEqual(image.Shape)) {
            throw new ArgumentException("The baseline must have the shape of the image.", nameof(baseline));
        }
        return Evaluate(model, () => {
            float real = Measure(score, image);
            Tensor way = image - empty, total = Tensor.Zeros(image.Shape);
            for (int step = 0; step < steps; step++) {
                Tensor point = (empty + way * ((step + 0.5f) / steps)).TrackGradient();
                total = total + One(score(point)).GradientsOf(point)[0];
            }
            return new Heatmap((total / steps * way).Sum(1).Squeeze(0), real);
        });
    }

    /// <summary>Covers one square after another and measures how far the score of a class falls (occlusion). It works with every model and needs no gradients, but one run per square.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score.</param>
    /// <param name="window">Side of the square in pixels, or null for an eighth of the shorter side. That is 64 runs for a square image.</param>
    /// <param name="stride">Pixels from one square to the next, or null for the side of the square. Half of it gives a smoother map in four times the time.</param>
    /// <returns>The map. Numbers below zero mean that the score rose when the place was covered.</returns>
    public static Heatmap Occlusion(Module model, Tensor image, int? classId = null, int? window = null, int? stride = null) {
        ClassScore score = new(model, classId);
        return Occlusion(model, image, score.Of, window, stride) with { ClassId = score.ClassId };
    }

    /// <summary>Covers one square after another and measures how far any score falls (occlusion), for models with other outputs than one score per class.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="window">Side of the square in pixels, or null for an eighth of the shorter side.</param>
    /// <param name="stride">Pixels from one square to the next, or null for the side of the square.</param>
    /// <returns>The map. Numbers below zero mean that the score rose when the place was covered.</returns>
    public static Heatmap Occlusion(Module model, Tensor image, Func<Tensor, Tensor> score, int? window = null, int? stride = null) {
        const int SquaresPerSide = 8;
        image = OneImage(image);
        int channels = image.Size(1), height = image.Size(2), width = image.Size(3);
        int side = window ?? Math.Max(1, (Math.Min(height, width) + SquaresPerSide - 1) / SquaresPerSide), step = stride ?? side;
        ArgumentOutOfRangeException.ThrowIfLessThan(side, 1, nameof(window));
        ArgumentOutOfRangeException.ThrowIfLessThan(step, 1, nameof(stride));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(step, side, nameof(stride));           // some pixels would never be covered
        return Evaluate(model, () => {
            float real = Measure(score, image);
            float[] pixels = image.ToArray(), means = image.Mean(-1).Mean(-1).ToArray(), falls = new float[height * width];
            int[] counts = new int[height * width];
            for (int top = 0; top < height; top += step) {
                for (int left = 0; left < width; left += step) {
                    int bottom = Math.Min(top + side, height), right = Math.Min(left + side, width);
                    float[] covered = [.. pixels];
                    for (int channel = 0; channel < channels; channel++) {
                        for (int y = top; y < bottom; y++) {
                            Array.Fill(covered, means[channel], (channel * height + y) * width + left, right - left);
                        }
                    }
                    float fall = real - Measure(score, Tensor.FromArray(covered, image.Shape));
                    for (int y = top; y < bottom; y++) {
                        for (int x = left; x < right; x++) {
                            falls[y * width + x] += fall;
                            counts[y * width + x]++;
                        }
                    }
                }
            }
            return new Heatmap(Tensor.FromArray([.. falls.Zip(counts, (fall, count) => fall / count)], height, width), real);
        });
    }

    /// <summary>Adds the batch dimension if it is missing.</summary>
    internal static Tensor OneImage(Tensor image) => image.Shape switch {
        [_, _, _] => image.Detach().Unsqueeze(0),
        [1, _, _, _] => image.Detach(),
        _ => throw new ArgumentException($"Give one image shaped [channels, height, width], not [{string.Join(", ", image.Shape)}].", nameof(image))
    };

    /// <summary>Stretches a map shaped [rows, columns].</summary>
    internal static Tensor Resize(Tensor map, int height, int width) => Resampling.Linear(Resampling.Linear(map, 0, height), 1, width);

    /// <summary>Runs something in evaluation mode and restores the mode.</summary>
    static Heatmap Evaluate(Module model, Func<Heatmap> run) {
        bool wasTraining = model.IsTraining;
        model.SetTraining(false);
        try {
            return run();
        } finally {
            model.SetTraining(wasTraining);
        }
    }

    static void CheckRecording() {
        if (!Autograd.IsRecording) {
            throw new InvalidOperationException("This heatmap needs gradients. Call it outside of Autograd.NoGrad, or use Occlusion.");
        }
    }

    static float Measure(Func<Tensor, Tensor> score, Tensor image) {
        using IDisposable pause = Autograd.NoGrad();
        return One(score(image)).Item();
    }

    static Tensor One(Tensor score) => score.Shape.All(size => size is 1) ? score
        : throw new ArgumentException($"The score must be a single number, not a tensor shaped [{string.Join(", ", score.Shape)}].", nameof(score));

    /// <summary>Picks the layer that knows most about the content and still knows places.</summary>
    static Tensor ChooseLayer(Module model, List<ModuleCall> calls) {
        // After the last transformer layer, the patches no longer matter to a model that reads only its class token. So its input is read.
        if (EncoderCalls(calls) is [.., ModuleCall last]) {
            return last.Input;
        }
        HashSet<string> steps = [.. Steps(model, "")];
        ModuleCall[] grids = [.. calls.Where(call => steps.Contains(call.Name) && call.Output.Shape is [_, _, int height, int width] && height * width > 1)];
        return grids.Length is 0 ? throw new ArgumentException("No layer with a height and a width was found. Name one with 'layer', or use Occlusion.", nameof(model))
            : grids.OrderBy(call => call.Output.Size(2) * call.Output.Size(3)).ThenByDescending(call => call.Output.Size(1)).ThenByDescending(call => Array.IndexOf(grids, call)).First().Output;
    }

    /// <summary>Names of the main steps of a model. The insides of blocks are left out, because they may keep their numbers in another order.</summary>
    static IEnumerable<string> Steps(Module module, string prefix)
        => module.Children.SelectMany(child => child.Value is Sequential ? Steps(child.Value, $"{prefix}{child.Name}.").Append(prefix + child.Name) : [prefix + child.Name]);

    static Tensor Named(List<ModuleCall> calls, string layer) {
        int index = calls.FindLastIndex(call => call.Name == layer);
        return index >= 0 ? calls[index].Output
            : throw new ArgumentException($"No layer called '{layer}' ran. These did: {string.Join(", ", calls.Select(call => call.Name).Where(name => name.Length > 0).Distinct())}.", nameof(layer));
    }

    /// <summary>[1, channels, height, width] or [1, tokens, features] to [channels, height, width].</summary>
    static Tensor ToGrid(Tensor values, List<ModuleCall> calls) {
        if (values.Shape is [1, _, _, _]) {
            return values.Squeeze(0);
        }
        if (values.Shape is [1, int tokens, int features] && Grid(calls) is (int rows, int columns) && tokens >= rows * columns) {
            return values.Slice(1, tokens - rows * columns, tokens).Reshape(rows, columns, features).Permute(2, 0, 1);       // extra tokens stand in front
        }
        throw new ArgumentException($"The output of this layer, [{string.Join(", ", values.Shape)}], has no height and width. Name another layer, or use Occlusion.", "layer");
    }

    static ModuleCall? Embedding(List<ModuleCall> calls) => calls.FindIndex(call => call.Module is PatchEmbedding) is int index and >= 0 ? calls[index] : null;

    /// <summary>Rows and columns of the patches, or null if the model does not cut its image into patches.</summary>
    static (int Rows, int Columns)? Grid(List<ModuleCall> calls) {
        if (Embedding(calls) is not ModuleCall patches) {
            return null;
        }
        int height = patches.Input.Size(2), width = patches.Input.Size(3), side = (int) Math.Round(Math.Sqrt((double) height * width / patches.Output.Size(1)));
        return (height / side, width / side);
    }

    /// <summary>The transformer layers that work on the patches, in the order in which they ran.</summary>
    static List<ModuleCall> EncoderCalls(List<ModuleCall> calls) {
        if (Embedding(calls) is null) {
            return [];
        }
        string scope = Scope(calls);
        return calls.FindAll(call => call.Module is TransformerEncoderLayer && IsInside(call.Name, scope));
    }

    /// <summary>Name of the smallest part with both the patches and transformer layers. A model may have another transformer for texts.</summary>
    static string Scope(List<ModuleCall> calls) {
        string scope = Embedding(calls)?.Name ?? "";
        while (scope.Length > 0 && !calls.Exists(call => call.Module is TransformerEncoderLayer && IsInside(call.Name, scope))) {
            scope = scope.Contains('.') ? scope[..scope.LastIndexOf('.')] : "";
        }
        return scope;
    }

    static bool IsInside(string name, string scope) => scope.Length is 0 || name.StartsWith(scope + ".", StringComparison.Ordinal);

    static IEnumerable<(string Name, Module Module)> Walk(Module module, string prefix)
        => module.Children.SelectMany(child => Walk(child.Value, $"{prefix}{child.Name}.").Prepend((prefix + child.Name, child.Value)));

    /// <summary>The score of one class. The first image it sees decides about the class and the pixels, which then stay the same for changed images.</summary>
    sealed class ClassScore(Module model, int? classId) {
        private Tensor? pixels;

        public int? ClassId { get; private set; } = classId;

        public Tensor Of(Tensor image) {
            Tensor output = model.Forward(image);
            if (output.Shape is not ([1, _] or [1, _, _, _])) {
                throw new ArgumentException($"The model returns [{string.Join(", ", output.Shape)}] and not one score per class. Pass a function that returns the score to explain.", nameof(model));
            }
            int classes = output.Size(1);
            bool perPixel = output.Rank is 4;
            // For pixels, it is the class that wins most of them.
            ClassId ??= (int) output.Detach().Argmax(1).ToArray().CountBy(id => id).MaxBy(entry => entry.Value).Key;
            if (ClassId < 0 || ClassId >= classes) {
                throw new ArgumentException($"There is no class {ClassId}. The model has {classes}.", nameof(classId));
            }
            Tensor scores = output.Slice(1, ClassId.Value, ClassId.Value + 1);
            if (!perPixel) {
                return scores.Reshape(1);
            }
            // With a single class, a positive score means yes.
            pixels ??= classes is 1 ? scores.Detach().Gt(0) : output.Detach().Argmax(1, keepDim: true).Eq(ClassId.Value);
            return pixels.Sum().Item() > 0 ? (scores * pixels).Sum()
                : throw new InvalidOperationException($"The model finds no pixel of class {ClassId} in this image. Choose another class, or pass a function that returns the score to explain.");
        }
    }
}
