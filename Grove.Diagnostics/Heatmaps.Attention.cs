using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

// Methods that follow the attention of transformers.
public static partial class Heatmaps {
    /// <summary>Follows the attention from the answer back to the patches and counts only what raised the score of a class (gradient-weighted rollout). It needs one run and one backward pass.</summary>
    /// <param name="model">Transformer with a <see cref="PatchEmbedding"/> and <see cref="TransformerEncoderLayer"/> layers that returns [1, classes].</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap GradientRollout(Module model, Tensor image, int? classId = null) => ForClass(model, classId, score => GradientRollout(model, image, score));

    /// <summary>Follows the attention from any score back to the patches and counts only what raised it (gradient-weighted rollout).</summary>
    /// <param name="model">Model with a <see cref="PatchEmbedding"/> and <see cref="TransformerEncoderLayer"/> layers.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap GradientRollout(Module model, Tensor image, Func<Tensor, Tensor> score) {
        CheckRecording();
        image = OneImage(image);
        return Evaluate(model, () => {
            Attentions seen = Follow(model, () => One(score(image.TrackGradient())));
            Tensor[] slopes = seen.Result.GradientsOf([.. seen.Layers, .. seen.Pooling is null ? (Tensor[]) [] : [seen.Pooling]]);
            using IDisposable pause = Autograd.NoGrad();
            Tensor passed = Tensor.Zeros(seen.Tokens, seen.Tokens);                      // what the tokens took from others, without their own share
            for (int layer = 0; layer < seen.Layers.Count; layer++) {
                Tensor raised = Raised(seen.Layers[layer], slopes[layer]);
                passed = passed + raised + raised.MatMul(passed);
            }
            Tensor read = seen.Pooling is null ? seen.Reader().MatMul(passed) : Raised(seen.Pooling, slopes[^1]) is Tensor pooled ? pooled + pooled.MatMul(passed) : passed;
            return seen.Draw(read, image) with { Score = seen.Result.Item() };
        });

        static Tensor Raised(Tensor weights, Tensor slopes) => (weights.Detach() * slopes).Maximum(Tensor.Zeros(1)).Mean(1).Squeeze(0);
    }

    /// <summary>Treats attention as pipes and finds how much can flow from each patch to the answer (attention flow). Unlike <c>AttentionRollout</c>, narrow places in between count. It is much slower and does not know about classes.</summary>
    /// <param name="model">Transformer with a <see cref="PatchEmbedding"/> and <see cref="TransformerEncoderLayer"/> layers.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <returns>The map. Each number is the largest possible flow from this place, up to 1.</returns>
    public static Heatmap AttentionFlow(Module model, Tensor image) => AttentionFlow(model, image, model.Forward);

    /// <summary>Finds the attention flow of a transformer that is part of a larger model, such as the image half of SigLIP.</summary>
    /// <param name="model">Model with a <see cref="PatchEmbedding"/> and <see cref="TransformerEncoderLayer"/> layers.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="run">Runs the part that sees the image, such as <c>model.EmbedImages</c>. Its result is not used.</param>
    /// <returns>The map. Each number is the largest possible flow from this place, up to 1.</returns>
    public static Heatmap AttentionFlow(Module model, Tensor image, Func<Tensor, Tensor> run) {
        image = OneImage(image);
        return Evaluate(model, () => {
            using IDisposable pause = Autograd.NoGrad();
            Attentions seen = Follow(model, () => run(image));
            float[][] pipes = [seen.Reader().ToArray(), .. seen.Layers.AsEnumerable().Reverse().Select(weights => seen.WithShortcut(weights).ToArray())];
            float[] flows = new float[seen.Tokens];
            Parallel.For(seen.Tokens - seen.Patches, seen.Tokens, token => flows[token] = LayeredFlow.Largest(pipes, seen.Tokens, token));
            return seen.Draw(Tensor.FromArray(flows, 1, seen.Tokens), image);
        });
    }

    /// <summary>Runs a model and collects the attention of the layers that work on the patches.</summary>
    static Attentions Follow(Module model, Func<Tensor> run) {
        List<ModuleCall> calls = [];
        List<(string Name, Tensor Weights)> looks = [];
        List<IDisposable> watching = [model.Watch(calls.Add)];
        Tensor result;
        try {
            foreach ((string name, Module module) in Walk(model, "")) {
                if (module is MultiHeadAttention attention) {
                    watching.Add(attention.WatchWeights(weights => looks.Add((name, weights))));
                }
            }
            result = run();
        } finally {
            watching.ForEach(watcher => watcher.Dispose());
        }
        List<ModuleCall> layers = EncoderCalls(calls);
        if (layers.Count is 0) {
            throw new ArgumentException("The model has no transformer layers that look at patches of an image. Use GradCam or Occlusion.", nameof(model));
        }
        HashSet<string> names = [.. layers.Select(layer => $"{layer.Name}.attention".TrimStart('.'))];
        (int rows, int columns) = Grid(calls)!.Value;
        int tokens = layers[0].Input.Size(1);
        string scope = Scope(calls);
        Tensor? pooling = looks.LastOrDefault(look => !names.Contains(look.Name) && IsInside(look.Name, scope) && look.Weights.Size(2) is 1 && look.Weights.Size(3) == tokens).Weights;
        return new Attentions([.. looks.Where(look => names.Contains(look.Name)).Select(look => look.Weights)], pooling, tokens, rows, columns, result);
    }

    /// <summary>Attention of one run.</summary>
    /// <param name="Layers">Shares of each layer in the order they ran, [1, heads, tokens, tokens].</param>
    /// <param name="Pooling">Shares of a query that reads the answer, [1, heads, 1, tokens], or null.</param>
    /// <param name="Tokens">Number of tokens.</param>
    /// <param name="Rows">Rows of patches.</param>
    /// <param name="Columns">Columns of patches.</param>
    /// <param name="Result">What the run returned.</param>
    sealed record Attentions(List<Tensor> Layers, Tensor? Pooling, int Tokens, int Rows, int Columns, Tensor Result) {
        public int Patches => Rows * Columns;

        /// <summary>Mean of the heads, with half of each token kept by the shortcut around the attention.</summary>
        public Tensor WithShortcut(Tensor weights) => (weights.Mean(1).Squeeze(0) + Tensor.Eye(Tokens)) / 2f;

        /// <summary>How much the answer takes from each token at the end, [1, tokens]: by a pooling query, from a class token in front, or from the mean of all patches.</summary>
        public Tensor Reader() => Pooling is not null ? Pooling.Mean(1).Squeeze(0) : Tokens > Patches ? Tensor.Eye(Tokens).Slice(0, 0, 1) : Tensor.Full(1f / Tokens, 1, Tokens);

        /// <summary>Places one number per token, [1, tokens], on the image.</summary>
        public Heatmap Draw(Tensor values, Tensor image) => new(Resize(values.Slice(1, Tokens - Patches, Tokens).Reshape(Rows, Columns), image.Size(2), image.Size(3)));
    }
}

/// <summary>Largest flow through layers of nodes in which each node is connected with all nodes of the next layer (Dinic's method).</summary>
static class LayeredFlow {
    const float Least = 1e-6f;

    /// <summary>Finds the largest flow from a single start to one node of the last layer.</summary>
    /// <param name="pipes">First the sizes from the start to the first layer, then [from, to] between each pair of layers.</param>
    /// <param name="width">Nodes per layer.</param>
    /// <param name="target">The node of the last layer.</param>
    /// <returns>The flow.</returns>
    public static float Largest(float[][] pipes, int width, int target) {
        float[][] free = Array.ConvertAll(pipes, layer => (float[]) layer.Clone()), used = Array.ConvertAll(pipes, layer => new float[layer.Length]);
        int layers = pipes.Length;                                  // node n of layer l has the number l * width + n
        int[] distance = new int[layers * width], next = new int[layers * width];
        Queue<int> open = [];
        double total = 0;
        while (Measure()) {
            Array.Clear(next);
            for (int node = 0; node < width; node++) {
                while (distance[node] is 0 && free[0][node] > Least && Push(0, node, free[0][node]) is float sent and > 0) {
                    free[0][node] -= sent;
                    total += sent;
                }
            }
        }
        return (float) total;

        // Counts the steps from the start. The flow may also go back through a pipe that is in use.
        bool Measure() {
            Array.Fill(distance, -1);
            open.Clear();
            for (int node = 0; node < width; node++) {
                if (free[0][node] > Least) {
                    distance[node] = 0;
                    open.Enqueue(node);
                }
            }
            while (open.TryDequeue(out int place)) {
                (int layer, int node) = (place / width, place % width);
                for (int other = 0; other < width; other++) {
                    if (layer + 1 < layers && free[layer + 1][node * width + other] > Least) {
                        Reach(place + width - node + other, distance[place]);
                    }
                    if (layer > 0 && used[layer][other * width + node] > Least) {
                        Reach(place - width - node + other, distance[place]);
                    }
                }
            }
            return distance[(layers - 1) * width + target] >= 0;
        }

        void Reach(int place, int before) {
            if (distance[place] < 0) {
                distance[place] = before + 1;
                open.Enqueue(place);
            }
        }

        // The depth can exceed the number of layers because of the ways back, but it stays small.
        float Push(int layer, int node, float most) {
            int place = layer * width + node;
            if (layer == layers - 1 && node == target) {
                return most;
            }
            for (; next[place] < 2 * width; next[place]++) {
                int other = next[place] % width;
                bool forward = next[place] < width;
                int nextLayer = forward ? layer + 1 : layer - 1;
                if (nextLayer < 0 || nextLayer >= layers || distance[nextLayer * width + other] != distance[place] + 1) {
                    continue;
                }
                int pipe = forward ? node * width + other : other * width + node;
                float room = forward ? free[layer + 1][pipe] : used[layer][pipe];
                if (room > Least && Push(nextLayer, other, Math.Min(most, room)) is float sent and > 0) {
                    float sign = forward ? sent : -sent;
                    int between = forward ? layer + 1 : layer;
                    free[between][pipe] -= sign;
                    used[between][pipe] += sign;
                    return sent;
                }
            }
            return 0;
        }
    }
}
