using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

// Methods that read a layer in the middle of the network.
public static partial class Heatmaps {
    /// <summary>Like <c>GradCam</c>, but places that raise the score strongly count more (Grad-CAM++). Use it if a photo shows several objects of the class.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap GradCamPlusPlus(Module model, Tensor image, int? classId = null, string? layer = null) => ForClass(model, classId, score => GradCamPlusPlus(model, image, score, layer));

    /// <summary>Like <c>GradCam</c> for any score, but places that raise the score strongly count more (Grad-CAM++).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap GradCamPlusPlus(Module model, Tensor image, Func<Tensor, Tensor> score, string? layer = null)
        => FromSlopes(model, image, score, layer, (features, slopes) => {
            // The slopes are brought to a size of 1, so that their third power neither vanishes nor overflows. This does not change the shares.
            Tensor sums = features.Sum(-1, keepDim: true).Sum(-2, keepDim: true), scaled = slopes / slopes.Abs().Max().Item(), square = scaled.Square();
            Tensor below = 2f * square + sums * square * slopes;
            Tensor usable = below.Abs().Gt(1e-12f), shares = Tensor.Where(usable, square / Tensor.Where(usable, below, Tensor.Ones(1)), Tensor.Zeros(1));
            return features * (shares * slopes.Maximum(Tensor.Zeros(1))).Sum(-1, keepDim: true).Sum(-2, keepDim: true);
        });

    /// <summary>Like <c>GradCam</c>, but every place has its own weight instead of one per channel (LayerCAM). The maps are sharper, and earlier layers can be used too.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="layer">Name of the layer whose output is read, such as "stage2" for a finer map, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap LayerCam(Module model, Tensor image, int? classId = null, string? layer = null) => ForClass(model, classId, score => LayerCam(model, image, score, layer));

    /// <summary>Like <c>GradCam</c> for any score, but every place has its own weight (LayerCAM).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap LayerCam(Module model, Tensor image, Func<Tensor, Tensor> score, string? layer = null)
        => FromSlopes(model, image, score, layer, (features, slopes) => features * slopes.Maximum(Tensor.Zeros(1)));

    /// <summary>Shows the image only where a channel is active, and weights the channel by the score this gives (Score-CAM). It needs no gradients, but one run per channel.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <param name="channels">Only this many channels are tried, those that differ most between places.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap ScoreCam(Module model, Tensor image, int? classId = null, string? layer = null, int channels = 64) => ForClass(model, classId, score => ScoreCam(model, image, score, layer, channels));

    /// <summary>Shows the image only where a channel is active, and weights the channel by any score this gives (Score-CAM).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <param name="channels">Only this many channels are tried, those that differ most between places.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap ScoreCam(Module model, Tensor image, Func<Tensor, Tensor> score, string? layer = null, int channels = 64) {
        ArgumentOutOfRangeException.ThrowIfLessThan(channels, 1);
        image = OneImage(image);
        return Evaluate(model, () => {
            using IDisposable pause = Autograd.NoGrad();
            (Tensor features, _, Tensor result) = Read(model, layer, () => One(score(image)));
            int count = features.Size(0), rows = features.Size(1), columns = features.Size(2);
            Tensor[] maps = [.. Enumerable.Range(0, count).Select(channel => features.Slice(0, channel, channel + 1).Squeeze(0))];
            (Tensor Map, float Low, float Range)[] chosen = [.. maps.Select(map => (map, map.Min().Item(), map.Max().Item() - map.Min().Item())).Where(entry => entry.Item3 > 0).OrderByDescending(entry => entry.Item3).Take(channels)];
            if (chosen.Length is 0) {
                return new Heatmap(Tensor.Zeros(image.Size(2), image.Size(3)), result.Item());
            }
            float[] scores = Array.ConvertAll(chosen, entry => Measure(score, image * Resize((entry.Map - entry.Low) / entry.Range, image.Size(2), image.Size(3))));
            float[] shares = Activations.Softmax(Tensor.FromArray(scores, scores.Length), 0).ToArray();
            Tensor total = Tensor.Zeros(rows, columns);
            foreach ((float share, (Tensor map, _, _)) in shares.Zip(chosen)) {
                total = total + map * share;
            }
            return new Heatmap(Resize(total.Maximum(Tensor.Zeros(1)), image.Size(2), image.Size(3)), result.Item());
        });
    }

    /// <summary>Shows the strongest pattern in a layer (Eigen-CAM). It is the quickest method and needs no gradients, but it does not know about classes: it shows what stands out to the network.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap EigenCam(Module model, Tensor image, string? layer = null) => EigenCam(model, image, model.Forward, layer);

    /// <summary>Shows the strongest pattern in a layer of a model that needs more than an image (Eigen-CAM).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="run">Runs the part that sees the image, such as <c>model.EmbedImages</c>. Its result is not used.</param>
    /// <param name="layer">Name of the layer whose output is read, or null to choose it.</param>
    /// <returns>The map. It has no numbers below zero.</returns>
    public static Heatmap EigenCam(Module model, Tensor image, Func<Tensor, Tensor> run, string? layer = null) {
        const int Rounds = 50;
        image = OneImage(image);
        return Evaluate(model, () => {
            using IDisposable pause = Autograd.NoGrad();
            Tensor features = Read(model, layer, () => run(image)).Features;
            int rows = features.Size(1), columns = features.Size(2);
            Tensor places = features.Reshape(features.Size(0), rows * columns).T;       // [places, channels]
            Tensor direction = Tensor.Ones(features.Size(0), 1), projection = places.MatMul(direction);
            for (int round = 0; round < Rounds; round++) {                              // turns towards the main direction
                direction = places.T.MatMul(projection);
                float length = MathF.Sqrt(direction.Square().Sum().Item());
                if (length is 0) {
                    break;
                }
                direction = direction / length;
                projection = places.MatMul(direction);
            }
            projection = projection.Sum().Item() < 0 ? -projection : projection;        // the sign of a direction is arbitrary
            return new Heatmap(Resize(projection.Reshape(rows, columns).Maximum(Tensor.Zeros(1)), image.Size(2), image.Size(3)));
        });
    }

    /// <summary>Combines a layer with its slopes to one number per place, and keeps what raised the score.</summary>
    static Heatmap FromSlopes(Module model, Tensor image, Func<Tensor, Tensor> score, string? layer, Func<Tensor, Tensor, Tensor> combine) {
        CheckRecording();
        image = OneImage(image);
        return Evaluate(model, () => {
            (Tensor features, Tensor? slopes, Tensor result) = Read(model, layer, () => One(score(image.TrackGradient())));     // tracked, so that it also works with frozen weights
            if (Array.TrueForAll(slopes!.ToArray(), value => value is 0)) {              // a class token in front may still have a slope
                throw new InvalidOperationException("The score does not depend on the layer that was read. Name another one with 'layer', or use Occlusion.");
            }
            using IDisposable pause = Autograd.NoGrad();
            Tensor map = combine(features, slopes).Sum(0).Maximum(Tensor.Zeros(1));
            return new Heatmap(Resize(map, image.Size(2), image.Size(3)), result.Item());
        });
    }

    /// <summary>Runs a model and returns a layer as [channels, height, width], with its slopes if gradients are recorded.</summary>
    static (Tensor Features, Tensor? Slopes, Tensor Result) Read(Module model, string? layer, Func<Tensor> run) {
        List<ModuleCall> calls = [];
        Tensor result;
        using (model.Watch(calls.Add)) {
            result = run();
        }
        Tensor seen = layer is null ? ChooseLayer(model, calls) : Named(calls, layer);
        Tensor features = ToGrid(seen.Detach(), calls);
        return (features, Autograd.IsRecording ? ToGrid(result.GradientsOf(seen)[0], calls) : null, result);
    }
}
