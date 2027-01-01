using Grove.Core;
using Grove.IO;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Turns pictures into vectors that a language model reads like tokens, as in Gemma 3: an image network gives a vector for each patch, neighbouring ones are averaged, and a matrix brings them to the size of the language model.</summary>
/// <remarks>
/// <para><c>LanguageModel</c> uses it by itself if a model can see pictures. Use it on its own to train one for a <see cref="Gpt"/>: pass the vectors as <see cref="InsertedVectors"/>.</para>
/// <para>The input is [pictures, 3, height, width] with values from 0 to 1, and the output [pictures, tokens, features]. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="PictureReader" /></example>
public sealed class PictureReader : Module {
    private readonly SiglipOptions options;
    private readonly int perSide;
    private readonly Siglip.VisionPart vision;
    private readonly RmsNorm norm;
    private readonly Parameter outputWeights;

    /// <summary>Creates the network with random weights.</summary>
    /// <param name="options">Sizes of the image network. Those for texts do not matter.</param>
    /// <param name="tokens">Number of vectors for each picture. They form a square, so it must be a square number.</param>
    /// <param name="features">Size of the token vectors of the language model.</param>
    public PictureReader(SiglipOptions options, int tokens, int features) {
        Remember(new { options, tokens, features });
        int side = options.ImageSize / options.PatchSize;
        perSide = (int) Math.Round(Math.Sqrt(tokens));
        if (perSide < 1 || perSide * perSide != tokens || side % perSide is not 0) {
            throw new ArgumentException($"{side} x {side} patches cannot be averaged to {tokens} vectors.", nameof(tokens));
        }
        this.options = options;
        Tokens = tokens;
        vision = AddChild(new Siglip.VisionPart(options, pools: false), "vision");
        norm = AddChild(new RmsNorm(1e-6f), "norm");
        outputWeights = AddParameter("outputWeights", Initializers.XavierUniform([options.Features, features]), outputsLast: true);
    }

    /// <summary>Number of vectors for each picture.</summary>
    public int Tokens { get; }

    /// <summary>Height and width of the pictures.</summary>
    public int ImageSize => options.ImageSize;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        Tensor patches = vision.Forward(input);
        int pictures = patches.Size(0), block = options.ImageSize / options.PatchSize / perSide;
        Tensor averages = patches.Reshape(pictures, perSide, block, perSide, block, options.Features).Mean(4).Mean(2);
        return outputWeights.Multiply(norm.Forward(averages.Reshape(pictures, Tokens, options.Features)));
    }

    /// <summary>Creates all weights without reading a whole picture.</summary>
    internal void BuildQuickly() {
        vision.BuildQuickly();
        norm.Build(Tensor.Zeros(1, 1, options.Features));
    }

    /// <summary>Fills the network with the weights of a published Gemma 3.</summary>
    /// <param name="tensors">Weights by their published names. Those of the language model are left out.</param>
    /// <param name="source">Where they come from, for error messages.</param>
    internal void Load(IReadOnlyDictionary<string, WeightSource> tensors, string source) {
        const string Prefix = "^(model\\.)?", Patches = "embeddings.patch_embedding.weight", Matrix = "mm_input_projection_weight", Norm = "mm_soft_emb_norm.weight";
        Dictionary<string, WeightSource> own = [];
        foreach ((string name, WeightSource weight) in tensors) {
            if (!name.Contains("vision_tower.") && !name.Contains("multi_modal_projector.")) {
                continue;
            }
            own.Add(name, name.EndsWith(Patches, StringComparison.Ordinal) && weight.Shape.Length is 4 ? new WeightSource([weight.Shape[0], weight.Shape[1..].Aggregate(1, (product, size) => product * size)], () => weight.Read().Reshape(weight.Shape[0], -1))
                : name.EndsWith(Matrix, StringComparison.Ordinal) && weight.Shape.Length is 2 ? new WeightSource([weight.Shape[1], weight.Shape[0]], () => weight.Read().T)           // the only matrix with its inputs first
                : name.EndsWith(Norm, StringComparison.Ordinal) ? new WeightSource(weight.Shape, () => weight.Read() + 1f) : weight);           // stored as the distance from 1
        }
        WeightMap.Load(own, this, WeightMap.Rules([
            (Prefix + "multi_modal_projector\\.mm_input_projection_weight$", "outputWeights"), (Prefix + "multi_modal_projector\\.mm_soft_emb_norm\\.weight$", "norm.scale"),
            ("vision_model\\.head\\.", null), (Prefix + "vision_tower\\.", ""), .. Siglip.Names]), source, outputsFirst: true);
    }
}
