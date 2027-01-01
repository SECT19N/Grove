using System.Collections.Concurrent;
using System.Text.Json;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate;

/// <summary>What a published model says about its rotary positions (<c>rope_parameters</c> or <c>rope_scaling</c> in config.json).</summary>
public sealed class RotarySettings {
    private readonly JsonElement group;

    internal RotarySettings(JsonElement group, int maxLength, int? originalLength) {
        this.group = group;
        MaxLength = maxLength;
        OriginalLength = originalLength ?? (Real("original_max_position_embeddings") is float own and >= 1 ? (int) own : null);
    }

    /// <summary>Longest text of the model (<c>max_position_embeddings</c>).</summary>
    public int MaxLength { get; }

    /// <summary>Longest text that the model first learned from (<c>original_max_position_embeddings</c>), or null if the file does not say.</summary>
    public int? OriginalLength { get; }

    /// <summary>How many times longer the texts may be (<c>factor</c>), or null.</summary>
    public float? Factor => Above0("factor");

    /// <summary>A number, or null.</summary>
    /// <param name="setting">Name of the setting.</param>
    public float? Real(string setting) => ModelSettings.Real(group, setting);

    /// <summary>A number above 0, or null.</summary>
    /// <param name="setting">Name of the setting.</param>
    public float? Above0(string setting) => Real(setting) is float number and > 0 ? number : null;

    /// <summary>A list of numbers above 0, or null.</summary>
    /// <param name="setting">Name of the setting.</param>
    public IReadOnlyList<float>? Reals(string setting) => ModelSettings.Reals(group, setting);

    /// <summary>Whether a setting is true.</summary>
    /// <param name="setting">Name of the setting.</param>
    /// <param name="usual">Value for files that leave it out.</param>
    public bool Flag(string setting, bool usual) => group.ValueKind is JsonValueKind.Object && group.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.True or JsonValueKind.False ? value.ValueKind is JsonValueKind.True : usual;
}

/// <summary>The recipes for long texts that published models can name in their settings (<c>rope_type</c>). All families of models use this list.</summary>
/// <remarks>Add a recipe of your own with <see cref="Register"/> before you load a model that names it. To stretch a model whose settings name none, give the recipe to <see cref="LanguageModel.Load"/>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="RotaryRecipes" /></example>
public static class RotaryRecipes {
    private static readonly ConcurrentDictionary<string, Func<RotarySettings, RotaryScaling?>> All = new() {
        ["linear"] = settings => settings.Factor is float factor ? new LinearScaling(factor) : null, ["llama3"] = Llama3, ["yarn"] = Yarn, ["dynamic"] = Dynamic, ["proportional"] = Proportional,
        ["longrope"] = LongRope, ["su"] = LongRope                     // the first files of Phi-3 call it "su"
    };

    /// <summary>Names of the known recipes.</summary>
    public static IReadOnlyCollection<string> Names => [.. All.Keys.Order(StringComparer.Ordinal)];

    /// <summary>Adds a recipe, or replaces the one with this name.</summary>
    /// <param name="name">Its name in the settings (<c>rope_type</c>).</param>
    /// <param name="read">Makes the recipe from the settings. It returns null if something is missing or cannot be calculated. The model is then refused.</param>
    public static void Register(string name, Func<RotarySettings, RotaryScaling?> read) => All[name] = read;

    /// <summary>Reads the recipe of a model. What is not known is refused.</summary>
    /// <param name="settings">All settings of the model.</param>
    /// <param name="group">The part about rotary positions. Undefined or null stands for none.</param>
    /// <returns>The recipe, or null for none.</returns>
    internal static RotaryScaling? Read(ModelSettings settings, JsonElement group) {
        if (group.ValueKind is not JsonValueKind.Object) {
            return null;
        }
        string? kind = group.TryGetProperty("rope_type", out JsonElement found) || group.TryGetProperty("type", out found) ? found.GetString() : null;
        if (kind is "default" || kind is null && !group.TryGetProperty("factor", out _)) {
            return null;
        }
        RotaryScaling? recipe = All.TryGetValue(kind ?? "", out Func<RotarySettings, RotaryScaling?>? read)
            ? read(new RotarySettings(group, settings.Whole("max_position_embeddings") ?? 0, settings.Whole("original_max_position_embeddings") is int own and > 0 ? own : null)) : null;
        settings.Refuse(recipe is null, $"rotary positions of the kind '{kind}' with these settings (rope_scaling or rope_parameters)");
        return recipe;
    }

    /// <summary>Reads the recipe for one kind of layer, for files that list the kinds.</summary>
    /// <param name="settings">All settings of the model.</param>
    /// <param name="kind">Name of the kind, such as "full_attention".</param>
    internal static RotaryScaling? ReadKind(ModelSettings settings, string kind)
        => Read(settings, settings.Part("rope_parameters") is { ValueKind: JsonValueKind.Object } all && all.TryGetProperty(kind, out JsonElement own) ? own : default);

    /// <summary>Stretches a model in the way that the user chose.</summary>
    /// <param name="options">Options from the file.</param>
    /// <param name="isRotary">Whether the model has rotary positions at all.</param>
    /// <param name="scaling">Recipe to use instead of that of the file, or null.</param>
    /// <param name="maxLength">Longest text, or null for that of the recipe or the file.</param>
    internal static TransformerOptions Stretch(TransformerOptions options, bool isRotary, RotaryScaling? scaling, int? maxLength) {
        if (scaling is null && maxLength is null) {
            return options;
        }
        if (!isRotary) {
            throw new NotSupportedException("This model has no rotary positions, so it cannot be stretched to longer texts.");
        }
        if (maxLength is < 1) {
            throw new ArgumentOutOfRangeException(nameof(maxLength), "A text has at least one token.");
        }
        return options with { RotaryScaling = scaling ?? options.RotaryScaling, MaxLength = maxLength ?? Math.Max(scaling?.LongestText ?? 0, options.MaxLength) };
    }

    static Llama3Scaling? Llama3(RotarySettings settings)
        => settings.Factor is float factor && settings.OriginalLength is int length && settings.Real("low_freq_factor") is float low && settings.Real("high_freq_factor") is float high && high > low
            ? new Llama3Scaling(factor) { LowFactor = low, HighFactor = high, OriginalLength = length } : null;

    static YarnScaling? Yarn(RotarySettings settings) {
        if (settings.OriginalLength is not int length || settings.Factor is null && settings.MaxLength < 1) {
            return null;
        }
        float factor = settings.Factor ?? (float) settings.MaxLength / length;
        // Ministral 3 and DeepSeek give the size as the quotient of two strengths.
        float? size = settings.Above0("attention_factor") ?? (settings.Above0("mscale") is float strength && settings.Above0("mscale_all_dim") is float all ? YarnScaling.UsualGrowth(factor, strength) / YarnScaling.UsualGrowth(factor, all) : null);
        float fast = settings.Above0("beta_fast") ?? 32, slow = settings.Above0("beta_slow") ?? 1;
        return fast < slow ? null : new YarnScaling(factor) { OriginalLength = length, FastTurns = fast, SlowTurns = slow, WholePairs = settings.Flag("truncate", usual: true), SizeFactor = size };
    }

    /// <summary>The published code takes the longest text of the model as the original length.</summary>
    static DynamicScaling? Dynamic(RotarySettings settings) => settings.Factor is float factor and >= 1 && settings.MaxLength > 0 ? new DynamicScaling(factor) { OriginalLength = settings.MaxLength } : null;

    static ProportionalScaling? Proportional(RotarySettings settings) => (settings.Real("partial_rotary_factor") ?? 1) is float share and > 0 and <= 1 ? new ProportionalScaling(share) { Factor = settings.Factor ?? 1 } : null;

    static LongRopeScaling? LongRope(RotarySettings settings) {
        if (settings.Reals("short_factor") is not { } shorter || settings.Reals("long_factor") is not { } longer || shorter.Count != longer.Count || settings.OriginalLength is not (int length and > 1)
            || settings.Real("short_mscale") is not null || settings.Real("long_mscale") is not null) {
            return null;
        }
        double stretch = (double) settings.MaxLength / length;
        return new LongRopeScaling(shorter, longer) { OriginalLength = length, SizeFactor = settings.Real("attention_factor") ?? (stretch > 1 ? (float) Math.Sqrt(1 + Math.Log(stretch) / Math.Log(length)) : 1) };
    }
}
