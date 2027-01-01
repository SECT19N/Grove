using System.Text.Json;
using System.Text.Json.Nodes;

namespace Grove.Generate;

/// <summary>Reads the settings of a published model (config.json). What a loader does not know is collected with <see cref="Refuse"/> and named in one error, instead of giving wrong results.</summary>
/// <param name="root">Content of the file.</param>
/// <param name="source">Where it comes from, for error messages.</param>
internal sealed class ModelSettings(JsonElement root, string source) {
    private readonly List<string> problems = [];

    /// <summary>Where the settings come from.</summary>
    public string Source => source;

    /// <summary>Name of the model family, or an empty text.</summary>
    public string Type => Text("model_type") ?? "";

    /// <summary>Whether a setting is there and not null.</summary>
    public bool Has(string setting) => root.TryGetProperty(setting, out JsonElement value) && value.ValueKind is not JsonValueKind.Null;

    /// <summary>Whether a setting is there and null, which often stands for "not used", while a missing one has its usual value.</summary>
    public bool IsNull(string setting) => root.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Null;

    /// <summary>Whether a setting is there and true.</summary>
    public bool IsTrue(string setting) => root.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.True;

    /// <summary>Whether a setting is true, with a value for files that leave it out.</summary>
    public bool Flag(string setting, bool usual) => Has(setting) ? IsTrue(setting) : usual;

    /// <summary>A text, or null.</summary>
    public string? Text(string setting) => root.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.String ? value.GetString() : null;

    /// <summary>A whole number above 0. It is an error if there is none.</summary>
    public int Number(string setting) => Whole(setting) is int number and > 0 ? number : throw new InvalidDataException($"{source} has no valid '{setting}'.");

    /// <summary>A whole number, or null.</summary>
    public int? Whole(string setting) => root.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Number && value.TryGetInt32(out int number) ? number : null;

    /// <summary>A number, or null.</summary>
    public float? Real(string setting) => Real(root, setting);

    /// <summary>A number inside a group of settings, or null.</summary>
    public static float? Real(JsonElement parent, string setting)
        => parent.ValueKind is JsonValueKind.Object && parent.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Number ? value.GetSingle() : null;

    /// <summary>A list of numbers above 0 inside a group of settings, or null.</summary>
    public static float[]? Reals(JsonElement parent, string setting)
        => parent.ValueKind is JsonValueKind.Object && parent.TryGetProperty(setting, out JsonElement list) && list.ValueKind is JsonValueKind.Array && list.EnumerateArray().All(value => value.ValueKind is JsonValueKind.Number && value.GetSingle() > 0)
            ? [.. list.EnumerateArray().Select(value => value.GetSingle())] : null;

    /// <summary>A group of settings or a list, or an undefined element.</summary>
    public JsonElement Part(string setting) => Has(setting) ? root.GetProperty(setting) : default;

    /// <summary>Settings of a part of the model that has its own.</summary>
    /// <param name="setting">Name of the group.</param>
    /// <param name="usual">Values for settings that the file leaves out.</param>
    public ModelSettings Inside(string setting, JsonObject usual) {
        if (Part(setting) is { ValueKind: JsonValueKind.Object } group) {
            foreach (JsonProperty own in group.EnumerateObject()) {
                usual[own.Name] = JsonSerializer.SerializeToNode(own.Value);
            }
        }
        return new ModelSettings(JsonSerializer.SerializeToElement(usual), $"{source} ({setting})");
    }

    /// <summary>Base of the rotary positions for one kind of layer, or null. Newer files list the kinds in rope_parameters.</summary>
    /// <param name="kind">Name of the kind, such as "full_attention".</param>
    public float? RotaryBaseOf(string kind) => Part("rope_parameters") is { ValueKind: JsonValueKind.Object } all && all.TryGetProperty(kind, out JsonElement own) ? Real(own, "rope_theta") : null;

    /// <summary>Notes something that Grove cannot do.</summary>
    /// <param name="isUsed">Whether the model asks for it.</param>
    /// <param name="what">Description with the name of the setting.</param>
    public void Refuse(bool isUsed, string what) {
        if (isUsed) {
            problems.Add(what);
        }
    }

    /// <summary>Notes every other value of a setting than the known ones. A missing setting is fine.</summary>
    public void Expect(string setting, string what, params string[] known)
        => Refuse(Has(setting) && !known.Contains(Text(setting)), $"{what} '{root.GetPropertyOrNull(setting)}' ({setting})");

    /// <summary>Ends with an error if anything was refused.</summary>
    public void Check() {
        if (problems.Count > 0) {
            throw new NotSupportedException($"{source} asks for things that Grove cannot do yet: {string.Join(", ", problems)}.");
        }
    }

    /// <summary>Finds the family with the name in the settings.</summary>
    public T Choose<T>(IReadOnlyDictionary<string, T> families)
        => families.TryGetValue(Type, out T? family) ? family : throw new NotSupportedException($"{source} describes a model of the type '{Type}'. Supported are {string.Join(", ", families.Keys.Order(StringComparer.Ordinal))}.");
}

file static class JsonElements {
    public static JsonElement? GetPropertyOrNull(this JsonElement parent, string name) => parent.TryGetProperty(name, out JsonElement value) ? value : null;
}
