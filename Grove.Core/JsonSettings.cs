using System.Text.Json;
using System.Text.Json.Serialization.Metadata;

namespace Grove.Core;

/// <summary>Settings for reading and writing JSON. .NET turns off the usual way for programs that consist of a single file, unless the settings name it.</summary>
static class JsonSettings {
    /// <summary>Finds the parts of a type while the program runs. Every <see cref="JsonSerializerOptions"/> in Grove needs it.</summary>
    public static IJsonTypeInfoResolver Resolver { get; } = new DefaultJsonTypeInfoResolver();

    /// <summary>The usual settings.</summary>
    public static JsonSerializerOptions Plain { get; } = new() { TypeInfoResolver = Resolver };
}
