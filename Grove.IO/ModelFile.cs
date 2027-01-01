using System.Reflection;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using Grove.Core;
using Grove.Nn;
using Module = Grove.Nn.Module;

namespace Grove.IO;

/// <summary>A model read from a file, with the texts that were saved next to it.</summary>
/// <param name="Model">The model, ready for use.</param>
/// <param name="Notes">Texts by name, such as the class names.</param>
public sealed record SavedModel(Module Model, IReadOnlyDictionary<string, string> Notes);

/// <summary>Saves a model together with its structure, so that loading needs no code. The files are plain safetensors files.</summary>
/// <remarks>
/// <para>The simplest way to keep a model. If it contains a <c>Lambda</c>, which cannot be saved, or if you want to continue training, use <see cref="Checkpoint"/>.</para>
/// <para>Your own layers work too if they keep their constructor arguments in private fields of the same name, or call Remember in the constructor.
/// Use <see cref="Checkpoint"/> to continue training later. More in the <see href="https://sect19n.github.io/Grove/guides/getting-started.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="ModelFile" /></example>
public static class ModelFile {
    const string StructureKey = "structure";
    const string InputsKey = "inputs";
    const string NotePrefix = "note.";
    const string NamesKey = "names";
    const string LayersKey = "layers";
    static readonly JsonSerializerOptions Json = new() { TypeInfoResolver = JsonSettings.Resolver, Converters = { new JsonStringEnumConverter(), new RecipeConverter() }, NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals, IgnoreReadOnlyProperties = true };

    /// <summary>Saves structure and weights. An existing file is replaced only once the new one is complete.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="model">Model to save. It must have run at least once.</param>
    /// <param name="notes">Texts to keep with it, such as the class names, or null.</param>
    /// <exception cref="NotSupportedException">A part of the model cannot be described, such as a <see cref="Lambda"/>.</exception>
    public static void Save(string path, Module model, IReadOnlyDictionary<string, string>? notes = null) {
        if (model.InputShapes.Count is 0) {
            throw new InvalidOperationException("The model has no weights yet. Train it, or call model.Build(sampleInput) first.");
        }
        if (model.Adapters().Any()) {
            throw new NotSupportedException("The model has adapters. Merge them into the weights first, or save them on their own with Adapters.Save.");
        }
        Writer writer = new();
        Dictionary<string, string> texts = notes is null ? [] : notes.ToDictionary(entry => NotePrefix + entry.Key, entry => entry.Value);
        texts[StructureKey] = writer.Describe(model).ToJsonString();
        texts[InputsKey] = JsonSerializer.Serialize(model.InputShapes, JsonSettings.Plain);
        Checkpoint.Save(path, model, metadata: texts, extra: writer.Tensors);
    }

    /// <summary>Reads a model. It is in evaluation mode, so it can be used right away. Training switches the mode by itself.</summary>
    /// <param name="path">File written by <see cref="Save"/>.</param>
    /// <returns>The model.</returns>
    public static Module Load(string path) => Open(path).Model;

    /// <summary>Reads a model and the texts saved with it.</summary>
    /// <param name="path">File written by <see cref="Save"/>.</param>
    /// <returns>The model and its notes.</returns>
    public static SavedModel Open(string path) {
        Dictionary<string, string> texts = Safetensors.LoadMetadata(path);
        if (!texts.TryGetValue(StructureKey, out string? structure) || !texts.TryGetValue(InputsKey, out string? inputs)) {
            throw new InvalidDataException($"{path} holds no structure. Create the model yourself and use Checkpoint.Load, or save it with ModelFile.Save.");
        }
        Dictionary<string, Tensor> tensors = structure.Contains(Writer.TensorMark, StringComparison.Ordinal) ? Checkpoint.LoadExtra(path) : [];
        try {
            Dictionary<string, int[]> shapes = JsonSerializer.Deserialize<Dictionary<string, int[]>>(inputs, JsonSettings.Plain)!;
            Module Create() => new Reader(tensors).Create(JsonNode.Parse(structure)!);
            Module model = Create();
            try {
                Build(model, shapes, oneSample: true);
                Checkpoint.Load(path, model);
            } catch (Exception error) when (error is ArgumentException or InvalidDataException or IndexOutOfRangeException) {
                model = Create();                                    // a few layers, such as those for graphs, need the whole batch
                Build(model, shapes, oneSample: false);
                Checkpoint.Load(path, model);
            }
            model.SetTraining(false);
            return new SavedModel(model, texts.Where(entry => entry.Key.StartsWith(NotePrefix, StringComparison.Ordinal)).ToDictionary(entry => entry.Key[NotePrefix.Length..], entry => entry.Value));
        } catch (Exception error) when (error is JsonException or InvalidOperationException or KeyNotFoundException or FormatException or TargetInvocationException) {
            throw new InvalidDataException($"The structure in {path} is damaged: {(error.InnerException ?? error).Message}", error);
        }
    }

    static void Build(Module model, Dictionary<string, int[]> shapes, bool oneSample) {
        // Zeros and ones in turn, because a text of nothing but padding has no meaning.
        Tensor Sample(int[] shape) {
            shape = oneSample && shape.Length > 1 ? [1, .. shape[1..]] : shape;
            return Tensor.FromArray([.. Enumerable.Range(0, shape.Aggregate(1, (product, size) => product * size)).Select(i => (float) (i % 2))], shape);
        }

        if (model is MultiModule several) {
            several.Build(shapes.ToDictionary(entry => entry.Key, entry => Sample(entry.Value)));
        } else {
            model.Build(Sample(shapes.Values.First()));
        }
    }

    /// <summary>Turns modules into JSON.</summary>
    sealed class Writer {
        public const string TensorMark = "\"tensor\":";
        readonly Dictionary<Module, int> known = [];

        public Dictionary<string, Tensor> Tensors { get; } = [];

        public JsonObject Describe(Module module) {
            if (known.TryGetValue(module, out int earlier)) {
                return new JsonObject { ["same"] = earlier };        // a layer that is used in two places
            }
            JsonObject result = new() { ["id"] = known.Count, ["type"] = NameOf(module.GetType()) };
            known.Add(module, known.Count);
            JsonObject settings = [];
            if (module is Sequential chain) {
                settings[NamesKey] = new JsonArray([.. chain.Children.Select(child => (JsonNode) child.Name)]);
                settings[LayersKey] = new JsonArray([.. chain.Children.Select(child => (JsonNode) Describe(child.Value))]);
            } else {
                foreach ((string name, object? value) in ModuleSettings.Of(module)) {
                    settings[name] = Write(value, module, name);
                }
            }
            result["settings"] = settings;
            return result;
        }

        JsonNode? Write(object? value, Module owner, string name) {
            switch (value) {
                case null:
                    return null;
                case Module module:
                    return Describe(module);
                case IEnumerable<Module> modules:
                    return new JsonArray([.. modules.Select(module => (JsonNode) Describe(module))]);
                case Tensor tensor:
                    string key = $"setting{Tensors.Count}";
                    Tensors.Add(key, tensor);
                    return new JsonObject { ["tensor"] = key };
                case Delegate function:
                    return function.Method.DeclaringType == typeof(Activations) && function.Target is null ? new JsonObject { ["function"] = function.Method.Name }
                        : throw new NotSupportedException($"The setting '{name}' of {owner.GetType().Name} is a function of your own, which a file cannot hold. Use one from Activations, or write a layer for it.");
                default:
                    return JsonSerializer.SerializeToNode(value, value is RotaryScaling ? typeof(RotaryScaling) : value.GetType(), Json);
            }
        }
    }

    /// <summary>Makes modules from JSON.</summary>
    sealed class Reader(Dictionary<string, Tensor> tensors) {
        readonly Dictionary<int, Module> known = [];

        public Module Create(JsonNode node) {
            if (node["same"] is JsonNode earlier) {
                return known[earlier.GetValue<int>()];
            }
            JsonObject settings = node["settings"]!.AsObject();
            Type type = FindType(node["type"]!.GetValue<string>(), typeof(Module));
            Module module;
            if (type == typeof(Sequential)) {
                module = Sequential.Named([.. settings[NamesKey]!.AsArray().Zip(settings[LayersKey]!.AsArray(), (name, layer) => (name!.GetValue<string>(), Create(layer!)))]);
            } else {
                ConstructorInfo constructor = ModuleSettings.ConstructorFor(type, settings.Select(entry => entry.Key))
                    ?? throw new FormatException($"{type.Name} cannot be made from the settings {string.Join(", ", settings.Select(entry => entry.Key))}.");
                module = (Module) constructor.Invoke([.. constructor.GetParameters().Select(parameter => settings.TryGetPropertyValue(parameter.Name!, out JsonNode? value) ? Read(value, parameter.ParameterType) : parameter.DefaultValue)]);
            }
            known.Add(node["id"]!.GetValue<int>(), module);
            return module;
        }

        object? Read(JsonNode? node, Type type) {
            if (node is null) {
                return null;
            }
            if (type.IsAssignableTo(typeof(Module))) {
                return Create(node);
            }
            if (type == typeof(Module[])) {
                return Modules(node);
            }
            if (type == typeof(Func<Module>)) {
                Queue<Module> ready = new(Modules(node));
                return (Func<Module>) ready.Dequeue;
            }
            if (type == typeof(Tensor)) {
                return tensors[node["tensor"]!.GetValue<string>()];
            }
            if (type.IsAssignableTo(typeof(Delegate))) {
                string name = node["function"]!.GetValue<string>();
                MethodInfo method = typeof(Activations).GetMethod(name, BindingFlags.Public | BindingFlags.Static) ?? throw new FormatException($"There is no function '{name}' in Activations.");
                return method.CreateDelegate(type);
            }
            return node.Deserialize(type, Json);
        }

        Module[] Modules(JsonNode node) => [.. node.AsArray().Select(entry => Create(entry!))];
    }

    static string NameOf(Type type) => $"{type.FullName}, {type.Assembly.GetName().Name}";

    /// <summary>Finds a type by its name. Only modules and recipes can be made, and only from Grove or from code that already runs in this program.</summary>
    /// <param name="name">Name from <see cref="NameOf"/>.</param>
    /// <param name="wanted">What it must be.</param>
    static Type FindType(string name, Type wanted) {
        string[] parts = name.Split(", ");
        Assembly? assembly = parts.Length is not 2 ? null : Array.Find(AppDomain.CurrentDomain.GetAssemblies(), loaded => loaded.GetName().Name == parts[1]);
        if (assembly is null && parts is [_, "Grove.Nn" or "Grove.Models" or "Grove.Train"]) {
            assembly = Assembly.Load(parts[1]);
        }
        Type? type = assembly?.GetType(parts[0]);
        return type is { IsAbstract: false } && type.IsAssignableTo(wanted) ? type
            : throw new FormatException($"There is no {(wanted == typeof(Module) ? "layer" : "recipe")} '{name}' in this program. If it is your own, the program that loads the file needs it too.");
    }

    /// <summary>Writes the type of a recipe for rotary positions next to its settings, so that recipes of other programs work too.</summary>
    sealed class RecipeConverter : JsonConverter<RotaryScaling> {
        const string TypeKey = "type";

        public override void Write(Utf8JsonWriter writer, RotaryScaling value, JsonSerializerOptions options) {
            JsonObject settings = JsonSerializer.SerializeToNode(value, value.GetType(), options)!.AsObject();
            settings.Insert(0, TypeKey, NameOf(value.GetType()));
            settings.WriteTo(writer, options);
        }

        public override RotaryScaling? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) {
            JsonObject settings = JsonNode.Parse(ref reader)!.AsObject();
            Type type = settings[TypeKey] is JsonNode name ? FindType(name.GetValue<string>(), typeof(RotaryScaling))
                // Older files have one kind with the settings of all recipes.
                : settings["LongDivisors"] is not null ? typeof(LongRopeScaling) : settings["LowFactor"] is not null ? typeof(Llama3Scaling) : typeof(LinearScaling);
            settings.Remove(TypeKey);
            return (RotaryScaling?) settings.Deserialize(type, options);
        }
    }
}
