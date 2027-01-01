using System.Diagnostics;
using Grove.Core;
using Buffer = Grove.Core.Buffer;

namespace Grove.Nn;

/// <summary>One run of a watched module.</summary>
/// <param name="Name">Position below the watched module, such as "0.body". Empty for the watched module itself.</param>
/// <param name="Module">The module that ran.</param>
/// <param name="Input">Its main input.</param>
/// <param name="Output">Its output.</param>
/// <param name="Time">Duration, including the modules inside it.</param>
public readonly record struct ModuleCall(string Name, Module Module, Tensor Input, Tensor Output, TimeSpan Time);

/// <summary>A layer or model. It owns its weights and the modules inside it.</summary>
/// <remarks>Derive from it when layers do not simply follow one after another. For a plain stack, <see cref="Sequential"/> needs no class. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Module" /></example>
public abstract class Module {
    private readonly List<(string Name, Parameter Value)> ownParameters = [];
    private readonly List<(string Name, Buffer Value)> ownBuffers = [];
    private readonly List<(string Name, Module Value)> children = [];
    private readonly List<Watcher> watchers = [];
    private readonly List<(string Name, Parameter Target, WeightAdapter Adapter)> adapters = [];
    private bool isFrozen;
    private int[]? inputShape;

    /// <summary>True while training. Dropout and batch norm behave differently then.</summary>
    public bool IsTraining { get; private set; } = true;

    /// <summary>True after <see cref="Freeze"/>. Batch norm then also keeps its saved averages while training.</summary>
    public bool IsFrozen => isFrozen;

    /// <summary>Shape of the first input it saw, by name. The only input of a plain module is called "input". Empty before the first run.</summary>
    public virtual IReadOnlyDictionary<string, int[]> InputShapes => inputShape is null ? new Dictionary<string, int[]>() : new Dictionary<string, int[]> { ["input"] = inputShape };

    /// <summary>What <see cref="Remember"/> was told, or null.</summary>
    internal object? Remembered { get; private set; }

    /// <summary>Keeps the constructor arguments, so that a file can hold the structure of a model. Call it in the constructor of your own layers, such as <c>Remember(new { units, dropout })</c>.
    /// It is not needed if private fields with the names of the parameters keep the same values.</summary>
    /// <param name="settings">An object with one property for each constructor parameter, with the same names.</param>
    protected void Remember(object settings) => Remembered = settings;

    /// <summary>The modules directly inside this one, with their names.</summary>
    public IReadOnlyList<(string Name, Module Value)> Children => children;

    /// <summary>Runs the module.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The module output.</returns>
    public Tensor Forward(Tensor input) {
        inputShape ??= input.Shape;
        return watchers.Count is 0 && adapters.Count is 0 ? Run(input) : Observe(input, () => Run(input));
    }

    /// <summary>The work of the module. Write this for your own layers, and call Forward on the modules inside.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The module output.</returns>
    protected abstract Tensor Run(Tensor input);

    /// <summary>Applies weight adapters during a run and tells the watchers about it. Needed only for extra versions of Forward with more arguments.</summary>
    /// <param name="input">The main input.</param>
    /// <param name="run">The work to do.</param>
    /// <returns>What the function returned.</returns>
    protected Tensor Observe(Tensor input, Func<Tensor> run) {
        inputShape ??= input.Shape;
        foreach ((_, Parameter target, WeightAdapter adapter) in adapters) {
            Func<Tensor> inner = run;
            run = () => adapter.Run(target, inner);
        }
        if (watchers.Count is 0) {
            return run();
        }
        long start = Stopwatch.GetTimestamp();
        Tensor output = run();
        TimeSpan time = Stopwatch.GetElapsedTime(start);
        foreach (Watcher watcher in watchers.ToArray()) {        // a watcher may stop watching
            watcher.Report(new ModuleCall(watcher.Name, this, input, output, time));
        }
        return output;
    }

    /// <summary>Reports each run of this module and of everything inside it. Inner modules finish first, so they are reported first.</summary>
    /// <param name="report">Called after each run.</param>
    /// <returns>Dispose it to stop.</returns>
    public IDisposable Watch(Action<ModuleCall> report) {
        object key = new();
        AddWatcher(new Watcher(key, "", report));
        return new Watching(this, key);
    }

    /// <summary>The weights of this module and everything inside it. Layers create them on their first call.</summary>
    /// <returns>Each weight once.</returns>
    public IEnumerable<Parameter> Parameters() => NamedParameters().Select(entry => entry.Value);

    /// <summary>The weights with their full names, such as "0.weights". A shared weight is listed under its first name.</summary>
    /// <returns>Each weight once.</returns>
    public IEnumerable<(string Name, Parameter Value)> NamedParameters()
        => Walk("").SelectMany(entry => entry.Module.ownParameters
            .Concat(entry.Module.adapters.SelectMany(own => own.Adapter.Parameters.Select(part => (Name: $"{own.Name}.{part.Name}", part.Value))))
            .Select(own => (entry.Prefix + own.Name, own.Value))).DistinctBy(entry => entry.Value);

    /// <summary>Tensors that are saved but not trained, with their full names.</summary>
    /// <returns>Each buffer once.</returns>
    public IEnumerable<(string Name, Buffer Value)> NamedBuffers()
        => Walk("").SelectMany(entry => entry.Module.ownBuffers.Select(own => (entry.Prefix + own.Name, own.Value))).DistinctBy(entry => entry.Value);

    /// <summary>The weight adapters of this module and everything inside it, with the full names of the weights they change.</summary>
    /// <returns>Each adapter once.</returns>
    public IEnumerable<(string Name, WeightAdapter Adapter)> Adapters()
        => Walk("").SelectMany(entry => entry.Module.adapters.Select(own => (entry.Prefix + own.Name, own.Adapter))).DistinctBy(entry => entry.Adapter);

    /// <summary>Lets an adapter change a weight whenever its module runs. The parts of the adapter are listed as "weight.part".</summary>
    /// <param name="weight">Full name of the weight, as in <see cref="NamedParameters"/>.</param>
    /// <param name="adapter">The adapter, which replaces an earlier one, or null to remove it.</param>
    public void SetAdapter(string weight, WeightAdapter? adapter) {
        foreach ((string prefix, Module module) in Walk("")) {
            foreach ((string name, Parameter target) in module.ownParameters) {
                if (prefix + name == weight) {
                    module.adapters.RemoveAll(entry => entry.Target == target);
                    if (adapter is not null) {
                        module.adapters.Add((name, target, adapter));
                    }
                    return;
                }
            }
        }
        throw new ArgumentException($"The model has no weight called '{weight}'.", nameof(weight));
    }

    /// <summary>Switches this module and everything inside it between training and evaluation.</summary>
    /// <param name="training">True for training.</param>
    public void SetTraining(bool training) {
        foreach ((_, Module module) in Walk("")) {
            module.IsTraining = training;
        }
    }

    /// <summary>Clears all gradients. Call it before each new backward pass.</summary>
    public void ZeroGrad() {
        foreach (Parameter parameter in Parameters()) {
            parameter.ZeroGrad();
        }
    }

    /// <summary>Fixes the weights of this module and everything inside it, so training leaves them alone.</summary>
    /// <param name="frozen">False makes them trainable again.</param>
    public void Freeze(bool frozen = true) {
        foreach ((_, Module module) in Walk("")) {
            module.isFrozen = frozen;
            foreach ((_, Parameter parameter) in module.ownParameters.Concat(module.adapters.SelectMany(own => own.Adapter.Parameters))) {
                parameter.IsTrainable = !frozen;
            }
        }
    }

    /// <summary>Creates all weights by running the module once. Needed before loading saved weights into a new model.</summary>
    /// <param name="sampleInput">Any input of the right shape.</param>
    public void Build(Tensor sampleInput) => BuildWith(() => Forward(sampleInput));

    /// <summary>Runs something in evaluation mode, which keeps it from touching running averages, and restores the mode.</summary>
    private protected void BuildWith(Action run) {
        bool selfTraining = IsTraining;
        Dictionary<Module, bool> modes = [];
        foreach ((_, Module module) in Walk("")) {
            modes[module] = module.IsTraining;
        }
        SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            run();
        } finally {
            foreach ((_, Module module) in Walk("")) {
                module.IsTraining = modes.GetValueOrDefault(module, selfTraining);     // the run may have added modules
            }
        }
    }

    /// <summary>Registers a weight so that optimizers can find it.</summary>
    /// <param name="value">Starting value.</param>
    /// <returns>The registered weight.</returns>
    protected Parameter AddParameter(Tensor value) => AddParameter($"parameter{ownParameters.Count}", value);

    /// <summary>Registers a weight so that optimizers can find it.</summary>
    /// <param name="name">Name used in saved files. Must be unique within this module.</param>
    /// <param name="value">Starting value.</param>
    /// <param name="outputsLast">True for a matrix shaped [inputs, outputs]. Tools that treat each output on its own need to know.</param>
    /// <returns>The registered weight.</returns>
    protected Parameter AddParameter(string name, Tensor value, bool outputsLast = false) {
        Parameter parameter = new() { Value = value, IsTrainable = !isFrozen, OutputsLast = outputsLast };
        if (Compression.TypeOfNew is NumberType type && Compression.CanPack(parameter)) {
            parameter.Packed = PackedWeights.Zeros(type, value.Shape, outputsLast);
        }
        ownParameters.Add((name, parameter));
        return parameter;
    }

    /// <summary>Registers a tensor that is saved with the model but not trained.</summary>
    /// <param name="name">Name used in saved files. Must be unique within this module.</param>
    /// <param name="value">Starting value.</param>
    /// <returns>The registered buffer.</returns>
    protected Buffer AddBuffer(string name, Tensor value) {
        Buffer buffer = new(value);
        ownBuffers.Add((name, buffer));
        return buffer;
    }

    /// <summary>Registers a module used inside this one.</summary>
    /// <param name="child">The inner module.</param>
    /// <param name="name">Name used in saved files, or null to number it.</param>
    /// <returns>The same module, so it can be stored.</returns>
    protected TModule AddChild<TModule>(TModule child, string? name = null) where TModule : Module {
        children.Add((name ?? children.Count.ToString(), child));
        if (!IsTraining) {
            child.SetTraining(false);
        }
        if (isFrozen) {
            child.Freeze();
        }
        foreach (Watcher watcher in watchers) {
            child.AddWatcher(watcher.For(children[^1].Name));
        }
        return child;
    }

    private void AddWatcher(Watcher watcher) {
        watchers.Add(watcher);
        foreach ((string name, Module child) in children) {
            child.AddWatcher(watcher.For(name));
        }
    }

    /// <summary>One call of <see cref="Watch"/>, with the name this module has from there.</summary>
    private sealed record Watcher(object Key, string Name, Action<ModuleCall> Report) {
        public Watcher For(string child) => this with { Name = Name.Length is 0 ? child : $"{Name}.{child}" };
    }

    private sealed class Watching(Module root, object key) : IDisposable {
        public void Dispose() {
            foreach ((_, Module module) in root.Walk("")) {
                module.watchers.RemoveAll(watcher => watcher.Key == key);
            }
        }
    }

    /// <summary>This module and everything inside it, each with the start of its weight names.</summary>
    private IEnumerable<(string Prefix, Module Module)> Walk(string prefix)
        => children.SelectMany(child => child.Value.Walk($"{prefix}{child.Name}.")).Prepend((prefix, this));
}
