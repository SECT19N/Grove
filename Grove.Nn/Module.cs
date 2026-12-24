using Grove.Core;
using Buffer = Grove.Core.Buffer;

namespace Grove.Nn;

/// <summary>A layer or model. It owns its weights and the modules inside it.</summary>
public abstract class Module {
    private readonly List<(string Name, Parameter Value)> ownParameters = [];
    private readonly List<(string Name, Buffer Value)> ownBuffers = [];
    private readonly List<(string Name, Module Value)> children = [];
    private bool isFrozen;

    /// <summary>True while training. Dropout and batch norm behave differently then.</summary>
    public bool IsTraining { get; private set; } = true;

    /// <summary>The modules directly inside this one, with their names.</summary>
    public IReadOnlyList<(string Name, Module Value)> Children => children;

    /// <summary>Runs the module.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The module output.</returns>
    public abstract Tensor Forward(Tensor input);

    /// <summary>The weights of this module and everything inside it. Layers create them on their first call.</summary>
    /// <returns>Each weight once.</returns>
    public IEnumerable<Parameter> Parameters() => NamedParameters().Select(entry => entry.Value);

    /// <summary>The weights with their full names, such as "0.weights". A shared weight is listed under its first name.</summary>
    /// <returns>Each weight once.</returns>
    public IEnumerable<(string Name, Parameter Value)> NamedParameters()
        => Walk("").SelectMany(entry => entry.Module.ownParameters.Select(own => (entry.Prefix + own.Name, own.Value))).DistinctBy(entry => entry.Value);

    /// <summary>Tensors that are saved but not trained, with their full names.</summary>
    /// <returns>Each buffer once.</returns>
    public IEnumerable<(string Name, Buffer Value)> NamedBuffers()
        => Walk("").SelectMany(entry => entry.Module.ownBuffers.Select(own => (entry.Prefix + own.Name, own.Value))).DistinctBy(entry => entry.Value);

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
            foreach ((_, Parameter parameter) in module.ownParameters) {
                parameter.IsTrainable = !frozen;
            }
        }
    }

    /// <summary>Creates all weights by running the module once. Needed before loading saved weights into a new model.</summary>
    /// <param name="sampleInput">Any input of the right shape.</param>
    public void Build(Tensor sampleInput) {
        // Evaluation mode keeps the run from touching running averages.
        bool selfTraining = IsTraining;
        Dictionary<Module, bool> modes = [];
        foreach ((_, Module module) in Walk("")) {
            modes[module] = module.IsTraining;
        }
        SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            Forward(sampleInput);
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
    /// <returns>The registered weight.</returns>
    protected Parameter AddParameter(string name, Tensor value) {
        Parameter parameter = new() { Value = value, IsTrainable = !isFrozen };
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
        return child;
    }

    /// <summary>This module and everything inside it, each with the start of its weight names.</summary>
    private IEnumerable<(string Prefix, Module Module)> Walk(string prefix)
        => children.SelectMany(child => child.Value.Walk($"{prefix}{child.Name}.")).Prepend((prefix, this));
}
