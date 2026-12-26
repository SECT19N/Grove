using System.Reflection;

namespace Grove.Nn;

/// <summary>Finds out how a module was made, so that another one can be made in the same way.</summary>
public static class ModuleSettings {
    const BindingFlags Own = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    /// <summary>Reads the constructor arguments of a module. They come from its call of Remember, or from private fields with the names of the constructor parameters.</summary>
    /// <param name="module">The module.</param>
    /// <returns>Arguments by parameter name.</returns>
    /// <exception cref="NotSupportedException">The module does not keep one of its arguments.</exception>
    public static IReadOnlyDictionary<string, object?> Of(Module module) {
        Type type = module.GetType();
        if (module.Remembered is object known) {
            return known.GetType().GetProperties().ToDictionary(property => property.Name, property => property.GetValue(known));
        }
        string? lost = null;
        foreach (ConstructorInfo constructor in type.GetConstructors().OrderByDescending(entry => entry.GetParameters().Length)) {
            Dictionary<string, object?> settings = [];
            string? missing = null;
            foreach (ParameterInfo parameter in constructor.GetParameters()) {
                if (Find(type, parameter.Name!) is FieldInfo field) {
                    settings[parameter.Name!] = field.GetValue(module);
                } else {
                    missing ??= parameter.Name;
                }
            }
            if (missing is null) {
                return settings;
            }
            lost ??= missing;
        }
        throw new NotSupportedException(lost is null ? $"{type.Name} has no public constructor."
            : $"{type.Name} does not keep its setting '{lost}'. Call Remember(new {{ {lost} }}) with all settings in the constructor.");
    }

    /// <summary>Finds the constructor that takes these arguments. If none takes exactly these, others that it has must be optional, as for files from before a setting was added.</summary>
    /// <param name="type">Type of the module.</param>
    /// <param name="names">Parameter names.</param>
    /// <returns>The constructor, or null.</returns>
    public static ConstructorInfo? ConstructorFor(Type type, IEnumerable<string> names) {
        HashSet<string> wanted = [.. names];
        return type.GetConstructors().Where(constructor => wanted.IsSubsetOf(constructor.GetParameters().Select(parameter => parameter.Name!))
                                                           && constructor.GetParameters().All(parameter => parameter.HasDefaultValue || wanted.Contains(parameter.Name!)))
                                     .MinBy(constructor => constructor.GetParameters().Length);
    }

    // The compiler calls the field for a parameter written after the class name "<name>P".
    static FieldInfo? Find(Type type, string name) {
        for (Type? own = type; own is not null && own != typeof(Module); own = own.BaseType) {
            if ((own.GetField(name, Own) ?? own.GetField($"<{name}>P", Own)) is FieldInfo field) {
                return field;
            }
        }
        return null;
    }
}
