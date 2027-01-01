using Grove.Nn;

namespace Grove.IO.Tests;

/// <summary>Tests for the way back from a model to the tensors of a published file.</summary>
public class WeightExportTests {
    /// <summary>Cut, changed, turned and doubled tensors all get the new numbers, and the one that nobody uses is left out.</summary>
    [Fact]
    public void FindsTheWayBack() {
        Tensor.Seed(1);
        Dictionary<string, Tensor> file = new() {
            ["both.weight"] = Tensor.Randn(6, 4), ["both.bias"] = Tensor.Randn(6), ["copy.weight"] = Tensor.Zeros(1), ["other"] = Tensor.Randn(6, 4)
        };
        file["copy.weight"] = file["both.weight"];
        Dictionary<string, WeightSource> published = file.ToDictionary(entry => entry.Key, entry => new WeightSource(entry.Value.Shape, () => entry.Value));
        Dictionary<string, WeightSource> Prepare(Dictionary<string, WeightSource> tensors) => WeightMap.Split(tensors, "^both", "first", "second")
            .ToDictionary(entry => entry.Key, entry => entry.Key is "second.bias" ? entry.Value.Change(values => values * 2f, values => values / 2f) : entry.Value);
        Func<string, string?> rename = WeightMap.Rules(("^(copy|other)", null), ("weight$", "weights"));
        Sequential model = Sequential.Named(("first", new Dense(3)), ("second", new Dense(3)));
        Sequential parallel = Sequential.Named(("first", new Dense(3)), ("second", new Dense(3)));
        foreach (Sequential own in new[] { model, parallel }) {
            own.Children[0].Value.Build(Tensor.Zeros(1, 4));
            own.Children[1].Value.Build(Tensor.Zeros(1, 4));
        }
        WeightMap.Load(Prepare(published), model, rename);
        Dictionary<string, Tensor> same = WeightMap.Export(published, model, rename, prepare: Prepare);
        Assert.Equal(["both.bias", "both.weight", "copy.weight"], same.Keys.Order());
        Assert.All(same, entry => Assert.Equal(file[entry.Key].ToArray(), entry.Value.ToArray()));

        foreach (Parameter parameter in model.Parameters()) {
            parameter.Value = Tensor.Randn(parameter.Shape);
        }
        Dictionary<string, Tensor> changed = WeightMap.Export(published, model, rename, prepare: Prepare);
        Assert.Equal(changed["both.weight"].ToArray(), changed["copy.weight"].ToArray());
        changed["other"] = file["other"];
        WeightMap.Load(Prepare(changed.ToDictionary(entry => entry.Key, entry => new WeightSource(entry.Value.Shape, () => entry.Value))), parallel, rename);
        Assert.All(model.NamedParameters().Zip(parallel.NamedParameters()), pair => Check.Close(pair.First.Value.Value.ToArray(), pair.Second.Value.Value, 1e-6));

        // A change without a way back is refused instead of writing wrong numbers.
        Assert.Contains("way back", Assert.Throws<NotSupportedException>(() => WeightMap.Export(published, model, rename,
            prepare: tensors => Prepare(tensors.ToDictionary(entry => entry.Key, entry => new WeightSource(entry.Value.Shape, entry.Value.Read))))).Message);
    }
}
