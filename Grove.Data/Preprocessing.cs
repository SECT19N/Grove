using Grove.Core;

namespace Grove.Data;

/// <summary>Moves and stretches each column: (value - Offset) / Scale. Fit it on training data only.</summary>
/// <remarks>Use it when columns have very different sizes, such as age and income. Networks, <c>KMeans</c> and nearest neighbors need this, trees do not. <see cref="TablePreparation"/> already does it. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ColumnScaler" /></example>
/// <param name="Offset">Value of each column that becomes 0.</param>
/// <param name="Scale">Size of each column that becomes 1.</param>
public sealed record ColumnScaler(Tensor Offset, Tensor Scale) {
    /// <summary>Gives each column mean 0 and standard deviation 1.</summary>
    /// <param name="table">Training data, [rows, columns].</param>
    /// <returns>The fitted scaler.</returns>
    public static ColumnScaler Standard(Tensor table) => new(table.Mean(0), WithoutZeros(MathOps.Std(table, 0, unbiased: false)));

    /// <summary>Moves each column into the range 0 to 1.</summary>
    /// <param name="table">Training data, [rows, columns].</param>
    /// <returns>The fitted scaler.</returns>
    public static ColumnScaler MinMax(Tensor table) => new(table.Min(0), WithoutZeros(table.Max(0) - table.Min(0)));

    /// <summary>Scales a table.</summary>
    /// <param name="table">Tensor shaped [..., columns].</param>
    /// <returns>The scaled table.</returns>
    public Tensor Apply(Tensor table) => (table - Offset) / Scale;

    /// <summary>Goes back to the original units.</summary>
    /// <param name="table">Scaled tensor.</param>
    /// <returns>The original values.</returns>
    public Tensor Undo(Tensor table) => table * Scale + Offset;

    /// <summary>Columns that never change would divide by 0.</summary>
    private static Tensor WithoutZeros(Tensor scale) => scale.MaskedFill(scale.Eq(0f), 1);
}

/// <summary>Turns categories into numbers.</summary>
/// <remarks>Use one-hot columns for a few categories, and ids with an <c>Embedding</c> for many. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="CategoryEncoder" /></example>
public sealed class CategoryEncoder {
    private readonly Dictionary<string, int> ids;

    /// <summary>Learns the categories.</summary>
    /// <param name="values">Values of the training data.</param>
    public CategoryEncoder(IEnumerable<string> values) {
        Categories = [.. values.Distinct().Order(StringComparer.Ordinal)];
        ids = Categories.Select((category, id) => (category, id)).ToDictionary(StringComparer.Ordinal);
    }

    /// <summary>All categories. The position is the id.</summary>
    public string[] Categories { get; }

    /// <summary>Id of each value, for class targets.</summary>
    /// <param name="values">Values to look up.</param>
    /// <returns>One id per value. Unknown values raise an error.</returns>
    public Tensor ToIds(IEnumerable<string> values) {
        float[] result = [.. values.Select(value => ids.TryGetValue(value, out int id) ? (float) id : throw new ArgumentException($"Unknown category '{value}'.", nameof(values)))];
        return Tensor.FromArray(result, result.Length);
    }

    /// <summary>One column per category, for model inputs. Unknown values give a row of zeros.</summary>
    /// <param name="values">Values to look up.</param>
    /// <returns>Tensor shaped [values, categories].</returns>
    public Tensor ToOneHot(IEnumerable<string> values) {
        float[] result = [.. values.Select(value => (float) ids.GetValueOrDefault(value, -1))];
        return Tensor.FromArray(result, result.Length).OneHot(Categories.Length);
    }
}

/// <summary>Repairs and reshapes tables.</summary>
public static class Tables {
    /// <summary>Mean of each column, skipping missing values.</summary>
    /// <param name="table">Tensor shaped [rows, columns] with NaN for missing values.</param>
    /// <returns>One mean per column.</returns>
    public static Tensor MeanWithoutMissing(Tensor table) {
        Tensor missing = table.IsNan();
        return table.MaskedFill(missing, 0).Sum(0) / (1f - missing).Sum(0).Clamp(1, float.PositiveInfinity);
    }

    /// <summary>Median of each column, skipping missing values.</summary>
    /// <param name="table">Tensor shaped [rows, columns] with NaN for missing values.</param>
    /// <returns>One median per column.</returns>
    public static Tensor MedianWithoutMissing(Tensor table) {
        int rows = table.Size(0), columns = table.Size(1);
        float[] values = table.ToArray(), medians = new float[columns];
        for (int column = 0; column < columns; column++) {
            float[] known = [.. Enumerable.Range(0, rows).Select(row => values[row * columns + column]).Where(value => !float.IsNaN(value)).Order()];
            medians[column] = known.Length is 0 ? 0 : (known[(known.Length - 1) / 2] + known[known.Length / 2]) / 2;
        }
        return Tensor.FromArray(medians, columns);
    }

    /// <summary>Replaces missing values.</summary>
    /// <param name="table">Tensor shaped [rows, columns] with NaN for missing values.</param>
    /// <param name="replacements">One value per column, worked out on training data.</param>
    /// <returns>The complete table.</returns>
    public static Tensor FillMissing(Tensor table, Tensor replacements) => Tensor.Where(table.IsNan(), replacements, table);

    /// <summary>Cuts a time series into pairs of past and future.</summary>
    /// <param name="series">Tensor shaped [time, features].</param>
    /// <param name="inputLength">Steps the model sees.</param>
    /// <param name="targetLength">Steps it has to predict.</param>
    /// <param name="stride">Steps between the starts of two pairs.</param>
    /// <returns>Inputs [pairs, inputLength, features] and targets [pairs, targetLength, features].</returns>
    public static TensorDataset Windows(Tensor series, int inputLength, int targetLength, int stride = 1) {
        int count = (series.Size(0) - inputLength - targetLength) / stride + 1;
        if (series.Size(0) < inputLength + targetLength) {
            throw new ArgumentException("The series is shorter than one pair.", nameof(series));
        }
        Tensor Cut(int offset, int length) => Tensor.Stack(0, [.. Enumerable.Range(0, count).Select(i => series.Slice(0, i * stride + offset, i * stride + offset + length))]);
        return new TensorDataset(Cut(0, inputLength), Cut(inputLength, targetLength));
    }

    /// <summary>Adds noise in proportion to the spread of each column.</summary>
    /// <param name="table">Tensor shaped [rows, columns].</param>
    /// <param name="strength">Noise size as a share of the standard deviation.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The noisy table.</returns>
    public static Tensor AddFeatureNoise(Tensor table, float strength, Random random)
        => table + strength * MathOps.Std(table, 0, unbiased: false) * SyntheticData.Normal(random, table.Shape);

    /// <summary>SMOTE: makes new samples of a rare class between existing ones and their neighbours.</summary>
    /// <param name="samples">All samples of the rare class, [rows, columns].</param>
    /// <param name="count">Number of new samples.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="neighbors">How many of the closest samples are candidates.</param>
    /// <returns>The new samples, [count, columns].</returns>
    public static Tensor Smote(Tensor samples, int count, Random random, int neighbors = 5) {
        int rows = samples.Size(0);
        if (rows < 2) {
            throw new ArgumentException("SMOTE needs at least two samples.", nameof(samples));
        }
        neighbors = Math.Min(neighbors, rows - 1);
        Tensor lengths = samples.Square().Sum(1, keepDim: true);
        Tensor distances = (lengths + lengths.T - 2f * samples.MatMul(samples.T)).MaskedFill(Tensor.Eye(rows), float.PositiveInfinity);
        float[] closest = distances.Argsort(1).Slice(1, 0, neighbors).ToArray();
        float[] first = new float[count], second = new float[count], share = new float[count];
        for (int i = 0; i < count; i++) {
            int row = random.Next(rows);
            first[i] = row;
            second[i] = closest[row * neighbors + random.Next(neighbors)];
            share[i] = random.NextSingle();
        }
        Tensor start = samples.IndexSelect(0, Tensor.FromArray(first, count)), end = samples.IndexSelect(0, Tensor.FromArray(second, count));
        return start + Tensor.FromArray(share, count, 1) * (end - start);
    }
}
