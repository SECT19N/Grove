using Grove.Core;

namespace Grove.Models;

/// <summary>Finds groups of any shape by following rows that lie close together. The number of groups need not be known, and rows without neighbors belong to none.</summary>
/// <remarks>Use it if you do not know the number of groups, or if some points belong to none. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Dbscan" /></example>
public static class Dbscan {
    /// <summary>Puts rows into groups. Bring the columns to the same scale first, for example with ColumnScaler. The time grows with the square of the number of rows.</summary>
    /// <param name="inputs">Table shaped [rows, columns].</param>
    /// <param name="radius">Largest distance between neighbors.</param>
    /// <param name="smallestGroup">Rows within the radius, with the row itself, that make a place dense enough for a group.</param>
    /// <returns>Group of each row from 0, or -1 for rows that belong to none.</returns>
    public static Tensor Fit(Tensor inputs, float radius, int smallestGroup = 5) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        int rows = inputs.Size(0), columns = inputs.Size(1);
        float[] values = inputs.ToArray();
        Clustering.CheckNumbers(values, nameof(inputs));
        int[][] neighbors = new int[rows][];
        Parallel.For(0, rows, row => neighbors[row] = [.. Enumerable.Range(0, rows).Where(other => {
            double distance = 0;
            for (int column = 0; column < columns; column++) {
                double difference = values[row * columns + column] - values[other * columns + column];
                distance += difference * difference;
            }
            return distance <= (double) radius * radius;
        })]);
        int[] groups = new int[rows];
        Array.Fill(groups, -1);
        int count = 0;
        Queue<int> open = [];
        for (int start = 0; start < rows; start++) {
            if (groups[start] >= 0 || neighbors[start].Length < smallestGroup) {
                continue;
            }
            groups[start] = count;
            open.Enqueue(start);
            while (open.TryDequeue(out int row)) {
                foreach (int other in neighbors[row].Where(other => groups[other] < 0)) {
                    groups[other] = count;
                    if (neighbors[other].Length >= smallestGroup) {        // rows at the edge belong to the group but do not extend it
                        open.Enqueue(other);
                    }
                }
            }
            count++;
        }
        return Tensor.FromArray([.. groups.Select(group => (float) group)], rows);
    }
}

/// <summary>Describes a table as several clouds, each with its own center, size and direction. Tells how likely a row belongs to each cloud, and how unusual it is.</summary>
/// <remarks>Use it if groups overlap, or to find rows whose values do not fit together. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="GaussianMixture" /></example>
public sealed class GaussianMixture {
    private readonly double[] logShares;
    private readonly double[][] centers;
    private readonly double[][,] roots;                                      // lower triangles whose product with themselves is the covariance
    private readonly int columns;

    private GaussianMixture(double[] shares, double[][] centers, double[][,] covariances, int columns) {
        logShares = Array.ConvertAll(shares, Math.Log);
        this.centers = centers;
        this.columns = columns;
        roots = Array.ConvertAll(covariances, Root);
    }

    /// <summary>Centers of the clouds, [groups, columns].</summary>
    public Tensor Centers => Tensor.FromArray([.. centers.SelectMany(center => center).Select(value => (float) value)], centers.Length, columns);

    /// <summary>Share of the rows in each cloud, [groups].</summary>
    public Tensor Shares => Tensor.FromArray([.. logShares.Select(value => (float) Math.Exp(value))], logShares.Length);

    /// <summary>Fits the clouds, starting from the groups of <see cref="KMeans"/>.</summary>
    /// <param name="inputs">Table shaped [rows, columns].</param>
    /// <param name="groups">Number of clouds.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="steps">Largest number of rounds. It stops earlier when nothing improves.</param>
    /// <returns>The model.</returns>
    public static GaussianMixture Fit(Tensor inputs, int groups, Random random, int steps = 200) {
        const double Smallest = 1e-6, Improvement = 1e-6;
        int rows = inputs.Size(0), columns = inputs.Size(1);
        float[] values = inputs.ToArray(), first = KMeans.Fit(Clustering.CheckNumbers(inputs), groups, random).Assign(inputs).ToArray();
        // A little width in every direction keeps clouds of equal rows from collapsing.
        double[] extra = [.. MathOps.Std(inputs, 0, unbiased: false).ToArray().Select(spread => Smallest * Math.Max(spread * (double) spread, 1e-12))];
        double[,] chances = new double[rows, groups];
        for (int row = 0; row < rows; row++) {
            chances[row, (int) first[row]] = 1;
        }
        double before = double.NegativeInfinity;
        for (int step = 0; ; step++) {
            GaussianMixture model = Describe(values, chances, extra);
            double total = 0;
            for (int row = 0; row < rows; row++) {
                double[] scores = model.Scores(values.AsSpan(row * columns, columns));
                double sum = Clustering.LogSum(scores);
                total += sum / rows;
                for (int group = 0; group < groups; group++) {
                    chances[row, group] = Math.Exp(scores[group] - sum);
                }
            }
            if (step >= steps || total - before < Improvement) {
                return model;
            }
            before = total;
        }
    }

    /// <summary>Tells how likely each row belongs to each cloud.</summary>
    /// <param name="inputs">Table shaped [rows, columns].</param>
    /// <returns>Shares that add up to 1, [rows, groups].</returns>
    public Tensor Predict(Tensor inputs) => ForRows(inputs, centers.Length, scores => {
        double sum = Clustering.LogSum(scores);
        return [.. scores.Select(score => (float) Math.Exp(score - sum))];
    });

    /// <summary>Tells how well rows fit to the clouds. The lowest values belong to the most unusual rows.</summary>
    /// <param name="inputs">Table shaped [rows, columns].</param>
    /// <returns>Logarithm of the density at each row, [rows].</returns>
    public Tensor LogDensity(Tensor inputs) => ForRows(inputs, 1, scores => [(float) Clustering.LogSum(scores)]).Squeeze(1);

    private Tensor ForRows(Tensor inputs, int width, Func<double[], float[]> use) {
        if (inputs.Size(1) != columns) {
            throw new ArgumentException($"The model was made for {columns} columns, not {inputs.Size(1)}.", nameof(inputs));
        }
        float[] values = inputs.ToArray();
        return Tensor.FromArray([.. Enumerable.Range(0, inputs.Size(0)).SelectMany(row => use(Scores(values.AsSpan(row * columns, columns))))], inputs.Size(0), width);
    }

    /// <summary>Logarithms of share times density for each cloud.</summary>
    private double[] Scores(ReadOnlySpan<float> row) {
        double[] scores = new double[centers.Length], solved = new double[columns];
        for (int group = 0; group < centers.Length; group++) {
            double[,] root = roots[group];
            double score = logShares[group] - 0.5 * columns * Math.Log(2 * Math.PI);
            for (int i = 0; i < columns; i++) {
                double rest = row[i] - centers[group][i];
                for (int j = 0; j < i; j++) {
                    rest -= root[i, j] * solved[j];
                }
                solved[i] = rest / root[i, i];
                score -= 0.5 * solved[i] * solved[i] + Math.Log(root[i, i]);
            }
            scores[group] = score;
        }
        return scores;
    }

    /// <summary>Shares, centers and covariances of rows that belong partly to each cloud.</summary>
    static GaussianMixture Describe(float[] values, double[,] chances, double[] extra) {
        int rows = chances.GetLength(0), groups = chances.GetLength(1), columns = extra.Length;
        double[] shares = new double[groups];
        double[][] centers = new double[groups][];
        double[][,] covariances = new double[groups][,];
        for (int group = 0; group < groups; group++) {
            double weight = 1e-10;                                            // an empty cloud must not divide by 0
            double[] center = new double[columns];
            double[,] covariance = new double[columns, columns];
            for (int row = 0; row < rows; row++) {
                weight += chances[row, group];
                for (int i = 0; i < columns; i++) {
                    center[i] += chances[row, group] * values[row * columns + i];
                }
            }
            for (int i = 0; i < columns; i++) {
                center[i] /= weight;
            }
            for (int row = 0; row < rows; row++) {
                for (int i = 0; i < columns; i++) {
                    double left = chances[row, group] * (values[row * columns + i] - center[i]) / weight;
                    for (int j = 0; j <= i; j++) {
                        covariance[i, j] += left * (values[row * columns + j] - center[j]);
                    }
                }
            }
            for (int i = 0; i < columns; i++) {
                covariance[i, i] += extra[i];
            }
            (shares[group], centers[group], covariances[group]) = (weight / rows, center, covariance);
        }
        return new GaussianMixture(shares, centers, covariances, columns);
    }

    /// <summary>Cholesky decomposition.</summary>
    static double[,] Root(double[,] covariance) {
        int size = covariance.GetLength(0);
        double[,] root = new double[size, size];
        for (int i = 0; i < size; i++) {
            for (int j = 0; j <= i; j++) {
                double rest = covariance[i, j];
                for (int k = 0; k < j; k++) {
                    rest -= root[i, k] * root[j, k];
                }
                root[i, j] = i == j ? Math.Sqrt(Math.Max(rest, 1e-300)) : rest / root[j, j];
            }
        }
        return root;
    }
}

/// <summary>Helpers for models without labels.</summary>
static class Clustering {
    public static void CheckNumbers(float[] values, string name) {
        if (values.Any(value => !float.IsFinite(value))) {
            throw new ArgumentException("The table has missing or infinite values. Fill them first, for example with Tables.FillMissing.", name);
        }
    }

    public static Tensor CheckNumbers(Tensor inputs) {
        CheckNumbers(inputs.ToArray(), nameof(inputs));
        return inputs;
    }

    /// <summary>Logarithm of the sum of exponentials.</summary>
    public static double LogSum(double[] scores) {
        double most = scores.Max();
        return most + Math.Log(scores.Sum(score => Math.Exp(score - most)));
    }
}
