using Grove.Core;

namespace Grove.Models;

/// <summary>Finds unusual rows without being told what is normal. Random cuts through the table separate an unusual row from all others sooner.</summary>
/// <remarks>Use it to find broken machines, fraud or wrong entries if nobody has marked them. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="IsolationForest" /></example>
public sealed class IsolationForest {
    const double EulerConstant = 0.5772156649;

    private readonly Node[] trees;
    private readonly double usualDepth;
    private readonly int columns;

    private IsolationForest(Node[] trees, int sampleSize, int columns) {
        this.trees = trees;
        this.columns = columns;
        usualDepth = UsualDepth(sampleSize);
    }

    /// <summary>One cut, or the end of a branch with the number of rows that are left.</summary>
    sealed record Node(int Column, float Limit, Node? Below, Node? Above, int Rows);

    /// <summary>Builds the trees.</summary>
    /// <param name="inputs">Table shaped [rows, columns]. It may hold some unusual rows.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="treeCount">Number of trees. More make the scores steadier.</param>
    /// <param name="sampleSize">Rows that each tree sees. Few rows are enough, and often better than all of them.</param>
    /// <returns>The model.</returns>
    public static IsolationForest Fit(Tensor inputs, Random random, int treeCount = 100, int sampleSize = 256) {
        int rows = inputs.Size(0), columns = inputs.Size(1);
        if (rows < 2) {
            throw new ArgumentException("At least two rows are needed.", nameof(inputs));
        }
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(treeCount);
        ArgumentOutOfRangeException.ThrowIfLessThan(sampleSize, 2);
        float[] values = inputs.ToArray();
        Clustering.CheckNumbers(values, nameof(inputs));
        int size = Math.Min(sampleSize, rows), deepest = (int) Math.Ceiling(Math.Log2(size));
        int[] all = [.. Enumerable.Range(0, rows)];
        Node[] trees = new Node[treeCount];
        for (int tree = 0; tree < treeCount; tree++) {
            for (int i = 0; i < size; i++) {                              // the first places become a random choice of rows
                int other = random.Next(i, rows);
                (all[i], all[other]) = (all[other], all[i]);
            }
            trees[tree] = Grow(all[..size], 0);
        }
        return new IsolationForest(trees, size, columns);

        Node Grow(int[] own, int depth) {
            if (own.Length <= 1 || depth == deepest) {
                return new Node(0, 0, null, null, own.Length);
            }
            foreach (int column in Enumerable.Range(0, columns).OrderBy(_ => random.Next())) {
                float least = own.Min(row => values[row * columns + column]), most = own.Max(row => values[row * columns + column]);
                if (least < most) {
                    float limit = least + (most - least) * random.NextSingle();
                    int[] below = [.. own.Where(row => values[row * columns + column] <= limit)], above = [.. own.Where(row => values[row * columns + column] > limit)];
                    return new Node(column, limit, Grow(below, depth + 1), Grow(above, depth + 1), own.Length);
                }
            }
            return new Node(0, 0, null, null, own.Length);                // all rows are the same
        }
    }

    /// <summary>Tells how unusual rows are.</summary>
    /// <param name="inputs">Table shaped [rows, columns].</param>
    /// <returns>One score from 0 to 1 per row. Normal rows get about 0.5 or less, and clearly unusual ones more than 0.6.</returns>
    public Tensor Score(Tensor inputs) {
        if (inputs.Size(1) != columns) {
            throw new ArgumentException($"The model was made for {columns} columns, not {inputs.Size(1)}.", nameof(inputs));
        }
        float[] values = inputs.ToArray(), scores = new float[inputs.Size(0)];
        Clustering.CheckNumbers(values, nameof(inputs));
        Parallel.For(0, scores.Length, row => {
            double total = 0;
            foreach (Node tree in trees) {
                Node node = tree;
                int depth = 0;
                for (; node.Below is not null; depth++) {
                    node = values[row * columns + node.Column] <= node.Limit ? node.Below : node.Above!;
                }
                total += depth + UsualDepth(node.Rows);
            }
            scores[row] = (float) Math.Pow(2, -total / trees.Length / usualDepth);
        });
        return Tensor.FromArray(scores, scores.Length);
    }

    /// <summary>Mean number of random cuts until one of so many rows is alone.</summary>
    static double UsualDepth(int rows) => rows switch { <= 1 => 0, 2 => 1, _ => 2 * (Math.Log(rows - 1) + EulerConstant) - 2.0 * (rows - 1) / rows };
}
