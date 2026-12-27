using Grove.Core;

namespace Grove.Models;

/// <summary>A model for tables that is fitted in one go.</summary>
public interface ITableModel {
    /// <summary>Predicts from new rows.</summary>
    /// <param name="inputs">Rows, [rows, columns].</param>
    /// <returns>One probability per class, [rows, classes], or the predicted values, [rows, 1]. Take the Argmax for the class.</returns>
    Tensor Predict(Tensor inputs);
}

/// <summary>Limits on the growth of a tree.</summary>
public sealed record TreeOptions {
    /// <summary>Most questions on the way to a leaf.</summary>
    public int MaxDepth { get; init; } = 10;

    /// <summary>Fewest training rows in a leaf. Larger values smooth the result.</summary>
    public int SmallestLeaf { get; init; } = 1;

    /// <summary>Random columns to look at for each split, or null for all of them.</summary>
    public int? ColumnsPerSplit { get; init; }

    /// <summary>Penalty on large leaf values.</summary>
    public double Regularization { get; init; }

    /// <summary>Smallest gain that is worth a split.</summary>
    public double SplitPenalty { get; init; }
}

/// <summary>Asks yes-or-no questions about single columns.</summary>
/// <remarks>Use it if people must be able to follow a decision. <see cref="RandomForest"/> and <see cref="BoostedTrees"/> are more exact. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
public sealed class DecisionTree : ITableModel {
    private readonly List<Node> nodes = [];
    private readonly TreeOptions options;
    private readonly Random random;

    private DecisionTree(TreeOptions? options, Random? random) {
        this.options = options ?? new TreeOptions();
        this.random = random ?? new Random(0);
    }

    /// <summary>A question, or a leaf if the column is -1.</summary>
    private readonly record struct Node(int Column, float Limit, int Left, int Right, float[] Value);

    /// <summary>Number of questions and leaves.</summary>
    public int NodeCount => nodes.Count;

    /// <summary>Fits a classifier.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="labels">Class id of each row.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="options">Limits, or null for the usual ones.</param>
    /// <returns>The tree.</returns>
    public static DecisionTree FitClasses(Tensor inputs, Tensor labels, int classCount, TreeOptions? options = null)
        => Fit(new Table(inputs), labels.OneHot(classCount), null, options, null);

    /// <summary>Fits a tree that predicts numbers.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="targets">Wanted value of each row.</param>
    /// <param name="options">Limits, or null for the usual ones.</param>
    /// <returns>The tree.</returns>
    public static DecisionTree FitValues(Tensor inputs, Tensor targets, TreeOptions? options = null)
        => Fit(new Table(inputs), targets.Reshape(-1, 1), null, options, null);

    /// <summary>Fits means of targets. With shares per class as targets this is the usual Gini tree.</summary>
    internal static DecisionTree Fit(Table table, Tensor targets, int[]? rows, TreeOptions? options, Random? random) {
        double[] gradients = Array.ConvertAll(targets.ToArray(), value => -(double) value), ones = new double[table.Rows];
        Array.Fill(ones, 1);
        return Grow(table, gradients, ones, rows ?? [.. Enumerable.Range(0, table.Rows)], options, random);
    }

    /// <summary>Fits a tree to the first and second derivatives of any loss.</summary>
    /// <param name="table">Training rows.</param>
    /// <param name="gradients">First derivatives, row by row with one per output.</param>
    /// <param name="hessians">Second derivative of each row.</param>
    /// <param name="rows">Rows to use. Repeats are allowed.</param>
    /// <param name="options">Limits.</param>
    /// <param name="random">Chooses columns.</param>
    /// <returns>The tree.</returns>
    internal static DecisionTree Grow(Table table, double[] gradients, double[] hessians, int[] rows, TreeOptions? options, Random? random) {
        DecisionTree tree = new(options, random);
        tree.AddNode(table, gradients, hessians, rows, 0);
        return tree;
    }

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) {
        Table table = new(inputs);
        int outputs = nodes[0].Value.Length;
        float[] result = new float[table.Rows * outputs];
        for (int row = 0; row < table.Rows; row++) {
            Node node = nodes[0];
            while (node.Column >= 0) {
                node = nodes[table[row, node.Column] <= node.Limit ? node.Left : node.Right];
            }
            node.Value.CopyTo(result, row * outputs);
        }
        return Tensor.FromArray(result, table.Rows, outputs);
    }

    private int AddNode(Table table, double[] gradients, double[] hessians, int[] rows, int depth) {
        int outputs = gradients.Length / table.Rows, index = nodes.Count;
        double[] totalGradient = new double[outputs];
        double totalHessian = 0;
        foreach (int row in rows) {
            totalHessian += hessians[row];
            for (int output = 0; output < outputs; output++) {
                totalGradient[output] += gradients[row * outputs + output];
            }
        }
        nodes.Add(new Node(-1, 0, 0, 0, Array.ConvertAll(totalGradient, sum => (float) GradientBoosting.LeafWeight(sum, Math.Max(totalHessian, 1e-12), options.Regularization))));
        if (depth >= options.MaxDepth || rows.Length < 2 * options.SmallestLeaf) {
            return index;
        }

        int[] columns = [.. Enumerable.Range(0, table.Columns)];
        if (options.ColumnsPerSplit is int count && count < columns.Length) {
            random.Shuffle(columns);
            columns = columns[..count];
        }
        double bestGain = 1e-9;
        int bestColumn = -1;
        float bestLimit = 0;
        double[] left = new double[outputs];
        foreach (int column in columns) {
            float[] values = Array.ConvertAll(rows, row => table[row, column]);
            int[] order = [.. rows];
            Array.Sort(values, order);
            Array.Clear(left);
            double leftHessian = 0;
            for (int i = 0; i < order.Length - 1; i++) {
                leftHessian += hessians[order[i]];
                for (int output = 0; output < outputs; output++) {
                    left[output] += gradients[order[i] * outputs + output];
                }
                if (values[i] == values[i + 1] || i + 1 < options.SmallestLeaf || order.Length - i - 1 < options.SmallestLeaf) {
                    continue;
                }
                double gain = -options.SplitPenalty, rightHessian = Math.Max(totalHessian - leftHessian, 1e-12);
                for (int output = 0; output < outputs; output++) {
                    gain += GradientBoosting.SplitGain(left[output], Math.Max(leftHessian, 1e-12), totalGradient[output] - left[output], rightHessian, options.Regularization, 0);
                }
                if (gain > bestGain) {
                    float middle = values[i] + (values[i + 1] - values[i]) / 2;
                    (bestGain, bestColumn, bestLimit) = (gain, column, middle < values[i + 1] ? middle : values[i]);
                }
            }
        }
        if (bestColumn >= 0) {
            int yes = AddNode(table, gradients, hessians, Array.FindAll(rows, row => table[row, bestColumn] <= bestLimit), depth + 1);
            int no = AddNode(table, gradients, hessians, Array.FindAll(rows, row => table[row, bestColumn] > bestLimit), depth + 1);
            nodes[index] = nodes[index] with { Column = bestColumn, Limit = bestLimit, Left = yes, Right = no };
        }
        return index;
    }
}

/// <summary>Average of many trees, each fitted to random rows and columns.</summary>
/// <remarks>Use it for tables if you want good results without tuning anything. <see cref="BoostedTrees"/> are often a little better. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="RandomForest" /></example>
public sealed class RandomForest : ITableModel {
    private readonly DecisionTree[] trees;

    private RandomForest(DecisionTree[] trees) => this.trees = trees;

    /// <summary>Fits a classifier.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="labels">Class id of each row.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="treeCount">Number of trees.</param>
    /// <param name="options">Limits, or null for the usual ones: each split sees the square root of the columns.</param>
    /// <returns>The forest.</returns>
    public static RandomForest FitClasses(Tensor inputs, Tensor labels, int classCount, Random random, int treeCount = 100, TreeOptions? options = null)
        => Fit(inputs, labels.OneHot(classCount), random, treeCount, options ?? new TreeOptions { MaxDepth = 20, ColumnsPerSplit = (int) Math.Ceiling(Math.Sqrt(inputs.Size(1))) });

    /// <summary>Fits a forest that predicts numbers.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="targets">Wanted value of each row.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="treeCount">Number of trees.</param>
    /// <param name="options">Limits, or null for the usual ones: each split sees a third of the columns.</param>
    /// <returns>The forest.</returns>
    public static RandomForest FitValues(Tensor inputs, Tensor targets, Random random, int treeCount = 100, TreeOptions? options = null)
        => Fit(inputs, targets.Reshape(-1, 1), random, treeCount, options ?? new TreeOptions { MaxDepth = 20, ColumnsPerSplit = Math.Max(1, inputs.Size(1) / 3) });

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) => Tensor.Stack(0, [.. trees.AsParallel().AsOrdered().Select(tree => tree.Predict(inputs))]).Mean(0);

    private static RandomForest Fit(Tensor inputs, Tensor targets, Random random, int treeCount, TreeOptions options) {
        Table table = new(inputs);
        int[] seeds = [.. Enumerable.Range(0, treeCount).Select(_ => random.Next())];    // drawn first, so threads do not matter
        DecisionTree[] trees = new DecisionTree[treeCount];
        Parallel.For(0, treeCount, i => {
            Random own = new(seeds[i]);
            int[] rows = [.. Enumerable.Range(0, table.Rows).Select(_ => own.Next(table.Rows))];
            trees[i] = DecisionTree.Fit(table, targets, rows, options, own);
        });
        return new RandomForest(trees);
    }
}

/// <summary>Settings of <see cref="BoostedTrees"/>.</summary>
public sealed record BoostingOptions {
    /// <summary>Number of rounds. Each adds one tree per output.</summary>
    public int Rounds { get; init; } = 100;

    /// <summary>Share of each tree that is used. Smaller values need more rounds.</summary>
    public float LearningRate { get; init; } = 0.1f;

    /// <summary>Limits of each tree.</summary>
    public TreeOptions Tree { get; init; } = new() { MaxDepth = 4, Regularization = 1 };
}

/// <summary>Gradient boosting: each tree repairs the mistakes of the ones before. Often the best choice for tables.</summary>
/// <remarks>The first thing to try for tables. It needs no scaling. For images, sounds and texts, use networks. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="BoostedTrees" /></example>
public sealed class BoostedTrees : ITableModel {
    private readonly float[] start;
    private readonly DecisionTree[][] rounds;
    private readonly float learningRate;
    private readonly bool isClassifier;

    private BoostedTrees(float[] start, DecisionTree[][] rounds, float learningRate, bool isClassifier) {
        this.start = start;
        this.rounds = rounds;
        this.learningRate = learningRate;
        this.isClassifier = isClassifier;
    }

    /// <summary>Fits a classifier.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="labels">Class id of each row.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    /// <returns>The model.</returns>
    public static BoostedTrees FitClasses(Tensor inputs, Tensor labels, int classCount, BoostingOptions? options = null)
        => Fit(inputs, labels.OneHot(classCount), options ?? new BoostingOptions(), isClassifier: true);

    /// <summary>Fits a model that predicts numbers.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="targets">Wanted value of each row.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    /// <returns>The model.</returns>
    public static BoostedTrees FitValues(Tensor inputs, Tensor targets, BoostingOptions? options = null)
        => Fit(inputs, targets.Reshape(-1, 1), options ?? new BoostingOptions(), isClassifier: false);

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) {
        Tensor scores = Tensor.FromArray(start, 1, start.Length).Expand(inputs.Size(0), start.Length);
        foreach (DecisionTree[] round in rounds) {
            scores = scores + learningRate * Tensor.Cat(1, Array.ConvertAll(round, tree => tree.Predict(inputs)));
        }
        return isClassifier ? Nn.Activations.Softmax(scores) : scores;
    }

    private static BoostedTrees Fit(Tensor inputs, Tensor targets, BoostingOptions options, bool isClassifier) {
        Table table = new(inputs);
        int rows = table.Rows, outputs = targets.Size(1);
        Tensor mean = targets.Mean(0);
        float[] wanted = targets.ToArray(), start = (isClassifier ? mean.Clamp(1e-6f, 1).Log() : mean).ToArray();
        Tensor scores = Tensor.FromArray(start, 1, outputs).Expand(rows, outputs);
        int[] all = [.. Enumerable.Range(0, rows)];
        DecisionTree[][] rounds = new DecisionTree[options.Rounds][];
        for (int round = 0; round < options.Rounds; round++) {
            float[] current = (isClassifier ? Nn.Activations.Softmax(scores) : scores).ToArray();
            DecisionTree[] trees = new DecisionTree[outputs];
            Parallel.For(0, outputs, output => {
                double[] gradients = new double[rows], hessians = new double[rows];
                for (int row = 0; row < rows; row++) {
                    double value = current[row * outputs + output];
                    gradients[row] = value - wanted[row * outputs + output];
                    hessians[row] = isClassifier ? Math.Max(value * (1 - value), 1e-9) : 1;
                }
                trees[output] = DecisionTree.Grow(table, gradients, hessians, all, options.Tree, new Random(output));
            });
            rounds[round] = trees;
            scores = scores + options.LearningRate * Tensor.Cat(1, Array.ConvertAll(trees, tree => tree.Predict(inputs)));
        }
        return new BoostedTrees(start, rounds, options.LearningRate, isClassifier);
    }
}

/// <summary>Quick access to the cells of a matrix.</summary>
sealed class Table {
    private readonly float[] values;

    /// <summary>Copies a matrix.</summary>
    /// <param name="inputs">Tensor shaped [rows, columns] without missing values.</param>
    public Table(Tensor inputs) {
        if (inputs.Rank is not 2) {
            throw new ArgumentException("Expected [rows, columns].", nameof(inputs));
        }
        values = inputs.ToArray();
        if (Array.Exists(values, float.IsNaN)) {
            throw new ArgumentException("The table has missing values. Fill them first, for example with Tables.FillMissing.", nameof(inputs));
        }
        Rows = inputs.Size(0);
        Columns = inputs.Size(1);
    }

    /// <summary>Number of rows.</summary>
    public int Rows { get; }

    /// <summary>Number of columns.</summary>
    public int Columns { get; }

    /// <summary>One cell.</summary>
    public float this[int row, int column] => values[row * Columns + column];
}
