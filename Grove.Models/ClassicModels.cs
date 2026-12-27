using Grove.Core;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Models;

/// <summary>Weighted sum of the columns, fitted exactly by least squares.</summary>
/// <remarks>Use it as a first yardstick for numbers, and if you want to know how much each column counts. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="LinearRegression" /></example>
/// <param name="Weights">One weight per column and output, [columns, outputs].</param>
/// <param name="Bias">Offset per output.</param>
public sealed record LinearRegression(Tensor Weights, Tensor Bias) : ITableModel {
    /// <summary>Fits the model.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="targets">Wanted values, [rows] or [rows, outputs].</param>
    /// <param name="ridge">Pull of the weights toward zero. A little helps when columns resemble each other.</param>
    /// <returns>The model.</returns>
    public static LinearRegression Fit(Tensor inputs, Tensor targets, float ridge = 0) {
        targets = targets.Rank is 1 ? targets.Unsqueeze(1) : targets;
        Tensor inputMean = inputs.Mean(0), targetMean = targets.Mean(0);
        Tensor centered = inputs - inputMean;                   // so the offset is not pulled toward zero
        Tensor weights = Linalg.Solve(centered.T.MatMul(centered) + ridge * Tensor.Eye(inputs.Size(1)), centered.T.MatMul(targets - targetMean));
        return new LinearRegression(weights, targetMean - inputMean.Unsqueeze(0).MatMul(weights).Squeeze(0));
    }

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) => inputs.MatMul(Weights) + Bias;
}

/// <summary>Linear classifier with one score per class.</summary>
/// <remarks>Use it as a first yardstick for classes. If a network is not better, the extra effort is not worth it. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="LogisticRegression" /></example>
/// <param name="Weights">One weight per column and class, [columns, classes].</param>
/// <param name="Bias">Offset per class.</param>
public sealed record LogisticRegression(Tensor Weights, Tensor Bias) : ITableModel {
    /// <summary>Fits the model with Adam on all rows at once.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="labels">Class id of each row.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="ridge">Pull of the weights toward zero.</param>
    /// <param name="steps">Number of updates.</param>
    /// <returns>The model.</returns>
    public static LogisticRegression Fit(Tensor inputs, Tensor labels, int classCount, float ridge = 1e-4f, int steps = 500) {
        Tensor mean = inputs.Mean(0), scale = MathOps.Std(inputs, 0, unbiased: false);
        scale = scale.MaskedFill(scale.Eq(0f), 1);
        Tensor scaled = (inputs - mean) / scale;
        Parameter weights = new() { Value = Tensor.Zeros(inputs.Size(1), classCount) }, bias = new() { Value = Tensor.Zeros(classCount) };
        Adam optimizer = new();
        for (int step = 0; step < steps; step++) {
            weights.ZeroGrad();
            bias.ZeroGrad();
            Tensor loss = Losses.MaskedCrossEntropy(scaled.MatMul(weights.Value) + bias.Value, labels) + ridge * weights.Value.Square().Sum();
            loss.Backward();
            optimizer.LearningRate = (float) Schedulers.Cosine(0.1, step, steps);
            optimizer.Step([weights, bias]);
        }
        // Undo the scaling, so the weights fit the original columns.
        Tensor plain = weights.Value.Detach() / scale.Unsqueeze(1);
        return new LogisticRegression(plain, bias.Value.Detach() - mean.Unsqueeze(0).MatMul(plain).Squeeze(0));
    }

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) => Activations.Softmax(inputs.MatMul(Weights) + Bias);
}

/// <summary>Groups rows around centers without needing labels.</summary>
/// <remarks>Use it to find groups of similar size if you can guess how many there are. For groups of any shape, use <see cref="Dbscan"/>. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="KMeans" /></example>
/// <param name="Centers">One center per group, [groups, columns].</param>
/// <param name="Spread">Mean squared distance of the training rows to their center.</param>
public sealed record KMeans(Tensor Centers, float Spread) {
    /// <summary>Finds the groups.</summary>
    /// <param name="inputs">Rows, [rows, columns].</param>
    /// <param name="groups">Number of groups.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="attempts">Fresh starts. The tightest result wins.</param>
    /// <param name="steps">Most rounds per attempt.</param>
    /// <returns>The model.</returns>
    public static KMeans Fit(Tensor inputs, int groups, Random random, int attempts = 5, int steps = 100)
        => Enumerable.Range(0, attempts).Select(_ => FitOnce(inputs, groups, random, steps)).MinBy(result => result.Spread)!;

    /// <summary>Finds the closest center.</summary>
    /// <param name="inputs">Rows, [rows, columns].</param>
    /// <returns>Group number of each row.</returns>
    public Tensor Assign(Tensor inputs) => Distances.Squared(inputs, Centers).Argmin(1);

    private static KMeans FitOnce(Tensor inputs, int groups, Random random, int steps) {
        int rows = inputs.Size(0);
        if (groups < 1 || groups > rows) {
            throw new ArgumentOutOfRangeException(nameof(groups), groups, "Use at least 1 group and at most one per row.");
        }
        // k-means++: each new center is a row, picked with a chance that grows with its distance to the others.
        Tensor centers = Row(inputs, random.Next(rows));
        while (centers.Size(0) < groups) {
            float[] distances = Distances.Squared(inputs, centers).Min(1).ToArray();
            double draw = random.NextDouble() * distances.Sum(distance => (double) distance);
            int next = 0;
            while (next < rows - 1 && (draw -= distances[next]) > 0) {
                next++;
            }
            centers = Tensor.Cat(0, centers, Row(inputs, next));
        }
        for (int step = 0; ; step++) {
            Tensor members = Distances.Squared(inputs, centers).Argmin(1).OneHot(groups);          // [rows, groups]
            Tensor counts = members.Sum(0).Unsqueeze(1);
            Tensor moved = Tensor.Where(counts.Gt(0), members.T.MatMul(inputs) / counts.Clamp(1, float.PositiveInfinity), centers);     // empty groups stay
            bool finished = step == steps - 1 || moved.ToArray().AsSpan().SequenceEqual(centers.ToArray());
            centers = moved;
            if (finished) {
                return new KMeans(centers, Distances.Squared(inputs, centers).Min(1).Mean().Item());
            }
        }
    }

    private static Tensor Row(Tensor inputs, int row) => inputs.Slice(0, row, row + 1);
}

/// <summary>Answers with the average of the most similar training rows. Scale the columns first.</summary>
/// <remarks>Use it for small tables. It learns nothing in advance, so predictions get slow with many rows. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="NearestNeighbors" /></example>
public sealed class NearestNeighbors : ITableModel {
    private readonly Tensor inputs;
    private readonly Tensor targets;
    private readonly int neighbors;

    private NearestNeighbors(Tensor inputs, Tensor targets, int neighbors) {
        this.inputs = inputs;
        this.targets = targets;
        this.neighbors = Math.Min(neighbors, inputs.Size(0));
    }

    /// <summary>Stores the rows of a classifier.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="labels">Class id of each row.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="neighbors">Rows that vote.</param>
    /// <returns>The model.</returns>
    public static NearestNeighbors FitClasses(Tensor inputs, Tensor labels, int classCount, int neighbors = 5) => new(inputs, labels.OneHot(classCount), neighbors);

    /// <summary>Stores the rows of a model that predicts numbers.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="targets">Wanted value of each row.</param>
    /// <param name="neighbors">Rows to average.</param>
    /// <returns>The model.</returns>
    public static NearestNeighbors FitValues(Tensor inputs, Tensor targets, int neighbors = 5) => new(inputs, targets.Reshape(-1, 1), neighbors);

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) {
        const int Chunk = 256;                                  // keeps the distance matrix small
        int rows = inputs.Size(0);
        return Tensor.Cat(0, [.. Enumerable.Range(0, (rows + Chunk - 1) / Chunk).Select(chunk => {
            Tensor part = inputs.Slice(0, chunk * Chunk, Math.Min(rows, (chunk + 1) * Chunk));
            Tensor closest = (-Distances.Squared(part, this.inputs)).TopK(neighbors, -1).Indices;
            return targets.IndexSelect(0, closest.Reshape(-1)).Reshape(part.Size(0), neighbors, -1).Mean(1);
        })]);
    }
}

/// <summary>Principal component analysis: keeps the directions in which rows differ most.</summary>
/// <remarks>Use it to draw tables with many columns, or to make them smaller before another model. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Pca" /></example>
/// <param name="Mean">Mean of each column.</param>
/// <param name="Components">Directions, most important first, [components, columns].</param>
/// <param name="ExplainedShare">Part of the total variance along each direction.</param>
public sealed record Pca(Tensor Mean, Tensor Components, Tensor ExplainedShare) {
    /// <summary>Finds the directions.</summary>
    /// <param name="inputs">Rows, [rows, columns].</param>
    /// <param name="components">Number of directions to keep.</param>
    /// <returns>The model.</returns>
    public static Pca Fit(Tensor inputs, int components) {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(components, inputs.Size(1));
        Tensor mean = inputs.Mean(0), centered = inputs - mean;
        (Tensor values, Tensor vectors) = Linalg.Eigh(centered.T.MatMul(centered) / inputs.Size(0));
        values = values.Flip(0).Clamp(0, float.PositiveInfinity);           // largest first
        return new Pca(mean, vectors.Flip(1).Slice(1, 0, components).T, values.Slice(0, 0, components) / values.Sum().Clamp(1e-30f, float.PositiveInfinity));
    }

    /// <summary>Describes rows by their position along the directions.</summary>
    /// <param name="inputs">Rows, [rows, columns].</param>
    /// <returns>Tensor shaped [rows, components].</returns>
    public Tensor Transform(Tensor inputs) => (inputs - Mean).MatMul(Components.T);

    /// <summary>Goes back to the original columns. What the dropped directions held is lost.</summary>
    /// <param name="reduced">Output of <see cref="Transform"/>.</param>
    /// <returns>Tensor shaped [rows, columns].</returns>
    public Tensor Restore(Tensor reduced) => reduced.MatMul(Components) + Mean;
}

/// <summary>Assumes that each column is normally distributed within a class, independent of the others.</summary>
/// <remarks>Use it as a very fast first try, also with few rows. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="NaiveBayes" /></example>
/// <param name="Means">Mean per class and column.</param>
/// <param name="Variances">Variance per class and column.</param>
/// <param name="LogShares">Logarithm of the share of each class.</param>
public sealed record NaiveBayes(Tensor Means, Tensor Variances, Tensor LogShares) : ITableModel {
    /// <summary>Fits the model.</summary>
    /// <param name="inputs">Training rows, [rows, columns].</param>
    /// <param name="labels">Class id of each row. Every class needs at least one row.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The model.</returns>
    public static NaiveBayes Fit(Tensor inputs, Tensor labels, int classCount) {
        Tensor members = labels.OneHot(classCount), counts = members.Sum(0).Unsqueeze(1);
        if (counts.Min(0).Item() is 0) {
            throw new ArgumentException("A class has no rows.", nameof(labels));
        }
        Tensor means = members.T.MatMul(inputs) / counts, errors = (inputs - members.MatMul(means)).Square();
        float smallest = 1e-9f * MathOps.Std(inputs, 0, unbiased: false).Square().Max(0).Item() + 1e-12f;       // constant columns would divide by 0
        return new NaiveBayes(means, members.T.MatMul(errors) / counts + smallest, (counts.Squeeze(1) / inputs.Size(0)).Log());
    }

    /// <inheritdoc/>
    public Tensor Predict(Tensor inputs) {
        Tensor distances = (inputs.Unsqueeze(1) - Means).Square() / Variances + Variances.Log();        // [rows, classes, columns]
        return Activations.Softmax(LogShares - 0.5f * distances.Sum(-1));
    }
}

/// <summary>Distances between rows.</summary>
static class Distances {
    /// <summary>Squared distance of every row of one matrix to every row of another.</summary>
    /// <param name="first">Tensor shaped [rows, columns].</param>
    /// <param name="second">Tensor shaped [others, columns].</param>
    /// <returns>Tensor shaped [rows, others].</returns>
    public static Tensor Squared(Tensor first, Tensor second)
        => (first.Square().Sum(1, keepDim: true) + second.Square().Sum(1) - 2f * first.MatMul(second.T)).Clamp(0, float.PositiveInfinity);
}
