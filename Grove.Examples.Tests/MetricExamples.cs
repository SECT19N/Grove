namespace Grove.Examples.Tests;

public class MetricExamples : Example {
    [Fact]
    public void Right() {
        #region Accuracy
        Accuracy accuracy = new();
        accuracy.Update(Tensor.FromArray([2, 0, 0, 3], 2, 2), Tensor.FromArray([0, 0], 2));  // one batch: one right, one wrong
        accuracy.Update(Tensor.FromArray([5, 0], 1, 2), Tensor.FromArray([0], 1));  // another one: right
        double share = accuracy.Compute();  // 0.67. With a Trainer: Metrics = [new Accuracy()]
        #endregion
        Check.Close(0.6667, share, 1e-3);
    }

    [Fact]
    public void Confused() {
        #region ConfusionMetric
        ConfusionMetric f1 = ConfusionMetric.MacroF1(2);
        // 9 healthy people and 1 ill person, and a model that always says "healthy".
        Tensor scores = Tensor.Cat(1, Tensor.Ones(10, 1), Tensor.Zeros(10, 1));
        Tensor labels = Tensor.FromArray([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 10);
        f1.Update(scores, labels);

        double score = f1.Compute();  // 0.47, although 90 % of the answers are right
        int[,] counts = f1.Counts;  // which classes get mixed up
        #endregion
        Check.Close(0.4737, score, 1e-3);
        Assert.Equal(9, counts[0, 0]);
    }

    [Fact]
    public void Curve() {
        #region AreaUnderCurve
        AreaUnderCurve curve = new();
        curve.Update(Tensor.FromArray([-2, -1, 1, 3], 4), Tensor.FromArray([0, 1, 0, 1], 4));
        double area = curve.Compute();  // 0.75: 3 of the 4 pairs of a yes and a no are in the right order
        #endregion
        Check.Close(0.75, area);
    }

    [Fact]
    public void Own() {
        #region FunctionMetric
        // How far predictions are off on average, with sign: is the model always too high?
        FunctionMetric bias = new("bias", (prediction, target) => prediction - target);
        bias.Update(Tensor.FromArray([12, 11], 2), Tensor.FromArray([10, 10], 2));
        double mean = bias.Compute();  // 1.5
        #endregion
        Check.Close(1.5, mean);
    }

    [Fact]
    public void Values() {
        #region RegressionMetrics
        Tensor prediction = Tensor.FromArray([110, 190, 310], 3), target = Tensor.FromArray([100, 200, 300], 3);
        float error = RegressionMetrics.Mae(prediction, target);  // 10, in the unit of the target
        float share = RegressionMetrics.R2(prediction, target);  // 0.985; 1 is perfect, 0 is as good as always saying the mean
        #endregion
        Check.Close(10, error);
        Check.Close(0.985, share, 1e-3);
    }

    [Fact]
    public void Texts() {
        #region LanguageMetrics
        string[] written = "the cat sat on the mat".Split(' '), wanted = "the cat lay on the mat".Split(' ');
        double overlap = LanguageMetrics.RougeN(written, wanted, 1);  // 0.83: 5 of 6 words
        #endregion
        Check.Close(0.8333, overlap, 1e-3);
    }

    [Fact]
    public void Heard() {
        #region SpeechMetrics
        double words = SpeechMetrics.Wer("the cat sat", "the cat sat down");  // 0.25: 1 of 4 words is missing
        double letters = SpeechMetrics.Cer("tree", "free");  // 0.25
        #endregion
        Check.Close(0.25, words);
        Check.Close(0.25, letters);
    }

    [Fact]
    public void Letters() {
        #region LetterReader
        LetterReader letters = new(" abcdefghijklmnopqrstuvwxyz'");
        Tensor numbers = letters.Encode("hello");  // the target for CtcLoss
        #endregion
        Assert.Equal(5, numbers.ToArray().Length);
        Assert.Equal(28, letters.LetterCount);
    }
}
