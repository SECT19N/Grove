namespace Grove.Metrics.Tests;

/// <summary>Tests for classification scores.</summary>
public class ClassificationTests {
    /// <summary>Sample logits shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor Logits() => Check.Of([3, 2, 1, 1, 2, 3], 2, 3);

    /// <summary>Fraction of correct predictions.</summary>
    [Fact] public void Accuracy() => Check.Close(0.5, ClassificationMetrics.Accuracy(Logits(), Check.Of([0, 1], 2)));

    /// <summary>A target among the k best counts as correct.</summary>
    [Fact] public void TopKAccuracy() => Check.Close(1, ClassificationMetrics.TopKAccuracy(Logits(), Check.Of([0, 1], 2), 2));

    /// <summary>Confusion matrix, precision, recall and F1.</summary>
    [Fact]
    public void ConfusionAndPrf() {
        int[,] confusion = ClassificationMetrics.Confusion([0, 0, 1, 1], [0, 1, 1, 1], 2);
        Assert.Equal(new[,] { { 1, 1 }, { 0, 2 } }, confusion);
        (double precision, double recall, double f1) = ClassificationMetrics.Prf(confusion, 1);
        Check.Close(2.0 / 3, precision); Check.Close(1, recall); Check.Close(0.8, f1);
    }

    /// <summary>A class that never appears scores 0.</summary>
    [Fact]
    public void AbsentClassScoresZero() {
        (double precision, double recall, double f1) = ClassificationMetrics.Prf(new int[2, 2], 0);
        Assert.Equal((0, 0, 0), (precision, recall, f1));
    }

    /// <summary>Area under the ROC curve.</summary>
    [Fact] public void Auc() => Check.Close(0.75, ClassificationMetrics.Auc([0.9f, 0.4f, 0.6f, 0.1f], [true, true, false, false]));

    /// <summary>Equal scores count as half a win.</summary>
    [Fact] public void AucCountsTiesAsHalf() => Check.Close(0.5, ClassificationMetrics.Auc([0.5f, 0.5f], [true, false]));
}

/// <summary>Tests for regression scores.</summary>
public class RegressionTests {
    /// <summary>Sample targets shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor MakeTarget() => Check.Of([1, 2, 3], 3);

    /// <summary>Root mean squared error.</summary>
    [Fact] public void Rmse() => Check.Close(2, RegressionMetrics.Rmse(Check.Of([3, 4, 5], 3), MakeTarget()));

    /// <summary>A perfect fit scores 1.</summary>
    [Fact] public void R2OfPerfectFitIsOne() => Check.Close(1, RegressionMetrics.R2(MakeTarget(), MakeTarget()));

    /// <summary>Predicting the mean scores 0.</summary>
    [Fact] public void R2OfMeanPredictorIsZero() => Check.Close(0, RegressionMetrics.R2(Check.Of([2, 2, 2], 3), MakeTarget()));
}

/// <summary>Tests for text scores.</summary>
public class LanguageTests {
    /// <summary>Splits a sentence into words.</summary>
    /// <returns>The words.</returns>
    /// <param name="text">Sentence to split.</param>
    static string[] Words(string text) => text.Split(' ');

    /// <summary>A uniform guess has perplexity equal to the vocabulary size.</summary>
    [Fact]
    public void PerplexityOfUniformLogitsIsVocabularySize()
        => Check.Close(4, LanguageMetrics.Perplexity(Tensor.Zeros(2, 4), Check.Of([0, 3], 2)));

    /// <summary>Repeated n-grams are counted.</summary>
    [Fact]
    public void NGramsAreCounted() {
        Dictionary<string, int> counts = LanguageMetrics.NGrams(Words("a b a b"), 2);
        Assert.Equal(2, counts["a b"]);
        Assert.Equal(1, counts["b a"]);
    }

    /// <summary>Identical text scores 1.</summary>
    [Fact] public void BleuOfExactMatchIsOne() => Check.Close(1, LanguageMetrics.Bleu(Words("a b c d e"), Words("a b c d e")));

    /// <summary>Output shorter than the reference scores lower.</summary>
    [Fact] public void BleuPenalizesShortOutput() => Check.Close(Math.Exp(-0.25), LanguageMetrics.Bleu(Words("a b c d"), Words("a b c d e")));

    /// <summary>Text with no shared words scores 0.</summary>
    [Fact] public void BleuWithNoMatchIsZero() => Check.Close(0, LanguageMetrics.Bleu(Words("x y z w"), Words("a b c d")));

    /// <summary>ROUGE-N measures how much of the reference is found.</summary>
    [Fact] public void RougeNIsRecall() => Check.Close(0.5, LanguageMetrics.RougeN(Words("a b"), Words("a b c d"), 1));

    /// <summary>Longest common subsequence.</summary>
    [Fact] public void Lcs() => Assert.Equal(3, LanguageMetrics.Lcs(Words("a x b c"), Words("a b y c")));

    /// <summary>Score based on the longest common subsequence.</summary>
    [Fact] public void RougeL() => Check.Close(2.0 / 3, LanguageMetrics.RougeL(Words("a b"), Words("a b c d")));
}

/// <summary>Tests for speech scores.</summary>
public class SpeechTests {
    /// <summary>Edit distance.</summary>
    [Fact] public void Levenshtein() => Assert.Equal(3, SpeechMetrics.Levenshtein("kitten".ToCharArray(), "sitting".ToCharArray()));

    /// <summary>Word error rate.</summary>
    [Fact] public void Wer() => Check.Close(1.0 / 3, SpeechMetrics.Wer("the  cat sat", "the bat sat"));

    /// <summary>Character error rate.</summary>
    [Fact] public void Cer() => Check.Close(0.25, SpeechMetrics.Cer("abcd", "abce"));

    /// <summary>The energy coefficient is ignored.</summary>
    [Fact]
    public void McdSkipsTheFirstCoefficient() {
        float[,] reference = new float[,] { { 9, 1 } };
        float[,] predicted = new float[,] { { 0, 0 } };
        Check.Close(10 / Math.Log(10) * Math.Sqrt(2), SpeechMetrics.Mcd(reference, predicted));
    }
}

/// <summary>Tests for image and detection scores.</summary>
public class VisionTests {
    /// <summary>Overlap of two boxes.</summary>
    [Fact] public void BoxIou() => Check.Close(1.0 / 7, VisionMetrics.BoxIou([0, 0, 2, 2], [1, 1, 3, 3]));

    /// <summary>Boxes that do not touch score 0.</summary>
    [Fact] public void DisjointBoxes() => Check.Close(0, VisionMetrics.BoxIou([0, 0, 1, 1], [2, 2, 3, 3]));

    /// <summary>Area under the precision and recall curve.</summary>
    [Fact] public void AveragePrecision() => Check.Close(5.0 / 6, VisionMetrics.AveragePrecision([true, false, true], 2));

    /// <summary>Overlap of two masks.</summary>
    [Fact] public void Dice() => Check.Close(0.5, VisionMetrics.Dice(Check.Of([1, 1, 0], 3), Check.Of([1, 0, 1], 3)));

    /// <summary>Peak signal to noise ratio.</summary>
    [Fact] public void Psnr() => Check.Close(20, VisionMetrics.Psnr(Check.Of([0, 0], 2), Check.Of([0.1f, 0.1f], 2)), 1e-3);

    /// <summary>Identical images have similarity 1.</summary>
    [Fact]
    public void SsimOfIdenticalImagesIsOne() {
        Tensor image = Check.Of([0.1f, 0.5f, 0.9f, 0.3f], 2, 2);
        Check.Close(1, VisionMetrics.SsimGlobal(image, image));
    }

    /// <summary>Covariance of feature columns.</summary>
    [Fact]
    public void Covariance()
        => Check.Close([2, 2], [2, 2, 2, 2], VisionMetrics.Covariance(Check.Of([0, 0, 2, 2], 2, 2)));

    /// <summary>The same features have distance 0.</summary>
    [Fact]
    public void FidOfSameFeaturesIsZero() {
        Tensor features = Check.Of([0, 0, 1, 0, 0, 1, 1, 1], 4, 2);
        Check.Close(0, VisionMetrics.Fid(features, features), 1e-3);
    }

    /// <summary>A shift gives a distance equal to the shift squared.</summary>
    [Fact]
    public void FidOfShiftedFeaturesIsSquaredShift() {
        Tensor features = Check.Of([0, 0, 1, 0, 0, 1, 1, 1], 4, 2);
        Check.Close(8, VisionMetrics.Fid(features, features + 2), 1e-2);
    }
}
