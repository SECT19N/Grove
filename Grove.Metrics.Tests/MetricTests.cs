namespace Grove.Metrics.Tests;

public class ClassificationTests {
    static Tensor Logits() => Check.Of([3, 2, 1, 1, 2, 3], 2, 3);

    [Fact] public void Accuracy() => Check.Close(0.5, ClassificationMetrics.Accuracy(Logits(), Check.Of([0, 1], 2)));
    [Fact] public void TopKAccuracy() => Check.Close(1, ClassificationMetrics.TopKAccuracy(Logits(), Check.Of([0, 1], 2), 2));

    [Fact]
    public void ConfusionAndPrf() {
        var confusion = ClassificationMetrics.Confusion([0, 0, 1, 1], [0, 1, 1, 1], 2);
        Assert.Equal(new[,] { { 1, 1 }, { 0, 2 } }, confusion);
        var (precision, recall, f1) = ClassificationMetrics.Prf(confusion, 1);
        Check.Close(2.0 / 3, precision); Check.Close(1, recall); Check.Close(0.8, f1);
    }

    [Fact]
    public void AbsentClassScoresZero() {
        var (precision, recall, f1) = ClassificationMetrics.Prf(new int[2, 2], 0);
        Assert.Equal((0, 0, 0), (precision, recall, f1));
    }

    [Fact] public void Auc() => Check.Close(0.75, ClassificationMetrics.Auc([0.9f, 0.4f, 0.6f, 0.1f], [true, true, false, false]));
    [Fact] public void AucCountsTiesAsHalf() => Check.Close(0.5, ClassificationMetrics.Auc([0.5f, 0.5f], [true, false]));
}

public class RegressionTests {
    static Tensor MakeTarget() => Check.Of([1, 2, 3], 3);

    [Fact] public void Rmse() => Check.Close(2, RegressionMetrics.Rmse(Check.Of([3, 4, 5], 3), MakeTarget()));
    [Fact] public void R2OfPerfectFitIsOne() => Check.Close(1, RegressionMetrics.R2(MakeTarget(), MakeTarget()));
    [Fact] public void R2OfMeanPredictorIsZero() => Check.Close(0, RegressionMetrics.R2(Check.Of([2, 2, 2], 3), MakeTarget()));
}

public class LanguageTests {
    static string[] Words(string text) => text.Split(' ');

    [Fact]
    public void PerplexityOfUniformLogitsIsVocabularySize()
        => Check.Close(4, LanguageMetrics.Perplexity(Tensor.Zeros(2, 4), Check.Of([0, 3], 2)));

    [Fact]
    public void NGramsAreCounted() {
        var counts = LanguageMetrics.NGrams(Words("a b a b"), 2);
        Assert.Equal(2, counts["a b"]);
        Assert.Equal(1, counts["b a"]);
    }

    [Fact] public void BleuOfExactMatchIsOne() => Check.Close(1, LanguageMetrics.Bleu(Words("a b c d e"), Words("a b c d e")));
    [Fact] public void BleuPenalizesShortOutput() => Check.Close(Math.Exp(-0.25), LanguageMetrics.Bleu(Words("a b c d"), Words("a b c d e")));
    [Fact] public void BleuWithNoMatchIsZero() => Check.Close(0, LanguageMetrics.Bleu(Words("x y z w"), Words("a b c d")));
    [Fact] public void RougeNIsRecall() => Check.Close(0.5, LanguageMetrics.RougeN(Words("a b"), Words("a b c d"), 1));
    [Fact] public void Lcs() => Assert.Equal(3, LanguageMetrics.Lcs(Words("a x b c"), Words("a b y c")));
    [Fact] public void RougeL() => Check.Close(2.0 / 3, LanguageMetrics.RougeL(Words("a b"), Words("a b c d")));
}

public class SpeechTests {
    [Fact] public void Levenshtein() => Assert.Equal(3, SpeechMetrics.Levenshtein("kitten".ToCharArray(), "sitting".ToCharArray()));
    [Fact] public void Wer() => Check.Close(1.0 / 3, SpeechMetrics.Wer("the  cat sat", "the bat sat"));
    [Fact] public void Cer() => Check.Close(0.25, SpeechMetrics.Cer("abcd", "abce"));

    [Fact]
    public void McdSkipsTheFirstCoefficient() {
        var reference = new float[,] { { 9, 1 } };
        var predicted = new float[,] { { 0, 0 } };
        Check.Close(10 / Math.Log(10) * Math.Sqrt(2), SpeechMetrics.Mcd(reference, predicted));
    }
}

public class VisionTests {
    [Fact] public void BoxIou() => Check.Close(1.0 / 7, VisionMetrics.BoxIou([0, 0, 2, 2], [1, 1, 3, 3]));
    [Fact] public void DisjointBoxes() => Check.Close(0, VisionMetrics.BoxIou([0, 0, 1, 1], [2, 2, 3, 3]));
    [Fact] public void AveragePrecision() => Check.Close(5.0 / 6, VisionMetrics.AveragePrecision([true, false, true], 2));
    [Fact] public void Dice() => Check.Close(0.5, VisionMetrics.Dice(Check.Of([1, 1, 0], 3), Check.Of([1, 0, 1], 3)));
    [Fact] public void Psnr() => Check.Close(20, VisionMetrics.Psnr(Check.Of([0, 0], 2), Check.Of([0.1f, 0.1f], 2)), 1e-3);

    [Fact]
    public void SsimOfIdenticalImagesIsOne() {
        var image = Check.Of([0.1f, 0.5f, 0.9f, 0.3f], 2, 2);
        Check.Close(1, VisionMetrics.SsimGlobal(image, image));
    }

    [Fact]
    public void Covariance()
        => Check.Close([2, 2], [2, 2, 2, 2], VisionMetrics.Covariance(Check.Of([0, 0, 2, 2], 2, 2)));

    [Fact]
    public void FidOfSameFeaturesIsZero() {
        var features = Check.Of([0, 0, 1, 0, 0, 1, 1, 1], 4, 2);
        Check.Close(0, VisionMetrics.Fid(features, features), 1e-3);
    }

    [Fact]
    public void FidOfShiftedFeaturesIsSquaredShift() {
        var features = Check.Of([0, 0, 1, 0, 0, 1, 1, 1], 4, 2);
        Check.Close(8, VisionMetrics.Fid(features, features + 2), 1e-2);
    }
}
