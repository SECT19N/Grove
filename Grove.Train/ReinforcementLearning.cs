using Grove.Core;

namespace Grove.Train;

public static class ReinforcementLearning {
    /// <summary>Discounted returns.</summary>
    public static float[] Returns(float[] rewards, float discount) {
        var returns = new float[rewards.Length];
        float running = 0;
        for (int time = rewards.Length - 1; time >= 0; time--) { running = rewards[time] + discount * running; returns[time] = running; }
        return returns;
    }

    public static Tensor ReinforceLoss(Tensor logProbabilities, Tensor returns) => -(logProbabilities * returns).Mean();

    public static void QUpdate(float[,] qTable, int state, int action, float reward, int nextState, bool done,
                               float learningRate = 0.1f, float discount = 0.99f) {
        float bestNext = float.NegativeInfinity;
        for (int nextAction = 0; nextAction < qTable.GetLength(1); nextAction++) bestNext = Math.Max(bestNext, qTable[nextState, nextAction]);
        float target = reward + (done ? 0 : discount * bestNext);
        qTable[state, action] += learningRate * (target - qTable[state, action]);
    }

    /// <summary>Generalized advantage estimation for one episode with no terminal masks.</summary>
    public static float[] Gae(float[] rewards, float[] values, float lastValue, float discount = 0.99f, float smoothing = 0.95f) {
        int timeSteps = rewards.Length;
        var advantages = new float[timeSteps];
        float running = 0;
        for (int time = timeSteps - 1; time >= 0; time--) {
            float nextValue = time + 1 < timeSteps ? values[time + 1] : lastValue;
            running = rewards[time] + discount * nextValue - values[time] + discount * smoothing * running;
            advantages[time] = running;
        }
        return advantages;
    }

    /// <summary>The clipped policy term only. The full loss adds a value loss and subtracts an entropy bonus.</summary>
    public static Tensor PpoLoss(Tensor logProbabilities, Tensor oldLogProbabilities, Tensor advantages, float clipRange = 0.2f) {
        var ratio = (logProbabilities - oldLogProbabilities.Detach()).Exp();
        var clippedRatio = ratio.Clamp(1 - clipRange, 1 + clipRange);
        return -(ratio * advantages).Minimum(clippedRatio * advantages).Mean();
    }

    /// <summary>Each answer's reward scored against its group.</summary>
    public static Tensor GrpoAdvantages(Tensor rewards)
        => (rewards - rewards.Mean()) / (MathOps.Std(rewards, 0) + 1e-4f);

    /// <summary>The log-probabilities are [answers, tokens]; mask [answers, tokens] marks real tokens; advantages [answers].</summary>
    public static Tensor GrpoLoss(Tensor logProbabilities, Tensor oldLogProbabilities, Tensor referenceLogProbabilities,
                                  Tensor advantages, Tensor mask, float clipRange = 0.2f, float klWeight = 0.04f) {
        var ratio = (logProbabilities - oldLogProbabilities.Detach()).Exp();
        var tokenAdvantages = advantages.Unsqueeze(1);
        var clippedRatio = ratio.Clamp(1 - clipRange, 1 + clipRange);
        var policyGain = (ratio * tokenAdvantages).Minimum(clippedRatio * tokenAdvantages);
        var logRatio = referenceLogProbabilities.Detach() - logProbabilities;
        var divergence = logRatio.Exp() - logRatio - 1f;
        var perToken = (policyGain - klWeight * divergence) * mask;
        return -(perToken.Sum(1) / mask.Sum(1)).Mean();
    }

    /// <summary>Reward model loss: the chosen answer should score above the rejected one.</summary>
    public static Tensor RewardLoss(Tensor chosenScores, Tensor rejectedScores)
        => (1f + (-(chosenScores - rejectedScores)).Exp()).Log().Mean();
}
