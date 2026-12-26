using Grove.Core;

namespace Grove.Train;

/// <summary>Returns, advantages and policy losses.</summary>
public static class ReinforcementLearning {
    /// <summary>Discounted returns.</summary>
    /// <param name="rewards">Reward at each time step.</param>
    /// <param name="discount">How much future rewards count.</param>
    /// <returns>The discounted return of each step.</returns>
    public static float[] Returns(float[] rewards, float discount) {
        float[] returns = new float[rewards.Length];
        float running = 0;
        for (int time = rewards.Length - 1; time >= 0; time--) { running = rewards[time] + discount * running; returns[time] = running; }
        return returns;
    }

    /// <summary>Policy gradient loss.</summary>
    /// <param name="logProbabilities">Log-probability of each action taken.</param>
    /// <param name="returns">Return that followed each action.</param>
    /// <returns>The loss.</returns>
    public static Tensor ReinforceLoss(Tensor logProbabilities, Tensor returns) => -(logProbabilities * returns).Mean();

    /// <summary>One Q-learning update of the table.</summary>
    /// <param name="qTable">Value of each state and action.</param>
    /// <param name="state">State before the action.</param>
    /// <param name="action">Action taken.</param>
    /// <param name="reward">Reward received.</param>
    /// <param name="nextState">State after the action.</param>
    /// <param name="done">True if the episode ended.</param>
    /// <param name="learningRate">How far to move toward the new estimate.</param>
    /// <param name="discount">How much future rewards count.</param>
    public static void QUpdate(float[,] qTable, int state, int action, float reward, int nextState, bool done,
                               float learningRate = 0.1f, float discount = 0.99f) {
        float bestNext = float.NegativeInfinity;
        for (int nextAction = 0; nextAction < qTable.GetLength(1); nextAction++) {
            bestNext = Math.Max(bestNext, qTable[nextState, nextAction]);
        }
        float target = reward + (done ? 0 : discount * bestNext);
        qTable[state, action] += learningRate * (target - qTable[state, action]);
    }

    /// <summary>Generalized advantage estimation for one episode with no terminal masks.</summary>
    /// <param name="rewards">Reward at each time step.</param>
    /// <param name="values">Predicted value at each time step.</param>
    /// <param name="lastValue">Predicted value after the last step.</param>
    /// <param name="discount">How much future rewards count.</param>
    /// <param name="smoothing">Trade-off between bias and variance (lambda).</param>
    /// <returns>The advantage of each step.</returns>
    public static float[] Gae(float[] rewards, float[] values, float lastValue, float discount = 0.99f, float smoothing = 0.95f) {
        int timeSteps = rewards.Length;
        float[] advantages = new float[timeSteps];
        float running = 0;
        for (int time = timeSteps - 1; time >= 0; time--) {
            float nextValue = time + 1 < timeSteps ? values[time + 1] : lastValue;
            running = rewards[time] + discount * nextValue - values[time] + discount * smoothing * running;
            advantages[time] = running;
        }
        return advantages;
    }

    /// <summary>Generalized advantage estimation for steps that may belong to several episodes, one after another.</summary>
    /// <param name="rewards">Reward of each step.</param>
    /// <param name="values">Predicted value of the state before each step.</param>
    /// <param name="nextValues">Predicted value of the state after each step, before the environment starts again.</param>
    /// <param name="isOver">The task ended with this step, so nothing follows.</param>
    /// <param name="isLast">The episode ended with this step, because the task is over or because the time was up. The value of the next state counts only in the second case.</param>
    /// <param name="discount">How much the next step counts compared to this one.</param>
    /// <param name="smoothing">0 trusts the predicted values, 1 trusts the real rewards.</param>
    /// <returns>How much better each action was than expected.</returns>
    public static float[] Gae(float[] rewards, float[] values, float[] nextValues, bool[] isOver, bool[] isLast, float discount = 0.99f, float smoothing = 0.95f) {
        float[] advantages = new float[rewards.Length];
        float running = 0;
        for (int time = rewards.Length - 1; time >= 0; time--) {
            float surprise = rewards[time] + (isOver[time] ? 0 : discount * nextValues[time]) - values[time];
            running = surprise + (isLast[time] ? 0 : discount * smoothing * running);
            advantages[time] = running;
        }
        return advantages;
    }

    /// <summary>The clipped policy term only. The full loss adds a value loss and subtracts an entropy bonus.</summary>
    /// <param name="logProbabilities">Log-probabilities from the current policy.</param>
    /// <param name="oldLogProbabilities">Log-probabilities from the policy that acted.</param>
    /// <param name="advantages">How much better each action was than expected.</param>
    /// <param name="clipRange">How far the policy ratio may move from 1.</param>
    /// <returns>The loss.</returns>
    public static Tensor PpoLoss(Tensor logProbabilities, Tensor oldLogProbabilities, Tensor advantages, float clipRange = 0.2f) {
        Tensor ratio = (logProbabilities - oldLogProbabilities.Detach()).Exp();
        Tensor clippedRatio = ratio.Clamp(1 - clipRange, 1 + clipRange);
        return -(ratio * advantages).Minimum(clippedRatio * advantages).Mean();
    }

    /// <summary>Each answer's reward scored against its group.</summary>
    /// <param name="rewards">One reward per answer in the group.</param>
    /// <returns>Normalized advantages within each group.</returns>
    public static Tensor GrpoAdvantages(Tensor rewards)
        => (rewards - rewards.Mean()) / (MathOps.Std(rewards, 0) + 1e-4f);

    /// <summary>Group relative policy optimization loss.</summary>
    /// <param name="logProbabilities">From the current policy.</param>
    /// <param name="oldLogProbabilities">From the policy that wrote the answers.</param>
    /// <param name="referenceLogProbabilities">From the frozen reference model.</param>
    /// <param name="advantages">One per answer.</param>
    /// <param name="mask">1 for real tokens, 0 for padding.</param>
    /// <param name="clipRange">How far the policy ratio may move from 1.</param>
    /// <param name="klWeight">Penalty for drifting from the reference model.</param>
    /// <returns>The loss.</returns>
    public static Tensor GrpoLoss(Tensor logProbabilities, Tensor oldLogProbabilities, Tensor referenceLogProbabilities,
                                  Tensor advantages, Tensor mask, float clipRange = 0.2f, float klWeight = 0.04f) {
        Tensor ratio = (logProbabilities - oldLogProbabilities.Detach()).Exp();
        Tensor tokenAdvantages = advantages.Unsqueeze(1);
        Tensor clippedRatio = ratio.Clamp(1 - clipRange, 1 + clipRange);
        Tensor policyGain = (ratio * tokenAdvantages).Minimum(clippedRatio * tokenAdvantages);
        Tensor logRatio = referenceLogProbabilities.Detach() - logProbabilities;
        Tensor divergence = logRatio.Exp() - logRatio - 1f;
        Tensor perToken = (policyGain - klWeight * divergence) * mask;
        return -(perToken.Sum(1) / mask.Sum(1)).Mean();
    }

    /// <summary>Reward model loss: the chosen answer should score above the rejected one.</summary>
    /// <param name="chosenScores">Scores of the preferred answers.</param>
    /// <param name="rejectedScores">Scores of the rejected answers.</param>
    /// <returns>The loss.</returns>
    public static Tensor RewardLoss(Tensor chosenScores, Tensor rejectedScores)
        => (rejectedScores - chosenScores).Softplus().Mean();
}
