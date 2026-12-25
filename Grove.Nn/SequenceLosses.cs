using Grove.Core;

namespace Grove.Nn;

/// <summary>Losses for sequences without known timing. Unlike the float versions in <see cref="Losses"/>, gradients flow through them.</summary>
public static class SequenceLosses {
    /// <summary>Stands for the logarithm of 0. A real infinity would turn into NaN when subtracted.</summary>
    const float Impossible = -1e30f;

    /// <summary>CTC: the chance of all ways to stretch the labels over the time steps.</summary>
    /// <param name="logProbabilities">Log-probabilities shaped [time, classes].</param>
    /// <param name="labels">Wanted labels, without blanks.</param>
    /// <param name="blank">Class that means "no label".</param>
    /// <returns>The negative log-likelihood.</returns>
    public static Tensor Ctc(Tensor logProbabilities, int[] labels, int blank = 0) {
        int states = 2 * labels.Length + 1, steps = logProbabilities.Size(0), classes = logProbabilities.Size(1);
        int[] path = [.. Enumerable.Range(0, states).Select(state => state % 2 is 0 ? blank : labels[state / 2])];
        float[] scores = logProbabilities.ToArray();
        // Chances of everything up to a time step, and of everything after it, for each place in the labels.
        double[] before = new double[steps * states], after = new double[steps * states];
        Array.Fill(before, double.NegativeInfinity);
        Array.Fill(after, double.NegativeInfinity);
        for (int state = 0; state < Math.Min(2, states); state++) {
            before[state] = scores[path[state]];
            after[(steps - 1) * states + states - 1 - state] = 0;
        }
        for (int time = 1; time < steps; time++) {
            for (int state = 0; state < states; state++) {
                double sum = before[(time - 1) * states + state];
                sum = state >= 1 ? AddLogs(sum, before[(time - 1) * states + state - 1]) : sum;
                sum = CanSkipTo(state) ? AddLogs(sum, before[(time - 1) * states + state - 2]) : sum;
                before[time * states + state] = sum + scores[time * classes + path[state]];
            }
        }
        for (int time = steps - 2; time >= 0; time--) {
            for (int state = 0; state < states; state++) {
                double sum = After(state);
                sum = state + 1 < states ? AddLogs(sum, After(state + 1)) : sum;
                sum = state + 2 < states && CanSkipTo(state + 2) ? AddLogs(sum, After(state + 2)) : sum;
                after[time * states + state] = sum;

                double After(int next) => after[(time + 1) * states + next] + scores[(time + 1) * classes + path[next]];
            }
        }
        double total = AddLogs(before[^1], states > 1 ? before[^2] : double.NegativeInfinity);
        if (double.IsNegativeInfinity(total)) {
            return Tensor.Full(-Impossible);                            // no way to fit the labels in
        }
        // The slope of the loss is minus the share of each letter at each step, so the shares are all that the backward pass needs.
        float[] shares = new float[steps * classes];
        for (int time = 0; time < steps; time++) {
            for (int state = 0; state < states; state++) {
                shares[time * classes + path[state]] -= (float) Math.Exp(before[time * states + state] + after[time * states + state] - total);
            }
        }
        Tensor slope = (logProbabilities * Tensor.FromArray(shares, steps, classes)).Sum();
        return slope + (float) (-total - slope.Item());

        bool CanSkipTo(int state) => state >= 2 && path[state] != blank && path[state] != path[state - 2];
    }

    /// <summary>The logarithm of the sum of two chances that are given as logarithms.</summary>
    static double AddLogs(double a, double b) => double.IsNegativeInfinity(a) ? b : double.IsNegativeInfinity(b) ? a : Math.Max(a, b) + Math.Log(1 + Math.Exp(-Math.Abs(a - b)));

    /// <summary>RNN transducer loss from the scores along the wanted labels.</summary>
    /// <param name="blankLogProbabilities">Log-probability of moving on in time, shaped [time, labels + 1].</param>
    /// <param name="emitLogProbabilities">Log-probability of the next wanted label, shaped [time, labels].</param>
    /// <returns>The negative log-likelihood.</returns>
    public static Tensor Rnnt(Tensor blankLogProbabilities, Tensor emitLogProbabilities) {
        int timeSteps = blankLogProbabilities.Size(0), states = blankLogProbabilities.Size(1);
        Tensor earlier = Tensor.Where(Tensor.Arange(states).Unsqueeze(1).Ge(Tensor.Arange(states)), Tensor.Zeros(1), Tensor.Full(Impossible, 1));
        Tensor entering = Tensor.Where(Tensor.Arange(states).Eq(0f), Tensor.Zeros(1), Tensor.Full(Impossible, 1));
        Tensor forward = entering;
        for (int time = 0; time < timeSteps; time++) {
            // Emitting labels v..u within one step costs the difference of two running sums.
            Tensor emitted = emitLogProbabilities.Slice(0, time, time + 1).Squeeze(0).Pad(0, 1, 0).CumSum(0);
            forward = MathOps.LogSumExp((entering - emitted).Unsqueeze(0) + earlier, 1) + emitted;
            entering = forward + blankLogProbabilities.Slice(0, time, time + 1).Squeeze(0);
        }
        return -entering.Slice(0, states - 1, states).Sum();
    }

    static Tensor Shift(Tensor values, int places) => values.Pad(0, places, 0, value: Impossible).Slice(0, 0, values.Size(0));
}
