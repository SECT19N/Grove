namespace Grove.Train;

/// <summary>What happens after an action.</summary>
/// <param name="State">The new state.</param>
/// <param name="Reward">Reward for the action.</param>
/// <param name="IsOver">The task has ended, for example because the pole fell. Nothing follows.</param>
/// <param name="IsCut">The time is up, although the task could go on.</param>
public readonly record struct StepResult(float[] State, float Reward, bool IsOver, bool IsCut = false);

/// <summary>A task that is learned by trying: a game, a control or a simulation with a fixed number of actions.</summary>
/// <remarks>Write one for your own game or simulation. Give small rewards on the way if the goal is hard to reach by chance. More in the <see href="https://sect19n.github.io/Grove/guides/learning-by-trying.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="IEnvironment" /></example>
public interface IEnvironment {
    /// <summary>How many numbers describe a state.</summary>
    int StateSize { get; }

    /// <summary>Number of possible actions.</summary>
    int ActionCount { get; }

    /// <summary>Starts a new episode.</summary>
    /// <param name="random">Random number source for the start.</param>
    /// <returns>The first state. Every state is an array of its own.</returns>
    float[] Reset(Random random);

    /// <summary>Does something.</summary>
    /// <param name="action">Number of the action, from 0.</param>
    /// <returns>What happened. After the end of an episode, call <see cref="Reset"/> first.</returns>
    StepResult Step(int action);
}

/// <summary>A pole stands on a cart and falls over unless the cart is pushed to the left (action 0) or to the right (action 1) at the right times. Each step gives a reward of 1.</summary>
/// <remarks>
/// <para>Use it to check that a method works before trying your own task.</para>
/// <para>The classic task with the usual constants: it is over when the pole leans by more than 12 degrees or the cart is 2.4 meters away from the middle, and is cut off after 500 steps. More in the <see href="https://sect19n.github.io/Grove/guides/learning-by-trying.html">guide</see>.</para>
/// </remarks>
public sealed class CartPole : IEnvironment {
    const double Gravity = 9.8, CartMass = 1, PoleMass = 0.1, HalfLength = 0.5, Force = 10, Seconds = 0.02, LargestAngle = 12 * Math.PI / 180, LargestDistance = 2.4;

    private readonly int longest;
    private double position, speed, angle, turning;
    private int steps;

    /// <summary>Creates the task.</summary>
    /// <param name="longest">Steps after which an episode is cut off.</param>
    public CartPole(int longest = 500) => this.longest = longest;

    /// <inheritdoc/>
    public int StateSize => 4;

    /// <inheritdoc/>
    public int ActionCount => 2;

    /// <inheritdoc/>
    public float[] Reset(Random random) {
        double Small() => random.NextDouble() * 0.1 - 0.05;
        (position, speed, angle, turning, steps) = (Small(), Small(), Small(), Small(), 0);
        return State();
    }

    /// <inheritdoc/>
    public StepResult Step(int action) {
        if (action is not (0 or 1)) {
            throw new ArgumentOutOfRangeException(nameof(action), action, "The actions are 0 and 1.");
        }
        (double sine, double cosine) = Math.SinCos(angle);
        double push = ((action is 1 ? Force : -Force) + PoleMass * HalfLength * turning * turning * sine) / (CartMass + PoleMass);
        double turningChange = (Gravity * sine - cosine * push) / (HalfLength * (4.0 / 3 - PoleMass * cosine * cosine / (CartMass + PoleMass)));
        double speedChange = push - PoleMass * HalfLength * turningChange * cosine / (CartMass + PoleMass);
        position += Seconds * speed;
        speed += Seconds * speedChange;
        angle += Seconds * turning;
        turning += Seconds * turningChange;
        steps++;
        bool isOver = Math.Abs(position) > LargestDistance || Math.Abs(angle) > LargestAngle;
        return new StepResult(State(), 1, isOver, !isOver && steps >= longest);
    }

    private float[] State() => [(float) position, (float) speed, (float) angle, (float) turning];
}

/// <summary>A task that is learned by trying, where an action is made of amounts: how far to steer, how much to heat, how strong to push.</summary>
/// <remarks>Train a <see cref="ContinuousAgent"/> on it. If there are only a few possible actions, use <see cref="IEnvironment"/>. More in the <see href="https://sect19n.github.io/Grove/guides/learning-by-trying.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="IContinuousEnvironment" /></example>
public interface IContinuousEnvironment {
    /// <summary>How many numbers describe a state.</summary>
    int StateSize { get; }

    /// <summary>How many numbers make one action, such as 2 for steering and gas.</summary>
    int ActionSize { get; }

    /// <summary>Starts a new episode.</summary>
    /// <param name="random">Random number source for the start.</param>
    /// <returns>The first state. Every state is an array of its own.</returns>
    float[] Reset(Random random);

    /// <summary>Does something.</summary>
    /// <param name="action">Numbers from -1 to 1. The task turns them into its own units.</param>
    /// <returns>What happened. After the end of an episode, call <see cref="Reset"/> first.</returns>
    StepResult Step(float[] action);
}

/// <summary>A pendulum hangs on a motor that is too weak to lift it. It has to be swung higher and higher, and then kept upright with as little force as possible.</summary>
/// <remarks>
/// <para>Use it to check that a method works before trying your own task. An agent that does nothing gets about -1200 per episode, and a good one about -150. It is never 0, because the swinging takes time.</para>
/// <para>The classic task with the usual constants. The action is the force of the motor, where 1 is the largest. The state is the cosine and sine of the angle and the speed. Each episode is cut off after 200 steps. More in the <see href="https://sect19n.github.io/Grove/guides/learning-by-trying.html">guide</see>.</para>
/// </remarks>
public sealed class Pendulum : IContinuousEnvironment {
    const double Gravity = 10, Mass = 1, Length = 1, Seconds = 0.05, LargestForce = 2, LargestSpeed = 8;

    private readonly int longest;
    private double angle, speed;
    private int steps;

    /// <summary>Creates the task.</summary>
    /// <param name="longest">Steps after which an episode is cut off.</param>
    public Pendulum(int longest = 200) => this.longest = longest;

    /// <inheritdoc/>
    public int StateSize => 3;

    /// <inheritdoc/>
    public int ActionSize => 1;

    /// <inheritdoc/>
    public float[] Reset(Random random) {
        (angle, speed, steps) = ((2 * random.NextDouble() - 1) * Math.PI, 2 * random.NextDouble() - 1, 0);
        return State();
    }

    /// <inheritdoc/>
    public StepResult Step(float[] action) {
        if (action is not [>= -1 and <= 1]) {
            throw new ArgumentException($"The action is one number from -1 to 1, not [{string.Join(", ", action)}].", nameof(action));
        }
        double force = LargestForce * action[0], lean = Math.IEEERemainder(angle, 2 * Math.PI);                 // 0 is upright
        double cost = lean * lean + 0.1 * speed * speed + 0.001 * force * force;
        speed = Math.Clamp(speed + Seconds * (3 * Gravity / (2 * Length) * Math.Sin(angle) + 3 / (Mass * Length * Length) * force), -LargestSpeed, LargestSpeed);
        angle += Seconds * speed;
        steps++;
        return new StepResult(State(), (float) -cost, IsOver: false, IsCut: steps >= longest);
    }

    private float[] State() => [(float) Math.Cos(angle), (float) Math.Sin(angle), (float) speed];
}
