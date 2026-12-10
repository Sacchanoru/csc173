# Ask, Verify, Teach: Deep RL

Pair number: · Partner 1: (name, student ID, AI tool) · Partner 2: (name, student ID, AI tool) · Partner 3 (group of 3 only):

## Warm-up (each partner, before comparing)

Partner 1:
W1. In supervised learning someone gives you the right answer. What does a reinforcement learning agent get instead?

- A reward, so something like if, let's say I try to train an agent that has four limbs to be able to walk, I would reward it for like let's say its 2 feet touch the floor or sumthin at the same time and then maybe also the angle of how the feet touch? idk, something like that, like let's say that action would give like +5 points or something.
  W2. An agent can get +2 now or +10 nine steps later. Guess the discount factor γ at which it stops waiting for the +10: γ ≈ \_\_\_\_
- I do not know, maybe like 0.676767
  W3. In a 3×3 grid where every move has a 10% chance to slip, would you rather walk next to a cliff or take a longer path through the middle? Why?
- I would take the longer path through the middle. Personally I think that as like, the amount of moves get bigger and bigger, then maybe in average the uh chance of the slip happening is maybe worse?

Partner 2: W1 … W2 … W3 …

## Station A (Partner 1)

Explore:
A1. Slide 5: press Keep learning (speed fast). At which episode did the robot first reach the trophy? After how many episodes did it reach the trophy in 10 of the last 10? How many steps does its final route take?

- It first reached the trophy at episode 10
- then it reached the trophy in 10 of the last 10 episodes on episode 26
- and lastly, for the final route, the shortest path was 16 steps

A2. Slide 6: step through the whole loop until the episode ends. Copy the trajectory (S₀, A₀, R₁, S₁, …) and the total reward.

- Trajectory:
  S0 = level start, A0 = Right, R1= 0,
  S1 = enemy ahead, A1 = Jump, R2 = +1,
  S2 = coin above, A2 = Jump, R3 = +5,
  S3 = pipe ahead, A3 = Right, R4 = 0,
  S4 = flag in sight, A4 = Right, R5 = +10,
  S5 = episode ends (terminal)
- Total reward: 0 + 1 + 5 + 0 + 10 = 16 (matches the demo's "Total reward 16")

A3. Slide 8: find the γ where the agent switches from Feast later to Snack now. Record G(snack) and G(feast) at γ = 0.8 and γ = 0.9.

- Switch from Feast later to Snack now at y = 0.836
  at y = 0.83 the snack still wins: G(feast) = 1.87 < 2.00
- y = 0.8: the G(snack) is 2.00 while G(feast) is 10 × 0.134 = 1.34, so right now, agent prefers Snack now (short-sighted)
- y = 0.9: the G(snack) is 2.00 while G(feast) is 10 × 0.387 = 3.87, so right now, agent prefers Feast later (far-sighted)

Verify:

1. Markov property examples (AI log row 1) ✅
   - Chess "holds": correct. Slide 7 says the future depends only on the current state and action. The board position alone decides every legal move, and how the pieces got there doesn't matter.
   - Pong single frame "fails": correct. One frame shows where the ball is but not its direction or speed, so you need past frames(history). That breaks the Markov property as slide 7 defines it.

2. y analogy "impatience for money" (AI log row 1) ✅
   - Matches slide 7: y near 0 = short-sighted, y near 1 = far-sighted.
   - Matches what I saw on slide 8 (A3): at y = 0.8 the agent took the snack now (short-sighted); at y = 0.9 it waited for the feast (far-sighted). Gemini's y = 0 -> "only cash today" and y = 0.99 -> "willing to wait" point the same way.

3. G₀ calculation (AI log row 2) ✅
   - Exponents correct: R₁ gets γ^0, R₂ gets γ^1, … R₅ gets γ^4, same as slide 7's
     Gₜ = Rₜ₊₁ + yRₜ₊₂ + (y^2)Rₜ₊₃ + ⋯ with t = 0.
   - My calculator:
     0.9^0 × 0 = 0
     0.9^1 × 1 = 0.9
     0.9^2 × 5 = 0.81 × 5 = 4.05
     0.9^3 × 0 = 0
     0.9^4 × 10 = 0.6561 × 10 = 6.561
     Sum = 11.511, same as Gemini.
   - Sanity check: 11.511 < 16 (the undiscounted total from A2), as expected, because later rewards are shrunk by γ.

4. Trial and error (AI log row 3) ✅
   - Gemini: early episodes are mostly random dead ends with a few lucky trophies, the trophy rate rises toward 100%; steps per episode drop and settle near the shortest path.
   - Matches slide 5 (my A1): episodes 1–9 failed, first trophy at episode 10, 10 of the last 10 by episode 26. Steps fell toward the 16-step shortest path (21 at episode 27, still improving). Early episodes ranged from about 8 to 93 steps, which fits Gemini's "erratic early runs."

5. Why the reward is Rₜ₊₁ (AI log row 4) ✅
   - Gemini: the agent sees Sₜ, picks Aₜ, and then the environment returns Rₜ₊₁ and Sₜ₊₁ together from the same transition.
   - Matches slide 6: "Reward (Rₜ₊₁) … received after the action Aₜ is taken." In my A2 demo, after A₀ = Right the environment returned R₁ = 0 and S₁ = enemy ahead in the same step.
   - Gemini's p(s′, r ∣ s, a) goes beyond slide 6, but it agrees with slide 13's transition model P(s′ ∣ s, a) and reward model R(s, a, s′).

Summary (3 bullets):

- RL is learning by trial and error: an agent acts in an environment, gets a state and a reward back, and over many episodes learns which actions lead to good rewards. Nobody tells it the right answer (slides 3, 5).
- The loop goes S₀, A₀, R₁, S₁, A₁, R₂, … The reward for action Aₜ is Rₜ₊₁ because it arrives after the action. The Markov property says the current state has all the info needed to decide what happens next (slides 6–7).
- The agent maximizes the return Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + ⋯. A high γ makesit far-sighted (waits for the feast) and a low γ makes it short-sighted (takes the snack). On slide 8 the switch is at γ ≈ 0.836 (slides 7–8).

- Quiz question for Partner 2 (answer at the bottom of this file):

## Station B (Partner 2)

(same headings as Station A)

## Station C (Partner 1)

Explore:
C1. Slide 16: put the agent on s₈ and try Right 100 times. How many went as intended? Then put it on s₃ and try Right 100 times. What is the average reward, and why is it negative?

- When agent was on s₈, 93 went as intended. But when it was on s₃, 91 went as intended. The average reward was -0.91 and
  C2. Slide 18: step to the end. Record the four action values for s₈ (Right, Up, Left, Down).
- Right: 9.00 = 0.9×(10 + 0.9×0) [s₉] + 0.05×(0 + 0.9×0) [s₅] + 0.05×(0 + 0.9×0) [s₇]
- Up: 0.50 = 0.9×(0 + 0.9×0) [s₅] + 0.05×(0 + 0.9×0) [s₇] + 0.05×(10 + 0.9×0) [s₉]
- Left: 0.50 = 0.9×(0 + 0.9×0) [s₇] + 0.05×(0 + 0.9×0) [s₅] + 0.05×(10 + 0.9×0) [s₉]
- Down: −0.57 = 0.9×(−1 + 0.9×0) [wall] + 0.033×(0 + 0.9×0) [s₅] + 0.033×(0 + 0.9×0) [s₇] + 0.033×(10 + 0.9×0) [s₉]
- Best action in s₈: Right (9.00)
  C3. Slide 19: Run to convergence with γ = 0.9, slip 10%. Record V(s₁), V(s₅), V(s₈). Then tick s₆ is a cliff, run again, and record V(s₃) and the arrow in s₃.
- No cliff (converged after 15 sweeps, largest change 0.0001):
  V(s₁) = 6.96, V(s₅) = 8.68, V(s₈) = 9.78
  (arrow in s₃ without the cliff: Down)
- With s₆ as a cliff (converged after 17 sweeps):
  V(s₃) = 4.67 (was 8.62 without the cliff)
  Arrow in s₃: Left (was Down)
  Q(s₃) values: Right 2.694, Up 2.694, Left 4.666, Down −8.370
  Other changes: s₂ and s₅ now point Down instead of toward s₆, routes go down the left/middle columns and along s₇ → s₈ → s₉.

Verify:

1. Q(s₈, a) with all V = 0 (AI log row 5) ❌ (3 of 4 wrong)
   | Action | Gemini | Demo (C2, slide 18) | Mark |
   |--------|---------|---------------------|------|
   | Right | 8.9667 | 9.00 | ❌ |
   | Up | 0.30 | 0.50 | ❌ |
   | Left | 0.30 | 0.50 | ❌ |
   | Down | −0.5667 | −0.57 | ✅ |
   - Why: Gemini treated the wall under s₈ as a "neighbouring square" and split the 10% slip three ways (1/30 each), so a slip could bump the wall (−1).
     Slide 18's cards split the slip only among real neighbouring squares:
     Right = 0.9×10 + 0.05×0 [s₅] + 0.05×0 [s₇] = 9.00
     Up = 0.9×0 + 0.05×0 [s₇] + 0.05×10 [s₉] = 0.50 (Left is the same)
   - Down is right in both: the intended move hits the wall, so the slip goes to the 3 real neighbours (0.033 each): 0.9×(−1) + 0.033×10 = −0.57.
   - Best action is still Right in both, so Gemini's choice of action is right even though its numbers are off.

2. Why s₃ changes from Down to Left with the cliff (AI log row 6) ❌ (partly right)
   - Right: in my C3 run the s₃ arrow did flip from Down to Left, and the new route s₂ → s₅ → s₈ → s₉ matches the slide 19 arrows (s₂ ↓, s₅ ↓, s₈ →).
   - Q(s₃, Down) on slide 19 = −8.370. Gemini said "about −9 before slip," which is consistent: 0.9×(−10) + 0.1×(0 + 0.9×V(s₂)) = −9 + 0.1×0.9×7.00 = −9 + 0.63 = −8.37.
   - Wrong: Gemini says Left has only a 1/30 ≈ 3.3% chance of slipping into s₆. s₃ is a corner, so when moving Left its only other real neighbour is s₆, and the whole 10% slip goes there:
     Q(s₃, Left) = 0.9×(0 + 0.9×7.00) + 0.1×(−10) = 5.67 − 1.00 = 4.67,
     which matches the demo's 4.666. With 3.3% it would come out higher.
   - Also: Gemini estimated V(s₂) ≈ 7.29; the demo shows 7.00. Close, but approximate.

3. Why s₉'s future value is 0.0 (AI log row 7) ✅
   - Matches slide 18: s₉ is terminal, the +10 is the reward for entering it,
     and nothing is collected after, so the calculation uses 0.0. Gemini's
     double-counting point (10 + 0.9×10 = 19) explains why using 10 would be wrong.

Summary (3 bullets):

- Grid World is slippery, each move goes where you want 90% of the time, and the
  other 10% slips to a neighbouring square, so the agent can't just plan the
  shortest path. It has to think about expected outcomes (slides 15–16).
- The Bellman equation scores an action as the probability-weighted average of
  (reward now + γ × value of where you land). Value iteration repeats this
  sweep after sweep until the values stop changing; on slide 19 that took
  15 sweeps (slides 17–19).
- The optimal policy π\* is just a table: for every state, pick the action with
  the highest value. Changing the rewards changes the policy: making s₆ a cliff
  flipped s₃ from Down to Left, so the agent takes the longer, safer route
  through the middle (slides 19–20).

- Quiz question for Partner 2 (answer at the bottom of this file):

## Station D (Partner 2)

(same headings)

## Teach-backs

For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

## Catch the AI

Prompt: · What the AI said: · Why it's wrong (slide and numbers):

## Exit ticket (each partner alone, no AI)

Partner 1: E1 … E2 … E3 … E4 …
Partner 2: E1 … E2 … E3 … E4 …

## Quiz answers
