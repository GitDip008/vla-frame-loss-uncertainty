# How stale is the frame a chunked policy acts on?

Short results for a policy whose camera stream passes through a Gilbert-Elliott burst-loss channel. **None of them is new on its own.** Proposition 1 is a standard Markov-chain and age-of-information result, Proposition 2 is a linear age penalty, and the corollary is the observation-side version of a known idea from packetized predictive control (see *Relation to prior work* below). What this note adds is putting them together for chunked generative robot policies and turning them into predictions that the experiments test.

## Setup

- Channel state $s_t \in \{G, L\}$. Transitions: $G \to L$ with probability $p_{en}$, $L \to G$ with probability $p_{ex}$. The chain is started from its stationary distribution.
- Loss fraction $d = \pi(L) = p_{en}/(p_{en}+p_{ex})$. Mean burst length $\ell = 1/p_{ex}$.
- Frame $t$ is delivered iff $s_t = G$. A lost frame is replaced by the newest delivered one.
- **Age** $A_t$ is the number of steps since the newest delivered frame ($A_t = 0$ if frame $t$ arrived).

## Proposition 1 (distribution of the age)

For $1 \le k \le t+1$:

$$P(A_t \ge k) = d\,(1 - 1/\ell)^{k-1}, \qquad E[A_t] = d\,\ell \quad (t \to \infty).$$

**Proof.** $A_t \ge k$ holds exactly when $s_{t-k+1} = \dots = s_t = L$. By stationarity $P(s_{t-k+1} = L) = d$, and by the Markov property each of the next $k-1$ steps stays in $L$ with probability $1 - p_{ex}$. So $P(A_t \ge k) = d(1-p_{ex})^{k-1} = d(1-1/\ell)^{k-1}$. For a non-negative integer variable $E[A_t] = \sum_{k \ge 1} P(A_t \ge k)$, a geometric series with sum $d / p_{ex} = d\ell$. $\square$

Two channels with the same product $d\ell$ give the same mean age but different tails: the one with the longer bursts has the heavier tail, so long freezes are more likely.

## Proposition 2 (action error from a stale frame)

Assume the policy $\pi$ is $L_\pi$-Lipschitz in its observation and the true observation moves at most $v$ per step, $\|o_t - o_{t-1}\| \le v$. Let $e_t = \|\pi(o_{t - A_t}) - \pi(o_t)\|$ be the error caused by acting on the held frame. Then

$$e_t \le L_\pi v A_t, \qquad E[e_t] \le L_\pi v\, d\ell, \qquad P(e_t > \varepsilon) \le d\,(1-1/\ell)^{\lfloor \varepsilon/(L_\pi v) \rfloor}.$$

**Proof.** By the triangle inequality $\|o_{t-A_t} - o_t\| \le v A_t$, and Lipschitz continuity gives the first bound. Take expectations and use Proposition 1 for the second. For the third, $e_t > \varepsilon$ implies $A_t > x$ with $x = \varepsilon/(L_\pi v)$, that is $A_t \ge \lfloor x \rfloor + 1$, and Proposition 1 gives the probability. $\square$

With an observation history (here the last 2 received frames), apply the same argument to the stacked observation.

## Proposition 3 (second moment: equal mean age, unequal spread)

$$E[A_t^2] = d\,\ell\,(2\ell - 1), \qquad \operatorname{Var}(A_t) = d\ell(2\ell - 1) - d^2\ell^2.$$

**Proof.** For a non-negative integer variable $E[A^2] = \sum_{k \ge 1} (2k-1) P(A \ge k)$. With $q = 1 - 1/\ell$ and Proposition 1 this is $d \sum_{k \ge 1} (2k-1) q^{k-1} = d\,[\,2/(1-q)^2 - 1/(1-q)\,] = d(2\ell^2 - \ell)$. $\square$

Combined with Proposition 2, $E[e_t^2] \le L_\pi^2 v^2\, d\ell(2\ell - 1)$. At equal mean age the long-burst channel has the larger bound: $(d, \ell) = (0.2, 10)$ gives $E[A^2] = 38$ and $(0.4, 5)$ gives $18$, both with $E[A] = 2$. This is the quantitative form of prediction P2.

## Proposition 4 (long bursts outlast any chunk)

Suppose the frame is lost at a re-plan. Let $N$ be the number of further consecutive lost frames. Then for any horizon $h$

$$P(N \ge h) = (1 - 1/\ell)^h, \qquad E[(N - h)^+] = (\ell - 1)(1 - 1/\ell)^h.$$

**Proof.** Given the current state is $L$, each further step stays in $L$ with probability $1 - p_{ex} = q$, independent of the past (Markov property), so $P(N \ge j) = q^j$. Then $E[(N-h)^+] = \sum_{j \ge h+1} P(N \ge j) = q^{h+1}/(1-q) = (\ell - 1) q^h$. $\square$

So the chunk length needed to cover a fraction $1 - \varepsilon$ of frozen re-plans grows like $\ell \ln(1/\varepsilon)$. At $(0.4, 30)$ a burst outlasts even the full 16-step planned chunk in 58% of frozen re-plans, with an expected 16.9 further frozen steps. At $(0.4, 2)$ this happens with probability $1.5 \times 10^{-5}$. Longer chunks cannot absorb long bursts: the policy has to act well on a frame it knows is old. This is the motivation for the age-aware policy (README, Part A method).

## Corollary (action chunking)

Suppose the policy re-plans at fixed times $0, H, 2H, \dots$ and executes $H$ actions open-loop. The action executed $j$ steps after a re-plan at time $r$ uses information of age $A_r + j$. Averaging over $j = 0, \dots, H-1$:

$$E[\text{age behind an executed action}] = \frac{H-1}{2} + d\ell.$$

So bursty loss adds a visible cost only when $d\ell$ is not small compared with $(H-1)/2$, the staleness that chunking already accepts. Short bursts can be absorbed by the chunk.

## Predictions tested in the experiments

- **P1 (mean):** conditions with equal $d\ell$ cost about the same. Test: $(d, \ell) = (0.2, 10)$ against $(0.4, 5)$, both with $d\ell = 2$.
- **P2 (tail):** if failures come from rare long freezes, $(0.2, 10)$ does worse than $(0.4, 5)$ despite half the loss rate.
- **P3:** success falls as $d\ell$ grows relative to $(H-1)/2$. Here $H = 8$ executed steps for Push-T, so $(H-1)/2 = 3.5$.
- **P4 (method):** a policy trained on stale frames and told their age should lose less under long bursts than the baseline, because Proposition 4 says it must act on old frames anyway. Outcome: not supported. The cost of loss was unchanged, but the policy's sampling spread then rose with frame age instead of falling (README, Part A method).

## Relation to prior work

- **Age of information.** The age of the newest delivered update is the central quantity of the age-of-information literature [1, 2]. Age over Gilbert-Elliott channels, and the finding that channel memory (burst length) raises age, are studied in [3, 4]. Proposition 1 is the stationary run length of a two-state Markov chain. Note that AoI papers usually count one slot of delivery delay, so their age is $A + 1$ here.
- **Estimation and control under packet loss.** Kalman filtering with i.i.d. intermittent observations [5] and with Markovian (bursty) losses [6]. The second analyses stability through the time spent in the loss state, the same quantity as $A_t$.
- **Chunks as a loss buffer.** In packetized predictive control the controller sends a sequence of future inputs, and stability holds when runs of consecutive dropouts stay shorter than the sequence [7]. The corollary is the observation-side version: a re-plan every $H$ steps tolerates freezes that are short relative to the chunk.
- **Delayed decision-making.** A delayed MDP becomes an ordinary one when the delay and recent actions are added to the state [8, 9]. This motivates giving a policy its frame age as an input.
- **Age is not the whole story.** For signals that do not drift at a constant rate, the error grows like $\sqrt{A}$, not $vA$, and samplers that look at the signal beat age-only ones [10]. Proposition 2 is a worst-case linear bound, not a model of the true error.
- **Action chunking.** Chunking reduces compounding error when the system is stable without feedback [11], and much of its benefit matches that of a policy acting on a delayed observation [12], so absorption of short freezes is expected.

## Limits

- The bounds are worst-case and loose. $L_\pi$ and $v$ are unknown, so they give scaling, not values.
- Open-loop drift inside a chunk and compounding errors across chunks are not modelled.
- Proposition 1 needs a stationary start. In the code the first frame is always delivered, so the formula is exact only away from the start of an episode.
- The policies see the last 2 received frames. During a burst the held frame fills both slots, so the history carries no motion information for the camera part.

`check_theory.py` checks Propositions 1, 3 and 4 and the corollary against 2,000,000 simulated steps per channel, five channels (all within 5%, 10% for the rare-event overrun mean). It also checks that the training-time age sampler in `train_pusht.py` has the same joint law of two consecutive ages as the simulated chain. Output: `results/check_theory.txt`.

## References

1. S. Kaul, R. Yates, M. Gruteser. Real-time status: How often should one update? IEEE INFOCOM 2012. doi:10.1109/INFCOM.2012.6195689
2. R. D. Yates, Y. Sun, D. R. Brown, S. K. Kaul, E. Modiano, S. Ulukus. Age of Information: An introduction and survey. IEEE JSAC, 2021. doi:10.1109/JSAC.2021.3065072
3. B. Buyukates, S. Ulukus. Age of information with Gilbert-Elliot servers and samplers. arXiv:2002.05711
4. Guan, Xu. Impact of channel memory on the data freshness. arXiv:2206.12797
5. B. Sinopoli et al. Kalman filtering with intermittent observations. IEEE TAC, 2004. doi:10.1109/TAC.2004.834121
6. M. Huang, S. Dey. Stability of Kalman filtering with Markovian packet losses. Automatica, 2007. doi:10.1016/j.automatica.2006.10.023
7. D. E. Quevedo, D. Nešić. Input-to-state stability of packetized predictive control over unreliable networks affected by packet-dropouts. IEEE TAC, 2011. doi:10.1109/TAC.2010.2095950
8. K. V. Katsikopoulos, S. E. Engelbrecht. Markov decision processes with delays and asynchronous cost collection. IEEE TAC, 2003. doi:10.1109/TAC.2003.809799
9. Y. Bouteiller et al. Reinforcement learning with random delays. ICLR 2021. arXiv:2010.02966
10. Y. Sun, Y. Polyanskiy, E. Uysal. Sampling of the Wiener process for remote estimation over a channel with random delay. IEEE TIT, 2020. arXiv:1707.02531
11. T. Zhang, D. Pfrommer, C. Pan, N. Matni, M. Simchowitz. Action chunking and exploratory data collection yield exponential improvements in behavior cloning for continuous control. arXiv:2507.09061
12. Lazzati, Stachowicz, Chen, Metelli, Wagenmaker, Levine. Why does action chunking improve behavioral cloning performance in robotic control? arXiv:2608.02547, 2026
