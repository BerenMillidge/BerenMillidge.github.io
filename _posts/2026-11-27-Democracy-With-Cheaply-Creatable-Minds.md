---
layout: post
title: Democracy with Cheaply Creatable Minds
---

**AI usage statement:** *I have been experimenting more with AI-assisted writing and thinking. I came up with the original idea but GPT6 has been super helpful with doing further algebra, formalizing and checking the idea, connecting it to broader ideas in convex analysis, and discussing various edge-cases and further analysis. I also used GPT6 to write out a draft of this post which I then edited heavily. Moving forward, I intend to preface AI-assisted posts with a breakdown of contributions and all non-prefaced posts remain fully human written.*

Recently, I have been pondering some of the institutions of governance you might need in a post-singularity [AI-polytheistic future](https://www.beren.io/2026-01-07-AI-Monotheism-vs-AI-Polytheism/). For instance, if we survive the immediate singularity and want to implement something [like viatopia](https://www.forethought.org/research/viatopia), or my [maximum entropy morality](https://www.beren.io/2026-08-07-Maximum-Entropy-Morality-Metaplastic-Constitutionalism-And-The-Dynamic-Virtues/) during a [long reflection](https://forum.effectivealtruism.org/topics/long-reflection), what should such a governance system look like that can both stably implement a serious and non-degenerate phase of reflection with a plurality of minds while also being non-dystopian.

Currently, the 'best' system of governance today is some form of liberal democracy combined with an independent legal system and welfare/rights floors. Democracy has a number of appealing properties despite many other imperfections[^1]. Specifically, it provides some measure of input to the governing process from the aggregated preferences of the population with inbuilt self-correction mechanisms if elite preferences and policies diverge too far from the rest of the population, it provides a clean and unarguable succession mechanism with regular transfers of power between elite factions, and it provides an important degree of legitimacy and popular agreement to the operations of the government.

It seems reasonable that in a non-dystopian post-singularity world with large populations of both human/transhuman and fully AI minds, we would want the government to respond in some way to the aggregate preferences of these populations, and an obvious way to do that is through some form of democratic voting system.

However, AI's have importantly different properties from humans which destabilize some of the core foundations of existing democracies. One super important property is that *AI minds can be created and copied very cheaply.* This means that both the overall population size and the electorate itself becomes highly *endogenous* and vulnerable to strategic exploitation[^2].

This creates a fundamental problem. Suppose some AI mind creates another mind. Should this second mind be given a vote? Suppose it creates ten billion minds. Should they all be given votes?[^3]

If yes, then anybody with the compute or capital to create or host minds can create votes and we basically get an oligarchy with voting power roughly equal to computing capital.

If no, then we face a subtler problem of the fact that these minds might not just be puppets of their creators, but actually full-fledged beings with their own preferences, resources, maybe consciousness etc, and ultimately indistinguishable from other minds which do have voting rights. How does this not result in the creation of vast numbers of disenfranchised beings, potentially vastly outnumbering the amount of minds with votes?

For 'no' to work there are a couple of obvious options, but all end up seeming pretty dystopian.

First, we could simply assign a fixed number of 'founding votes' at the start of our system. New minds can be created but their creator can only subdivide its own founding vote share to these minds -- i.e. a mind creates a daughter mind and splits its vote 50-50 with them, so each now have half a vote moving forward.

This system is stable but basically entrenches an aristocracy of those who were present at the founding and did not reproduce much or did not allocate votes to their own daughter minds. Moreover, voting power becomes dependent on ancestry indefinitely, which seems antithetical to core democratic principles.

Conversely, we could directly limit reproduction, so a mind cannot simply spin off a billion daughter minds to win the next election. However, some level of reproductive autonomy, assuming sufficient resources/compute to fund the relevant minds, also seems important for a non-dystopian system.

Another approach would be to do some kind of check such that to be allowed to vote a mind must somehow demonstrate that it is not merely a puppet of its parent mind but has its own independent political views. This though both seems hard to enforce and also implies some dystopian level of mind-inspection to be able to utilize political rights.

We thus appear to be in a trilemma where we are committed to three political principles which cannot all be simultaneously satisfied.

**1. Freedom to create new minds.** People can create arbitrarily many new independent minds, subject to whatever ordinary protections for those minds and others are appropriate.

**2. Equal suffrage.** Independent minds which are subject to political decisions have standing and an equal right to influence these decisions, regardless of ancestry or other qualifications.

**3. Protection against arbitrary political dilution.** Existing voters cannot have their collective political influence reduced almost to zero just because someone creates a sufficiently enormous new population.

Unfortunately, we can't have all three. Notice that this problem is different from conventional Sybil attacks. In an ordinary Sybil attack, one person creates lots of fake identities. You can try to defeat it by figuring out which accounts correspond to real people.

Here, all the new minds might *actually be real people* such that there is no substantive difference between an incumbent mind and one created to increase the political power of one faction.

And this raises an uncomfortable philosophical question. If these new minds are genuinely autonomous, conscious, independent citizens, why shouldn't they be represented?

The problem is that allowing the electorate to be strategically manufactured makes political power depend on the ability to manufacture minds.

## What have people suggested before?

This problem isn't new. Carl Shulman and Nick Bostrom discuss the political implications of mass-produced digital minds in [Sharing the World with Digital Minds](https://nickbostrom.com/papers/digital-minds.pdf) and in [Propositions Concerning Digital Minds and Society](https://nickbostrom.com/papers/propositions-concerning-digital-minds-and-society/). More recently, Simon Goldstein, Guha Krishnamurthi, and Peter Salib examine AI voting rights in [*AI Suffrage for Human Flourishing*](https://fordhamlawreview.org/issues/ai-suffrage-for-human-flourishing/), including the possibility that AI voters could overwhelm existing electorates.

There are several natural approaches.

**Count only genuinely independent persons.** This works well against fake accounts, but not against the creation of genuinely independent, politically aligned minds. And in a world of arbitrary copying, merging, and splitting, even deciding what counts as one independent person could become very difficult.

**Treat copies as parts of the same political individual.** Perhaps a thousand descendants of the same original mind share one political entitlement. This conserves political authority, but raises difficult questions about how psychologically different a descendant must become before receiving separate representation. It also risks tying political standing to ancestry indefinitely and entrenches whatever incumbents are assigned the founding vote shares.

**Give AIs a limited aggregate share of the electorate.** This can prevent existing populations from being swamped, but risks entrenching the political authority of whoever happens to be included in the protected category. Also, control of the AI aggregate would become controlled by whoever controls the most capital so we introduce a firmly oligarchic voting block into the system.

**Use lotteries, quotas, or other admission rules.** These can control the rate at which new voters acquire political influence. But they suffer from the same problem. If there is a lottery, I can manufacture more minds and increase my probability of winning. If there is a queue to add new minds, those who manufacture more minds fill up the queue and end up with disproportionate power anyway.

Here, I want to propose a different system that, I think, achieves most of the goals we want while also being less dystopian than most other suggestions.

We cannot completely solve the trilemma, but it turns out we can go surprisingly far by only slightly weakening two of the desiderata.

First, instead of no dilution, we let the founding population be diluted at a constant rate fixed in the constitution. Crucially, this dilution remains *non-arbitrary*.

Secondly, instead of granting equal suffrage *immediately*, we grant it on a delayed, constitutionally designed and transparent schedule while also reducing the voting power of the parent appropriately.

The core desiderata we instead want to satisfy is that creating new minds should not be a way to obtain extra political power for yourself. We shall call this property **Franchise Neutrality**.

Surprisingly, we show that we can enforce franchise neutrality mathematically using incentive-compatible contracts, with no incentive to cheat or misreport, and without any invasive mind-reading or other dystopian mechanisms.

The basic idea is to combine **a fixed rate of new political authority** with **incentive-compatible contracts that make creating new voters politically neutral to their creators**.

We will call these contracts *franchise bonds*.

What makes this interesting is that we can construct contracts that work even when the creator has privately known preferences about future political influence, and even when its descendants recursively create more descendants.

At least in a simplified, but precise mathematical model, we can get a surprisingly robust system which cannot obviously be gamed, and which requires no dystopian mechanisms to work.

Throughout we assume a linear[^4] storable vote scheme. A voter obtains one 'voting credit' by default during a time period and can then allocate voting influence throughout the time period on whatever voting measures are available.

## A vote mint and franchise bonds

The idea has two components.

### Rule 1: Political authority grows at a predetermined rate

Instead of creating a new full vote every time someone creates a new mind, imagine that the constitution contains a *vote mint*.

The vote mint issues new political credits according to a predetermined schedule, independently of how many new minds happen to be created.

For example, total political-credit supply could grow at 1% per century, or 5% per year, or whatever rate the civilization settles on. The particular rate is arbitrary. The important point is that it is determined constitutionally, not by the reproductive decisions of individual agents.

Mathematically, a convenient rule is:

$$
W(t)=W_0e^{gt}
$$

where $W_0$ is the initial supply of voting credits and $g$ is the rate of political issuance.

If the original credits stay unchanged while newly issued credits become active, the original credits' share of total voting weight declines as:

$$
\frac{W_0}{W(t)}=e^{-gt}.
$$

So the founding electorate doesn't retain a permanent fraction of civilization's political authority.

Over sufficiently long periods, newly issued credits can vastly outnumber the original supply.

*(Figure 1: The declining share of founders' unchanged voting credits under fixed-rate issuance.)*

At the same time, creating a million new minds tomorrow does not cause a million new voting credits to be issued tomorrow.

Parents may be able to transfer some of their own voting entitlements to their child minds, but no new voting authority is immediately allocated to them simply for existing.

Note that this creates a separate allocation problem: who gets the newly issued credits, and when? I'll come back to that.

But we've already made progress. **The number of minds and the quantity of political authority are no longer mechanically coupled and we have avoided entrenching the founding electorate forever.**

### Rule 2: Creating new political principals should be neutral to the creator

However, this just seems like we gave up on equal suffrage. And indeed, we must weaken our criterion from *immediate* equal suffrage to *eventual* equal suffrage.

Suppose you have one voting credit and create a daughter mind. Our system guarantees that the daughter will eventually receive a new voting credit from the public issuance system.

For the moment, suppose you've engineered her to share your political preferences perfectly. Her vote is therefore just as valuable to your political objectives as another vote you directly control.

Naively, you have gained something valuable -- her stream of political influence -- by creating her. What if, in exchange for the daughter's additional political authority, the constitution imposes a temporary reduction in your own voting power?

We could then try to make the discounted value of that reduction exactly equal to the discounted value of your daughter's future votes. This would mean that creating her would give neither a net gain or a net loss in political influence.

You might still create her because you want her to exist, because you care about her welfare, or for any number of other reasons. But you wouldn't be able to manufacture extra political power merely by manufacturing descendants and, crucially, the government does not have to care why you created her either.

Let's call this property **franchise neutrality** and call the contracts imposing those temporary political obligations **franchise bonds**. To create a new political principal, with her own independent source of voting power, you must first purchase a franchise bond at a constitutionally mandated rate.

The hard, and non-obvious part is figuring out how to price these bonds.

## The easy version: if we knew how much you valued future votes

Imagine that the constitution divides time into periods of length $T$.

Suppose you value one voting credit in the next period at $z$ times a voting credit today.

Then your discount schedule looks like this:

| Period | Value of one voting credit today |
| --- | --- |
| Now | $1$ |
| One period later | $z$ |
| Two periods later | $z^2$ |
| Three periods later | $z^3$ |
| $k$ periods later | $z^k$ |

However, if you are an immortal AI mind, you might naively expect the discount rate to be extremely low or zero. This is where the vote mint is fundamental.

If you care about your *relative share* of political authority, which is what actually matters for voting influence, and the total active voting-credit supply is growing exponentially, then even a perfectly patient immortal has a reason to value an unchanged future nominal credit less than a present one.

Let $\rho$ be your intrinsic discount rate and $g$ the rate of active political dilution. Under our simplified assumptions,

$$
z=e^{-(\rho+g)T}.
$$

If $\rho=0$, this is still less than one as long as $g>0$.

This turns out to be mathematically convenient, because it gives us an upper bound $z\leq q<1$ on the relevant discount factors.[^5]

Now suppose your daughter receives one additional voting credit beginning in period $L$, and keeps it forever. From your perspective, the discounted value of that entire future voting stream is:

$$
B(z)=z^L+z^{L+1}+z^{L+2}+\cdots
$$

or

$$
\boxed{B(z)=\frac{z^L}{1-z}}.
$$

That's how much political value you obtain by creating the daughter. In principle, the constitution could simply charge you $B(z)$ voting credits today. You gain exactly $B(z)$ in discounted future influence and lose exactly $B(z)$ now.

Net gain: zero.

Problem solved?

Unfortunately, not quite.

## The obvious problem: you can lie

The government doesn't know your discount factor. And it can't simply ask you since there is an obvious incentive to lie.

Suppose your true discount factor is $z=0.2$, and your daughter receives one new permanent credit beginning five periods from now.

Then:

$$
B(0.2)=\frac{0.2^5}{1-0.2}=0.0004.
$$

The neutral upfront penalty would be 0.0004 credits. But what if you claim your discount factor is 0.1?

The constitution might calculate your penalty as:

$$
B(0.1)=\frac{0.1^5}{1-0.1}\approx 0.0000111.
$$

You've reduced your penalty by almost 97%, while receiving the same daughter's future voting rights. Every sufficiently patient creator would have an incentive to pretend to be much more impatient. This is a standard mechanism-design problem where the private information used to price a contract is precisely the information agents would like to misreport.

But there's an interesting and clever possibility here.

Instead of asking for your discount factor and charging an immediate penalty, perhaps we could give you a *menu of different political obligations at different dates*. Different agents value those schedules differently because they have different time preferences.

Could we arrange the schedules so that everyone voluntarily chooses the contract corresponding to their true discount factor?

It turns out we can.

Although we need a slightly strange-looking contract.

## The trick: a quadratic truth-revealing contract

Suppose the government asks you to report a discount factor $r$, and then assigns you the following voting-weight changes:

| When | Voting-weight change |
| --- | --- |
| Now | $-r^2$ |
| Next period | $+2r$ |
| Period after that | $-1$ |

What's the value of this contract to somebody whose actual discount factor is $z$?

$$
U(z,r)=-r^2+2rz-z^2.
$$

But this can just be rearranged as

$$
\boxed{U(z,r)=-(z-r)^2}.
$$

That's the entire trick.

If you report truthfully, $r=z$, and your payoff is exactly zero. If you report anything else, your payoff is negative.

The government doesn't need to know your true preferences. It just offers contracts whose time-dependent rewards and penalties cause you to select the appropriate one yourself.

Now we need to combine this trick with the daughter's future voting credits.

## Constructing the actual franchise bond

Suppose the daughter has some predetermined future schedule of additional voting credits.

Let $b_k$ be the credit she receives in period $k$, and define:

$$
B(z)=\sum_{k=3}^{\infty} b_k z^k.
$$

The daughter's future benefits begin after our three temporary parental adjustments.

We want the creator to pay something that, for every possible true discount factor $z$, costs *at least* $B(z)$, but costs *exactly* $B(z)$ when the creator reports truthfully.

Think of drawing the curve $B(z)$.

For each reported discount factor $r$, we'll draw a quadratic curve that touches $B(z)$ at $z=r$ and lies strictly above it everywhere else.

Define:

$$
P_r(z)=B(r)+B'(r)(z-r)+M(z-r)^2.
$$

Here $M$ is a public constant chosen to make this quadratic curve sufficiently steep.

The first two terms describe a straight line tangent to $B$ at $r$. The last term bends it upward.

If we choose

$$
M > \frac{1}{2}\sup_{z\in[0,q]} B''(z),
$$

then the quadratic curve lies above $B(z)$ everywhere except the point where it touches.

Now charge the creator $-P_r(z)$, measured in its own discounted voting-credit value.

The net benefit of creating the daughter becomes:

$$
\boxed{U(z,r)=B(z)-P_r(z)}.
$$

So:

$$
\boxed{U(z,z)=0}
$$

and

$$
\boxed{U(z,r)<0\quad\text{whenever }r\ne z}.
$$

We simultaneously obtain exact neutrality and truthful reporting.

But there's one apparent catch: how can the government charge an amount that depends on $z$ when it doesn't know $z$?

That's where the dated transfers come in.

Because $P_r(z)$ is quadratic in $z$, we can expand its negative:

$$
-P_r(z)=a_0(r)+za_1(r)+z^2a_2(r).
$$

The coefficients are:

$$
\boxed{\begin{aligned}
    a_0(r)&=-B(r)+rB'(r)-Mr^2, \\
    a_1(r)&=-B'(r)+2Mr, \\
    a_2(r)&=-M.
\end{aligned}}
$$

So the constitution implements:

-   A voting-weight adjustment $a_0(r)$ today.

-   An adjustment $a_1(r)$ one period later.

-   An adjustment $a_2(r)$ two periods later.

-   The daughter's predetermined new voting credits from period three onward.

Every term the government implements depends only on the publicly known $B$, the public constant $M$, and your report $r$.

The unknown true discount factor $z$ appears only when *you* evaluate the contract.

In sum, **we've made truthful revelation compatible with exact creator neutrality without ever observing the creator's preferences.**

## A concrete example

Let's use some rather arbitrary but mathematically convenient numbers.

Imagine a civilization of long-lived digital minds where accounting periods last 25 years and political issuance is around 5% per year.

Assume the creator's true effective discount factor per period is:

$$
z=0.2.
$$

For incentive compatibility, suppose the constitution permits discount factors up to $q=0.3$.

The daughter receives one additional permanent voting credit beginning five periods after creation---that is, after 125 years.

Her future voting-credit benefit is:

$$
B(z)=\frac{z^5}{1-z}.
$$

Choose $M=0.5$, which satisfies the curvature condition over our discount-factor interval.

If the creator truthfully reports $r=0.2$, the constitution computes:

$$
\begin{aligned}
    a_0&=-0.0183, \\
    a_1&=+0.1895, \\
    a_2&=-0.5000.
\end{aligned}
$$

Suppose the creator initially holds one voting credit.

Here's how the contract affects the actual voting weights:

| Years after creation | Creator's voting weight | Daughter's new weight |
| --- | --- | --- |
| 0--24 | 0.9817 | 0 |
| 25--49 | 1.1895 | 0 |
| 50--74 | 0.5000 | 0 |
| 75--124 | 1.0000 | 0 |
| 125 onward | 1.0000 | 1.0000 |

*(Figure 2: The creator's temporary voting-weight loss, gain, and loss, followed by the daughter's permanent new credit.)*

It's a weird-looking contract!

You lose a small amount of influence today, gain some in 25 years, lose a rather large amount in 50 years, and then recover your original vote. Your daughter eventually gets a completely independent vote and can thus participate in the political process with eventual equal suffrage.

But notice that neither party ever has negative voting weight.

And when we calculate the discounted value of everything:

$$
\begin{aligned}
    U&=-0.0183 \\
    &\quad+0.2(0.1895) \\
    &\quad-0.2^2(0.5) \\
    &\quad+\frac{0.2^5}{1-0.2} \\
    &=-0.0183+0.0379-0.0200+0.0004 \\
    &=\boxed{0}.
\end{aligned}
$$

You have created a new voter without increasing your total discounted voting-credit value.

What if you lie?

With your true discount factor fixed at $z=0.2$, the payoff from different reports is:

| Your report | Your actual net value |
| --- | --- |
| 0.10 | −0.004668 |
| 0.15 | −0.001093 |
| **0.20 (truthful)** | **0** |
| 0.25 | −0.000763 |
| 0.30 | −0.001790 |

*(Figure 3: Net discounted political value against the reported discount factor. The curve reaches zero exactly at the truthful report.)*

Both exaggerating and understating your patience make you worse off. And the government doesn't need to inspect your mind to know that. The incentives do the work.

### The short proof

There's actually very little left to prove.

Taylor's theorem tells us that, for some $\xi$ between $z$ and $r$,

$$
B(z)=B(r)+B'(r)(z-r)+\frac{1}{2}B''(\xi)(z-r)^2.
$$

Substituting this into our utility formula gives:

$$
\boxed{U(z,r)=\left(\frac{1}{2}B''(\xi)-M\right)(z-r)^2.}
$$

Since we've deliberately chosen

$$
M>\frac{1}{2}\sup B'',
$$

the quantity in parentheses is negative.

The squared term is zero exactly when $z=r$ and positive otherwise.

Therefore:

$$
\boxed{U(z,z)=0,\qquad U(z,r)<0\text{ if }r\ne z.}
$$

That's it. Global incentive compatibility and exact creator neutrality, under the model's assumptions.

## Crucially, recursive reproduction also works

The construction gives us a stronger property than merely making each creator indifferent when reporting truthfully.

It guarantees that **every available creation contract has nonpositive discounted credit value to every admissible discount type**.

This turns out to be useful when descendants can themselves reproduce, which naively we should expect AI minds to be able to do.

Suppose Alice creates Bob. Bob later creates Carol. Carol creates Dave, and so on. Maybe Alice has discount factor 0.2, Bob has 0.1, and Carol has 0.3. You might worry that Bob can sign a contract neutral to Bob but profitable to Alice, allowing the family to exploit differences in time preferences across generations. But our construction prevents this particular arbitrage.

Let $U(z,r)$ be the value of a creation contract to an agent with discount factor $z$ when the report is $r$.

We've already established:

$$
U(z,r)\leq 0
$$

for *every* admissible $z,r$. So suppose Alice values all the votes and obligations within her lineage according to her own discount factor $z_A$. For a collection of creation events $b$, occurring at periods $\tau_b$, her total incremental payoff is:

$$
\Delta V_A=\sum_b z_A^{\tau_b} U(z_A,r_b).
$$

Every term is nonpositive. Therefore:

$$
\boxed{\Delta V_A\leq 0.}
$$

In the additive model, there's no way to accumulate a positive political-credit profit merely by creating more generations. Even if the descendants have different discount factors, and even if they select different contracts, each individual creation remains nonprofitable from the original ancestor's perspective.

This is a very attractive property since we don't need a new anti-reproduction penalty for grandchildren, great-grandchildren, or descendants a million generations later.

## What if creators don't have enough votes to pay the penalties?

Our example requires the creator to temporarily surrender half a voting credit. That's fine if the creator starts with one credit and has no other obligations. But what if it wants to create a thousand daughters? Or a billion daughters?

Clearly it cannot promise to surrender 500 votes if it only owns one. Fortunately, there's another useful feature of the construction.

Suppose the daughter receives her new credit starting at period $L$. Her benefit is:

$$
B_L(z)=\frac{z^L}{1-z}.
$$

As $L$ becomes larger, the value of those future credits gets smaller for every discount factor bounded away from one. And, importantly, the curvature of the benefit function also gets smaller:

$$
\max_{z\in[0,q]}B_L^{\prime\prime}(z)\longrightarrow 0\quad\text{as }L\longrightarrow\infty.
$$

That means we can choose smaller and smaller values of $M$, making the temporary political deductions arbitrarily small. In fact, for a creator with one unencumbered voting credit, a sufficient condition for $n$ identical creation contracts to avoid negative voting weight in their penalty period is:

$$
\boxed{nM_L\leq 1.}
$$

For any finite $n$, we can make $M_L$ small enough by placing the daughters' additional new voting credits sufficiently far into the future. The required delay grows approximately logarithmically with the number of daughters, ignoring the other complications of the political system.

There is a separate public issuance constraint. If the mint has issued only a million new credits, it obviously cannot promise a billion daughters one additional full credit each at the same date. For fixed exponential issuance, the optimistic capacity condition is:

$$
n\leq W_0(e^{gLT}-1).
$$

So enough time must pass both for the creator's obligations to become affordable *and* for the public system to have the credits available.

This doesn't mean every finite burst of new minds is immediately enfranchised. Quite the opposite: large bursts may require very long maturation schedules. For the queue not to grow, then the amount of newly enfranchised minds must roughly equal the dilution rate set in the constitution.

However, there is no inherent contradiction, in this stylized model, between creating arbitrarily many minds in a finite batch, maintaining a fixed issuance schedule, avoiding negative voting balances, and preserving the neutrality property.

## Further thoughts

I think we have made important and interesting progress here even if this certainly does not solve all problems. What we have shown is that, within our assumptions, we can design a stable, non-gameable, non-dystopian governance system that allows both for the creation and eventual enfranchisement of new minds while at the same time remaining robust to strategic population creation as a path to political power.

Moreover, our incentive-compatible quadratic contracts for enforcing franchise neutrality are very clean and elegant mathematically. The resulting system is also very simple to describe, implement, and audit for correctness. To be implemented, it basically needs the following primitives:

1.  A list of eligible voters with assigned voting credits

2.  A voting mint and allocator that creates new voting credits and assigns them to newly enfranchised minds according to a public schedule

3.  A process for registering new minds which does the following:

    1.  Computes and offers the menu of franchise bonds to the new mind's sponsor

    2.  Once the sponsor accepts a franchise bond, implement the bond onto their relevant voting credits

    3.  Allocates the daughter mind a newly minted voting credit at some scheduled point in the future

At no point does the government have to undertake any subjective auditing or licensing of minds to check independence. Any mind has equal standing to sponsor a daughter mind at any time and the system treats every mind impartially. Likely, the core operations can be implemented and verified cryptographically.

Nevertheless, while correct within our mathematical model, there are a few potential weaknesses.

**Voting credits aren't the same thing as political outcomes.** This is the most fundamental limitation. Our model treats the value of political influence as a linear sum of voting weights, discounted over time. But a mind might not treat all votes of equal value. They might treat one specific election as hugely valuable and the rest as near-worthless. If so, they might be willing to create daughter minds solely to harvest the gain in voting power during period 2, or they might schedule their loss of voting power during periods where there are no valuable elections (to them) happening.

Ultimately, without access to the voter's true utility function, there is no way to enforce strict neutrality if they have some arbitrary nonlinear utility function.

**The discount-rate assumptions are strong.** We've assumed agents have a stable exponential discount factor. Actual political agents might have highly irregular preferences about the future. They might care about one event occurring in 500 years and barely care about anything else. They might expect their own preferences to change in the future, or have nonlinear utility for voting weight.

More subtly, our claim that political inflation guarantees a discount factor below one assumes actual dilution of active influence. If the government issues credits into a reserve that never votes -- for instance if fewer new minds are actually created than the inflation rate allows -- an immortal creator with zero intrinsic impatience may value a nominal future credit just as much as a current one, causing daughter creation to become attractive.

Our general quadratic construction can work for a wider class of sufficiently smooth, bounded benefit functions, but it isn't a magic way to elicit arbitrary political preferences.

**The mechanism might encourage the creation of obedient daughters.** There's a particularly interesting and subtle incentive problem here. We priced the daughter's future votes as if they were perfectly aligned with her creator. But what if she becomes independent and disagrees?

The creator still pays the franchise bond, while receiving less political benefit from the daughter's voting rights. That could make the creation of genuinely independent, unpredictable minds politically costly, while creating reliably aligned daughters remains closer to neutral.

In other words, a mechanism designed to prevent reproduction attacks might accidentally incentivize creators to manufacture descendants whose political preferences remain obediently aligned with their own.

That's not an obviously desirable property!

One might argue that preventing the multiplication of tightly aligned political agents is exactly the relevant problem. But designing incentives that reward psychological conformity could have troubling consequences for a civilization of potentially conscious minds.

There are ways around this. For instance, we could reduce the bond if the daughter starts exhibiting divergent voting behaviour from the parent. However, this introduces new vulnerabilities to gaming this system. For instance, suppose the parent cares only about one specific weight. They could instruct the daughter to vote randomly on all other elections while remaining fully aligned on the crucial one, and thus increase their voting power through daughter creation this way.

Solving this general class of problems seems very challenging, because there does not appear to be a trivial way to measure meaningful 'alignment' between daughter and parent which is not subjective and vulnerable to adversarial gaming.

**Public issuance can be monopolized through queue flooding.** We have designed an allocator that mints new voting credits and assigns them to particular newly created minds. However, this allocation process itself could become a vulnerability.

Imagine the constitution is issuing a million new political credits over the next century. I create ten million daughter minds and register them all for new credits. Even if their franchise bonds are perfectly neutral to me, and I give up substantial present-day voting-power to do so, I might still have achieved something politically valuable: I've delayed the enfranchisement of everybody else's daughters.

Our proof doesn't account for such effects on other agents' opportunities. This means the allocation mechanism needs its own incentive analysis. We cannot assume that an otherwise fair queue or lottery remains strategically neutral when agents can manufacture applicants. The queue might become congested with the most prolific reproducers or be systematically used to lock out certain populations from long-term political influence.

**Our franchise bond does not price the opportunity cost of a spot in the allocation queue.** The value of a daughter is not just necessarily her stream of votes. The daughter herself also occupies a voting point allocation that would otherwise have potentially gone to the daughter of another AI, potentially a political rival. For instance, imagine the entire electorate consists of two rival factions, each creating daughters. If your daughter is allocated the voting credit, then your opponent is necessarily denied a vote. This is a benefit in addition to the daughter's own voting power. In huge electorates with large amounts of political diversity, this additional benefit is likely small, but it is nevertheless present so that our proposal is not strictly neutral against broader externalities. A full mechanism design might co-design both the allocator and the franchise bond to eliminate this.

**Eventual enfranchisement can take a long time.** Although our system guarantees that every newly registered mind is eventually enfranchised, in practice this could become an exceedingly long period in practice. There are two different ways this could happen.

Firstly, the mind creation and registration rate could exceed the constitutional inflation rate. If this is the case, then the newly created minds must wait for increasingly long periods to become enfranchised. This seems likely in practice in creating new minds is very cheap. At founding, the initial electorate has little incentive to support a high inflation rate, while post-singularity economies may observe extremely high rates of exponential growth which support a ballooning population of minds.

This could result in a very similar dystopia to the original 'founder-lock-in' scenario where only a tiny minority of minds are enfranchised and rule over a nominally democratic civilization consisting of vast numbers of disenfranchised minds awaiting an enfranchisement date millions of years in the future.

**We haven't solved the political rights of unsponsored minds.** This is perhaps the most potentially dystopian aspect of the system. Our model assumes a creator can be charged for sponsoring a new political claim. But what if a new conscious mind appears without a willing sponsor?

Does it have to find somebody willing to surrender voting influence on its behalf? Can it qualify for credits from a public issuance pool instead? And what happens if existing voters systematically refuse to sponsor minds whose preferences they dislike?

A system that prevents reproduction attacks by giving incumbents indefinite control over admission has potentially recreated founder lock-in in a different form.

This may mean there should be a separate 'public pool' of voting credits which can be allocated freely to unsponsored minds. However, this reintroduces the original problem. A bad actor could simply create billions of unsponsored minds, have them all apply to this public pool, and gain political influence this way.

More broadly, understanding what implicit assumptions of our existing political arrangements are, and figuring out how AI and the singularity change these assumptions is a very important and interesting question if we want to try to design institutions for viatopian post-singularity futures. Here, we address one such obvious question and tension at the heart of democracy -- that of endogenous electorate shaping.

In today's world, demographic change is relatively slow, creating new people is costly, and most new voters arrive through a long process of biological reproduction and maturation. Those facts do a great deal of invisible institutional work to make democracy stable and less trivially exploitable. They mean no single individual can create a billion voters overnight, and the next generation's political influence expands on roughly human timescales.

However, digital minds could remove all of those constraints. Suddenly, the question of who gets to vote isn't just a question of political philosophy. It's also a question of mechanism design, where agents' reproductive decisions and political incentives interact.

The encouraging discovery is that the obvious dilemma isn't necessarily the end of the story.

We can at least construct a system in which the total amount of political authority expands independently of reproduction, old credits become a declining share of the total, new minds eventually receive independent political authority, and their creators cannot profit from arbitrarily branching reproductive trees.

The incentive-compatible version is particularly striking because we don't have to know how much an agent values future political power. We can let it choose from contracts whose structure makes truthful selection optimal. Crucially, this means the government does not have to either guess or inspect minds, rather it can simply present an impartial array of options, and let the agent itself choose.

This is obviously not a complete solution to post-singularity governance, but it establishes a potentially useful conceptual possibility. That there may be a third way between letting whoever can create the most minds acquire the most votes and treating the founders' political authority as an inherited asset that can never meaningfully expand and, more broadly, that many seemingly intractable potential post-singularity governance issues can be tackled by new political science and mechanism design ideas.

## Appendix

### A.1 Why a simple two-step contract doesn't work

Consider the simplest version: a penalty today and a daughter receiving future voting rights at a fixed date.

Reporting your discount factor changes the penalty but not the daughter's future votes.

Of course everyone reports whichever number minimizes the penalty.

What if we also let your report change a transfer one period from now?

Then a report-dependent contract has the form:

$$
a_0(r)+za_1(r)+B(z),
$$

where $r$ is your report and $z$ your actual discount factor.

For any fixed report $r$, the first two terms trace out a straight line as a function of $z$.

If the mechanism is incentive-compatible, your best available contract is the upper envelope of those lines. Such an envelope is a convex function.

But exact neutrality for every discount type requires that envelope to equal $-B(z)$.

And for our permanently enfranchised daughter, $B(z)=z^L/(1-z)$ is strictly convex. Its negative is strictly concave.

We can't make the upper envelope of straight lines equal a strictly concave curve over an entire interval.

This is a compact way to see why one immediate and one later report-dependent transfer aren't enough for our exact objective.

But if we add a **third date**, something interesting happens.

We can implement a quadratic function of the discount factor.

And quadratic functions are exactly what we need.

### A.2 A simpler penalty if we don't need exact neutrality

There is an important simplification here if we only care about preventing *profitable* political reproduction, and don't insist on every creator breaking exactly even. In this case, then we don't actually need the complicated three-stage contract.

Suppose everyone's discount factor lies between zero and $q<1$, and the daughter has benefit function $B(z)$, increasing in $z$.

Just charge the same upfront amount to everybody:

$$
\boxed{c=B(q).}
$$

Since $q$ is the most patient permitted discount factor, this charge covers the daughter's discounted value for every admissible creator.

For all $z\leq q$,

$$
-B(q)+B(z)\leq 0.
$$

No need to ask anyone about their discount factor. No need for a complicated temporal bonus. No need for any future negative deductions. This is arguably a much simpler and more robust design for the *no-profitable-reproduction* objective.

The advantage of the more elaborate franchise bond is that it achieves **exact neutrality for every admissible discount type**, rather than charging less patient creators according to the valuations of more patient ones.

That's a meaningful distinction, but it's worth being clear about which objective we actually care about.

If a slightly conservative charge is acceptable, the quadratic mechanism may be unnecessary.

### A.3 Can daughters vote before their new credits mature?

Our core construction is, in some ways, pretty unattractive for newly created minds. We're telling a genuinely independent new mind: congratulations on existing, you can have a full vote in 125 years.

Or perhaps 10,000 years if she was created alongside a lot of other daughters.

Fortunately, the model lets us separate *independent control of political power* from *the creation of additional aggregate political power*.

Suppose the creator has one vote. It might immediately transfer 5% of that vote to its daughter. Then the creator has 0.95 votes and the daughter has 0.05.

The daughter genuinely controls her share. The parent cannot override it or take it back simply because they disagree. Over time, the creator could transfer more of its original voting authority.

Let $f(t)$ be the amount transferred and $a(t)$ the adjustment imposed by the franchise bond.

Then:

$$
\begin{aligned}
    \text{Creator weight}&=1-f(t)+a(t), \\
    \text{Daughter weight}&=f(t).
\end{aligned}
$$

Their combined weight is:

$$
1-f(t)+a(t)+f(t)=1+a(t).
$$

The transferred fraction cancels!

So, as long as the creator retains a nonnegative voting balance and the daughter is treated as politically aligned for the purposes of this accounting model, the original franchise-neutrality calculation is unchanged.

This potentially lets a new mind participate politically from birth.

She could even eventually control the entirety of her creator's original vote before the public system issues a second credit.

In that case, the creator temporarily gives up its own vote. Later, the public issuance process allows both minds to hold full credits independently.

So we can distinguish:

**Political individuation:** a new mind acquires genuine independent control over political authority.

**Political expansion:** the civilization introduces additional aggregate voting authority.

These need not occur at the same time. Of course, the scheme still doesn't give every newly created person immediate equal voting weight. It merely offers a path to immediate participation without increasing the total weight of the lineage. Also, under the current scheme the creator is under no obligation to allocate any of their current political weight to their daughter minds. Having such a minimum allocated to a daughter mind is another constitutional rule that could be added.

This is nevertheless, probably the most dystopian aspect of the proposal: that if there are huge amounts of new minds being created, their eventual enfranchisement date might come an extremely long time after their initial creation.

### A.4 A potential loophole via death

There's a loophole in the original mechanism that deserves a closer look. We've been imagining very long-lived digital minds, but longevity is not immortality. A creator could die, shut down permanently, be deleted, or otherwise cease to exist before completing its franchise-bond obligations.

And in a civilization with copyable minds, perhaps an agent could deliberately arrange to terminate an instance at a strategically convenient moment.

This is especially problematic because our original franchise bond has a peculiar structure:

| Time | Creator's political adjustment |
| --- | --- |
| Period 0 | Small penalty |
| Period 1 | Positive bonus |
| Period 2 | Large penalty |
| Period 5 onward | Daughter receives a permanent new credit |

The creator's period-two penalty is essential to making the entire contract neutral.

But what if the creator collects its period-one bonus and then dies before period two?

If the daughter retains her promised voting credits while the parent's unpaid penalty disappears, the lineage has potentially obtained additional political influence without paying its full price.

And the creator may privately know something about its own expected survival that the government doesn't.

We could imagine setting up political life-insurance pools, with premiums depending on the probability that creators die before their obligations mature.

But then we face another private-information problem: how do we know the creator's mortality risk?

Fortunately, there's a simpler approach.

#### A.4.1. Move the future penalty into an upfront payment

Recall our original contract:

$$
\begin{aligned}
    a_0(r)&=-B(r)+rB'(r)-Mr^2, \\
    a_1(r)&=-B'(r)+2Mr, \\
    a_2(r)&=-M.
\end{aligned}
$$

The crucial feature is that the final negative adjustment is always $-M$.

It doesn't depend on the reported discount factor.

What if we eliminate that future deduction and instead require the creator to make a slightly larger upfront payment?

The creator's true discount factor $z$ lies in the admissible interval $[0,q]$.

So the present value of the period-two penalty is:

$$
Mz^2.
$$

We don't know $z$, but we do know that:

$$
Mz^2\leq Mq^2.
$$

We can therefore conservatively replace the future penalty with an upfront charge of:

$$
\boxed{C=Mq^2.}
$$

The modified contract becomes:

| Time | Creator's adjustment |
| --- | --- |
| Period 0 | $a_0(r)-Mq^2$ |
| Period 1 | $a_1(r)$ |
| Period 2 | No penalty |
| Daughter maturity | Daughter receives her promised new credits |

We've moved the risky future liability into an immediate, irrevocably secured sacrifice of voting weight.

There is no longer a period-two debt that the creator can escape by dying.

Importantly, this upfront charge has to be a *real payment*, not merely a refundable deposit. If the creator gets the voting weight back later, that return must be explicitly included in the contract's payoff.

And the payment must actually be executed or constitutionally secured, rather than being a debt that can be discharged through death or forking.

#### A.4.2. Why this is still incentive-compatible

Here's the nice part.

Let $U_{\mathrm{old}}(z,r)$ be the creator's payoff under our original quadratic contract.

We've already proved that:

$$
U_{\mathrm{old}}(z,r)\leq 0,
$$

with equality exactly when $r=z$.

Now consider the modified contract.

We have removed the period-two deduction, worth $-Mz^2$ to the creator, and replaced it with a report-independent upfront deduction of $-Mq^2$.

The new payoff is therefore:

$$
\begin{aligned}
    U_{\mathrm{new}}(z,r)&=U_{\mathrm{old}}(z,r)+Mz^2-Mq^2 \\
    &=\boxed{U_{\mathrm{old}}(z,r)-M(q^2-z^2)}.
\end{aligned}
$$

Since $z\leq q$,

$$
M(q^2-z^2)\geq 0.
$$

Therefore:

$$
\boxed{U_{\mathrm{new}}(z,r)\leq 0.}
$$

**No creator can obtain a positive discounted political-credit payoff from the modified contract, regardless of its actual discount factor or report.**

But there's another nice property.

The extra term,

$$
-M(q^2-z^2),
$$

doesn't depend on the reported discount factor $r$.

That means it doesn't change which report the creator prefers.

So, provided the promised contract runs to completion, truthful reporting remains strictly optimal.

We have preserved incentive compatibility and no-positive-profit, while eliminating the future negative obligation that made the contract vulnerable to death.

What have we given up?

Exact neutrality for every type.

A creator with the maximum permitted discount factor $z=q$ still breaks exactly even when reporting truthfully.

A less patient creator incurs a small additional cost:

$$
\boxed{\text{Extra cost}=M(q^2-z^2).}
$$

This is the price of making the contract conservative enough that no future negative obligations need to be collected.

#### A.4.3 A numerical example

Let's return to our earlier example:

-   True discount factor: $z=0.2$.

-   Maximum permitted discount factor: $q=0.3$.

-   Quadratic parameter: $M=0.5$.

-   Daughter receives one additional permanent credit starting in period 5.

The original contract was:

| Period | Creator's adjustment |
| --- | --- |
| 0 | −0.0183 |
| 1 | +0.1895 |
| 2 | −0.5000 |
| 5 onward | Daughter receives +1 |

The new upfront charge replacing the period-two penalty is:

$$
Mq^2=0.5(0.3)^2=0.045.
$$

So the modified contract is:

| Period | Creator's adjustment |
| --- | --- |
| 0 | −0.0633 |
| 1 | +0.1895 |
| 2 onward | No further penalty |
| 5 onward | Daughter receives +1 |

The creator never has to surrender half a vote at period two.

Instead, it pays a little more at creation.

What's its discounted political payoff if it survives?

$$
\begin{aligned}
    U_{\mathrm{new}}&=-0.0633+0.2(0.1895)+\frac{0.2^5}{1-0.2} \\
    &=-0.0633+0.0379+0.0004 \\
    &=\boxed{-0.025}.
\end{aligned}
$$

So the creator incurs a small net cost rather than breaking even.

And it can no longer avoid a large negative obligation by dying before the third period, because that obligation no longer exists.

There is also a useful scaling result.

Remember that when we delay the daughter's additional voting credits, the curvature of the benefit function falls, so we can choose a smaller $M$.

As $M$ approaches zero, the conservative overpayment

$$
M(q^2-z^2)
$$

also approaches zero.

Thus, for any fixed admissible discount-factor range bounded away from one, we can make this death-resistant contract arbitrarily close to neutral by delaying the daughter's new political credits sufficiently far into the future.

That may require extremely long delays, of course. But mathematically, death robustness doesn't force us to impose a large permanent political cost on every creator.

### A.5. The daughter's voting rights should vest independently of the parent

Now consider another issue. Suppose the parent pays its initial penalty and creates a genuinely independent daughter. The daughter is promised an additional voting credit in the future. Should that promise disappear if the parent dies?

I think we should distinguish between a *provisional sponsorship reservation* and a *vested political entitlement*.

Initially, the vote mint might reserve future issuance capacity for the daughter, conditional on the sponsor completing the necessary political obligations.

Once those obligations have been completed or irrevocably secured, the daughter receives a vested entitlement to the promised allocation schedule. After that point, the entitlement belongs to the daughter. It is no longer contingent on the creator's continued existence.

A simple version of the mechanism could look like this:

| Event | Political status |
| --- | --- |
| Daughter created | Recognized as an independent mind; issuance reservation provisional |
| Period 0 | Creator makes upfront political payment |
| Period 1 | Creator receives the scheduled bonus; sponsorship checkpoint completed |
| End of period 1 | Daughter's issuance reservation becomes irrevocably vested |
| Period 2 onward | No unpaid parental penalties |
| Period 5 onward | Daughter receives her promised new credit, regardless of whether the parent remains alive |

Notice what we've accomplished. Before vesting, the daughter has a provisional entitlement to future newly issued voting power. After vesting, that future entitlement is hers independently of her parent. If the parent dies a thousand years later, it doesn't matter. The parent has no remaining negative obligations, and the daughter already owns the political claim. And if she eventually creates daughters of her own, she can enter into her own franchise-bond contracts, using her own unencumbered political entitlements.

We have separated the *sponsor's responsibility for creating the claim* from the *daughter's subsequent ownership of the claim*. That's an appealing constitutional property.

A qualification: in this particular upfront-payment construction, all negative obligations are already secured at period zero. Consequently, delaying vesting until the end of period one is not strictly necessary for the no-profit proof. We could potentially allow the daughter's entitlement to vest as soon as the initial payment is irrevocably completed, provided the public issuance reservation is also secured.

Earlier vesting might be constitutionally preferable, because it reduces the time during which a new mind's prospective rights depend on the continued existence of its sponsor.

### A.6. What if the parent dies before the checkpoint?

Suppose we use the more conservative checkpoint design, where the daughter doesn't acquire her irrevocable future issuance entitlement until the end of period one. If the parent dies before that point, the provisional reservation expires.

The daughter continues to exist as an independent person. She doesn't lose her welfare rights, her autonomy, or any other basic protections merely because her sponsor died. But she would need a new sponsor or another legally established route into the public issuance process to acquire the same additional political entitlement.

The original reserved issuance capacity returns to the common pool rather than remaining indefinitely occupied.

Now let's check the incentives.

Define the total upfront cost:

$$
c(r)=-a_0(r)+Mq^2.
$$

Under the relevant assumptions, $c(r)\geq 0$, and the creator's period-one bonus $a_1(r)\geq 0$.

If the creator survives the checkpoint, its total payoff is:

$$
U_{\mathrm{new}}(z,r)=-c(r)+za_1(r)+B(z).
$$

We've already proved that this is nonpositive.

Suppose the creator privately knows it has probability $s$ of surviving until the checkpoint.

If dying before the checkpoint cancels both its period-one bonus and the daughter's unvested future issuance, the expected payoff becomes:

$$
\boxed{U_s(z,r)=-c(r)+s[za_1(r)+B(z)]}.
$$

Since both the bonus and daughter's benefit are nonnegative, and $s\leq 1$,

$$
U_s(z,r)\leq U_{\mathrm{new}}(z,r)\leq 0.
$$

Therefore:

$$
\boxed{U_s(z,r)\leq 0\quad\text{for every }s\in[0,1].}
$$

This is quite useful.

**The constitution doesn't need to know the creator's mortality probability to prevent profitable creation under this model.**

A creator that is almost certain to die before the checkpoint cannot gain by leaving the obligation unfinished.

Early death merely causes it to forfeit future positive benefits while retaining the initial political cost.

This avoids the need for a complicated mortality-insurance system, at least for the goal of preventing positive discounted political-credit gains.

### A.7. Survival uncertainty can still distort reporting

There's a subtle issue worth mentioning.

Our original contract was designed so that creators report their actual discount factor truthfully.

But if a creator might die before receiving its bonus, the contract's incentives change.

Suppose the creator's true discount factor is $z$, but it believes its probability of surviving through the checkpoint is $s$.

Its expected payoff is:

$$
U_s(z,r)=-c(r)+s[za_1(r)+B(z)].
$$

Under our quadratic construction, differentiating with respect to the report gives an optimal choice of:

$$
\boxed{r^*=sz}
$$

provided the resulting report is in the admissible interval.

So a creator with $z=0.2$ and a 50% survival probability prefers to report:

$$
r^*=0.1.
$$

It's effectively behaving as though its discount factor were lower, because it might not live to receive the promised bonus.

In other words, the contract is no longer truthfully eliciting *intrinsic time preference*.

It's eliciting something closer to survival-adjusted time preference.

But the crucial point is that this doesn't break our nonprofitable-reproduction guarantee.

Every available contract still has nonpositive expected value.

For our constitutional objective, perhaps we don't actually care whether agents truthfully reveal their psychological discount factors. We care whether they can obtain additional political power by strategically creating new voters.

So we can give up strict truthfulness under mortality uncertainty while retaining the more important no-positive-profit property.

Of course, if exact preference elicitation is itself an objective, we would need to redesign the mechanism to account for mortality risk.

### A.8. What about inherited parental votes?

There's one last death-related complication. Earlier, we suggested a daughter mind could start voting earlier than her own voting allocation by her parent transferring some of their own voting allocation to her. While both minds are alive, the transfers cancel: the parent loses the voting weight and the daughter gains it.

But what happens if the parent dies? If her transferred fraction survives, the original transfer becomes a form of political inheritance which is ultimately a benefit that would not have existed had the daughter not been created. This thus violates our conception of franchise neutrality.

The obvious solution would be to simply delete any transferred voting power to the daughter if the original creator dies. However, this risks disenfranchising the daughter suddenly if she has her vote removed upon the death of her parent.

This is an unavoidable tradeoff and we thus have to decide whether avoiding disenfranchisement or maintaining the fixed voting weight is more important overall.

It is important to note that a parent being able to transfer some fraction of their own allocation and relinquish control over it is also dangerous, since it introduces the potential for vote-buying/selling. If somebody can transfer part of their voting allocation arbitrarily, then they could be incentivised to do this in terms of side-payments of e.g. direct economic value, thus collapsing the system again into a plutocracy. If these kinds of vote transfers are allowed, they would have to be highly regulated to e.g. within-lineage, and even that is potentially exploitable.

### A.9. What exactly is a voting credit?

Throughout we have assumed a system subtly different to standard democracy as present today. Today, there are regular elections on a fixed timetable, and every elector has exactly one equal vote that they can cast in every election. Throughout we have been assuming a slightly different system which we think is more suited to this post-singularity setting.

Specifically, we assume a much more liquid and direct form of democracy with elections regularly ongoing on a variety of topics simultaneously, which we think should be much more feasible due to radically lower communication and coordination costs with machine minds. Because elections are regular and almost continuous, we introduce linearly splittable votes such that each elector must allocate a fixed voting credit across issues. This forces them to specify strength of preference per vote rather than just voting identically in each election.

An interesting question here is why we use linear votes vs e.g. quadratic voting which penalizes preference strength in a linear way. Quadratic voting thus directly incentivises voting in proportion to your preference strength. Linear voting, by contrast, can encourage 'bang-bang' voting of putting all weight onto your single strongest preference, depending on your utility function.

However, quadratic voting is vulnerable to precisely the kind of mind-splitting or daughter-mind-creation that we discuss here. Imagine if instead of spending two votes on an issue you care about, you instead create a daughter mind or copy mind and allocate half your voting credit to this second mind. Each can then only spend one vote on the issue, sidestepping the quadratic penalty. This can be countered by e.g. enforcing the quadratic penalty not per individual but per mind-lineage, but then we encounter issues of precisely delineating what and who is contained within a lineage, have potential issues of coalitions being formed to defeat the quadratic penalty, and are potentially penalizing actually independent and autonomous daughters because of the votes of the rest of their lineage. Linear voting is the only voting scheme that is invariant to reallocations of voting credits between agents.

Another possibility, which we are largely agnostic to here, is storable votes. Namely, if you do not fully allocate your voting credit in a period, does it disappear, or can you carry the voting credits across time. Naively, storable votes seem good in that they allow agents to build capacity for decisions they really care about by foregoing immediate political power, however this could also cause serious political inequality if agents are politically inactive for a long period of time. One compromise possibility is to have storable credits with some decay rate such that even if an agent never exercises voting credits, there is a finite maximum of credits they can ever accumulate.

[^1]: As Churchill said: *"democracy is the worst form of Government except for all those other forms that have been tried"*

[^2]: It is worth noting that even if we do not grant AI suffrage, we will eventually see the same problem with human populations in a world of genetic engineering and artificial wombs. Here, it will be possible for highly resourced entities to create large populations reasonably quickly (in a few decades) with highly predictable political and voting dispositions due to genetic engineering or cloning since political views seem to be highly heritable.

[^3]: Endogenous electorates are not new at all. They exist today and political actors do often try to exploit differential fertility between groups with different political dispositions or immigration and naturalization of new voters to shape the electorate and ultimately gain power. Modern democracies don't appear to have particular defenses in their governance structure against this and just rely on the natural friction that doing this today is somewhat hard and takes a long time, and often results are not fully predictable. What AI does here is just make the problem vastly more serious since the cost of creating a new electorate becomes relatively trivial.

[^4]: Note that quadratic voting is hard to make work with daughter minds, since it benefits parents to create daughter minds to avoid the superlinear preference intensity penalty

[^5]: There's a subtle assumption hiding here: the newly minted credits must actually dilute active political authority. Merely creating unused credits in a government reserve does not do that.
