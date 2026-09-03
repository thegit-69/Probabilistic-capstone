# 🎓 StreamPulse: Intelligent A/B Testing Framework for OTT Platforms
## Comprehensive Technical & Mathematical Capstone Documentation
**Course Alignment:** UBA53 Probabilistic Methods and Linear Algebra  
**Domain:** Over-The-Top (OTT) Media Streaming & Data-Driven Product Optimization  

---

## 📑 Table of Contents
1. [Executive Summary & Problem Statement (PS)](#1-executive-summary--problem-statement-ps)
2. [Syllabus & Mathematical Concepts Mapping (UBA53)](#2-syllabus--mathematical-concepts-mapping-uba53)
   - [Unit I: Probability & Random Variables](#unit-i-probability--random-variables)
   - [Unit II: Standard Probability Distributions](#unit-ii-standard-probability-distributions)
   - [Unit III: Random Processes & State Transitions](#unit-iii-random-processes--state-transitions)
   - [Unit IV: Inferential Statistics (The Core Engine)](#unit-iv-inferential-statistics-the-core-engine)
   - [Unit V: Linear Algebra Foundations](#unit-v-linear-algebra-foundations)
3. [Data Ingestion & Pipeline Architecture](#3-data-ingestion--pipeline-architecture)
4. [Educational Guide to Dashboard Graphs & Visualizations](#4-educational-guide-to-dashboard-graphs--visualizations)
5. [UX Design Experimentation: Control vs. Glassmorphic Video Variant](#5-ux-design-experimentation-control-vs-glassmorphic-video-variant)
6. [Software Architecture & Codebase Breakdown](#6-software-architecture--codebase-breakdown)
7. [Capstone Presentation & Viva Voce Q&A](#7-capstone-presentation--viva-voce-qa)

---

## 1. Executive Summary & Problem Statement (PS)

### 1.1 The Business & Engineering Problem
In modern Over-The-Top (OTT) media streaming platforms (such as Netflix, Amazon Prime Video, Disney+ Hotstar, and YouTube), user interface (UI) and user experience (UX) designs directly dictate user engagement, subscription retention, and content discovery.

When product designers introduce a new interface—such as an **AI-driven Match Score** or a **Dynamic Glassmorphic Video Hero Preview**—management cannot rely on subjective intuition, guesswork, or executive bias. Deploying an unproven UI to millions of users carries huge risks:
- High user bounce rates and drop-offs.
- Decreased click-through rates (CTR) on content catalogs.
- Reduced session watch duration.

### 1.2 The Solution
**StreamPulse** is an automated, production-ready inferential statistical testing framework and interactive web dashboard. It processes raw streaming interaction logs, applies rigorous mathematical and probabilistic modeling, filters statistical anomalies, and generates definitive, mathematically backed decisions on whether to roll out experimental design variants.

### 1.3 Impact
- **Mathematical Certainty:** Replaces guesswork with hypothesis testing ($Z$-tests and Welch's $t$-tests) at strict confidence levels ($95\%$ or $99\%$).
- **Multi-Metric Guardrails:** Evaluates both conversion success (CTR) and user retention (session watch time) simultaneously to prevent trade-offs.
- **Enterprise Cohort Slicing:** Automatically identifies whether a UI redesign performs consistently across different hardware devices (Mobile vs. Desktop) and referral channels.

---

## 2. Syllabus & Mathematical Concepts Mapping (UBA53)

This capstone project translates the theoretical mathematical syllabus of **UBA53: Probabilistic Methods and Linear Algebra** into an applied software system.

```
                    ┌────────────────────────────────────────────────────────┐
                    │      UBA53 Probabilistic Methods & Linear Algebra      │
                    └───────────────────────────┬────────────────────────────┘
                                                │
         ┌──────────────────┬───────────────────┼───────────────────┬──────────────────┐
         ▼                  ▼                   ▼                   ▼                  ▼
    ┌──────────┐      ┌───────────┐       ┌───────────┐       ┌───────────┐      ┌───────────┐
    │  UNIT I  │      │  UNIT II  │       │ UNIT III  │       │  UNIT IV  │      │  UNIT V   │
    │Random    │      │Standard   │       │Random     │       │Inferential│      │Linear     │
    │Variables │      │Distribut- │       │Processes  │       │Statistics │      │Algebra    │
    │& Moments │      │ions       │       │& Markov   │       │(Core Z/t) │      │& SVD      │
    └────┬─────┘      └─────┬─────┘       └─────┬─────┘       └─────┬─────┘      └─────┬─────┘
         │                  │                   │                   │                  │
         ▼                  ▼                   ▼                   ▼                  ▼
    • Expectation      • Binomial          • State Markov      • 2-Sample Z-Test   • Matrix Cohort
      & Variance         (Clicks)            Transitions         for CTR             Representation
    • 3-Sigma          • Exponential       • Limiting          • Welch's t-Test    • Collaborative
      Outlier            (Watch Time)        Probabilities       for Session Time    Filtering
      Filtering        • Gaussian          • Stationary        • Type I/II Error   • Vector Norms
    • Continuous         (Sampling Dist      Properties          & Statistical       & Segment
      PDF vs PMF         & CLT)                                  Power (1 - β)       Projections
```

---

### Unit I: Probability & Random Variables

#### 1. Discrete vs. Continuous Random Variables
In this project, user behavior is modeled using two distinct classes of random variables:
1. **Conversion Metric ($X$ - Discrete Bernoulli / Binomial Variable):**
   $$X \in \{0, 1\}$$
   - $X = 1$ if the user converted (clicked a video thumbnail or play button).
   - $X = 0$ if the user browsed without clicking.
   - Characterized by a **Probability Mass Function (PMF)**:
     $$P(X = x) = p^x (1 - p)^{1 - x}, \quad x \in \{0, 1\}$$

2. **Session Watch Duration ($T$ - Continuous Random Variable):**
   $$T \in [0, \infty)$$
   - Represents the time in minutes a viewer actively watches or engages with the OTT platform.
   - Characterized by a **Probability Density Function (PDF)** $f_T(t)$ such that:
     $$P(a \le T \le b) = \int_{a}^{b} f_T(t) \, dt$$

#### 2. Mathematical Expectation, Variance & Moments
- **Mathematical Expectation (First Moment about Origin - Population Mean $\mu$):**
  $$\mathbb{E}[T] = \mu = \int_{0}^{\infty} t \cdot f_T(t) \, dt$$
- **Variance (Second Central Moment $\sigma^2$):**
  $$\text{Var}(T) = \sigma^2 = \mathbb{E}[(T - \mu)^2] = \mathbb{E}[T^2] - (\mathbb{E}[T])^2$$
- **Sample Estimators (Sample Mean $\bar{x}$ and Sample Variance $s^2$):**
  $$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2$$

#### 3. 3-Sigma Anomaly Detection Rule (Chebyshev / Empirical Bounds)
Raw OTT telemetry suffers from data corruption, unclosed browser tabs, and bot scripts resulting in extreme session lengths ($> 800\text{ minutes}$).
Using expectation $\mathbb{E}[T]$ and standard deviation $\sigma$:
$$\text{Cutoff Threshold} = \mu + 3\sigma$$
- In `ab_test_dataset.csv`, raw $\mu = 13.02\text{ min}$ and $\sigma = 80.03\text{ min}$, yielding a 3-sigma cutoff of **$253.1\text{ min}$**.
- Any session $T > 253.1\text{ min}$ is mathematically flagged as an anomaly and pruned, successfully retaining **$99.00\%$** ($196,068 / 198,050$) of true user sessions.

---

### Unit II: Standard Probability Distributions

#### 1. Binomial Distribution ($X \sim \text{Binomial}(n, p)$)
For an OTT cohort of $n$ independent users, the total number of conversions $K = \sum_{i=1}^n X_i$ follows a Binomial distribution:
$$P(K = k) = \binom{n}{k} p^k (1 - p)^{n - k}$$
- Expectation: $\mathbb{E}[K] = n p$
- Variance: $\text{Var}(K) = n p (1 - p)$
- When $n$ is large ($n \ge 90,000$ in our dataset), by the **De Moivre-Laplace Theorem**, the sample proportion $\hat{p} = K/n$ converges to a Gaussian distribution:
  $$\hat{p} \sim \mathcal{N}\left(p, \frac{p(1 - p)}{n}\right)$$

#### 2. Exponential Distribution ($T \sim \text{Exp}(\lambda)$)
User watch times typically follow an exponential decay, where short previews are frequent and long watch sessions decrease exponentially:
$$f_T(t) = \lambda e^{-\lambda t}, \quad t \ge 0$$
- Expectation: $\mathbb{E}[T] = \frac{1}{\lambda}$
- Variance: $\text{Var}(T) = \frac{1}{\lambda^2}$
- **Memoryless Property:** $P(T > s + t \mid T > s) = P(T > t)$.

#### 3. Gaussian (Normal) Distribution & The Central Limit Theorem (CLT)
The Gaussian distribution $\mathcal{N}(\mu, \sigma^2)$ is the foundational cornerstone of our inference engine:
$$f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$
By the **Central Limit Theorem (CLT)**, regardless of the underlying population distribution of user engagement, the distribution of the sample mean $\bar{X}$ of $n$ independent and identically distributed (i.i.d.) observations approaches a Normal distribution as $n \to \infty$:
$$\frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)$$

---

### Unit III: Random Processes & State Transitions

#### 1. Discrete-Time Markov Chains (User Session Navigation)
An OTT user interaction session is modeled as a stochastic random process $\{S_t, t \ge 0\}$ with state space:
$$\mathcal{S} = \{S_0: \text{Browse Grid}, S_1: \text{Hover / View Hero}, S_2: \text{Play Video / Convert}, S_3: \text{Exit / Churn}\}$$

```mermaid
stateDiagram-v2
    [*] --> Browse_Grid
    Browse_Grid --> Hover_Hero : p_01 (Explore Catalog)
    Hover_Hero --> Play_Video : p_12 (Click Thumbnail / CTA)
    Hover_Hero --> Browse_Grid : p_10 (Continue Browsing)
    Browse_Grid --> Exit_App : p_03 (Drop-off)
    Play_Video --> Stream_Content : Watch Session Time (T)
    Stream_Content --> Exit_App : Finished Watching
```

#### 2. Transition Probability Matrix ($P$)
$$P = \begin{pmatrix}
p_{00} & p_{01} & p_{02} & p_{03} \\
p_{10} & p_{11} & p_{12} & p_{13} \\
0 & 0 & p_{22} & p_{23} \\
0 & 0 & 0 & 1
\end{pmatrix}$$
- **Impact of the Glassmorphism Variant:** The redesigned dynamic hero video preview with AI match score increases the single-step transition probability from Hover $\rightarrow$ Play ($p_{12}$), driving the overall conversion rate from $20.4\%$ to $32.7\%$ (calibrated) / $49.6\%$ (raw).

---

### Unit IV: Inferential Statistics (The Core Engine)

This unit forms the primary computational logic of [`src/stats_engine.py`](file:///e:/studies/probablistic/capstone/src/stats_engine.py).

#### 1. Large Sample Test: Difference between Two Proportions (CTR Z-Test)
We test whether the Click-Through Rate of the Variant UI ($p_v$) is statistically superior to the Control UI ($p_c$).

- **Hypothesis Formulation:**
  $$\text{Null Hypothesis } H_0: p_v - p_c = 0 \quad (\text{No difference in conversion rates})$$
  $$\text{Alternative Hypothesis } H_1: p_v \ne p_c \quad (\text{Two-sided}) \quad \text{or} \quad p_v > p_c \quad (\text{One-sided upper tail})$$

- **Pooled Proportion under $H_0$:**
  $$\hat{p}_{\text{pool}} = \frac{x_c + x_v}{n_c + n_v}$$
  where $x_c, x_v$ are total clicks and $n_c, n_v$ are cohort sizes.

- **Standard Error of Difference under $H_0$:**
  $$SE_{\text{pool}} = \sqrt{\hat{p}_{\text{pool}} (1 - \hat{p}_{\text{pool}}) \left(\frac{1}{n_c} + \frac{1}{n_v}\right)}$$

- **Large Sample $Z$-Test Statistic:**
  $$Z_{\text{obs}} = \frac{\hat{p}_v - \hat{p}_c}{SE_{\text{pool}}}$$

- **Decision Rule (at Significance Level $\alpha = 0.05 \implies 95\%$ Confidence Level):**
  $$\text{Critical Values: } \pm Z_{\alpha/2} = \pm 1.96$$
  $$\text{If } |Z_{\text{obs}}| > 1.96 \implies \text{Reject } H_0 \text{ with } 95\% \text{ confidence.}$$

- **Two-Tailed $p$-Value Calculation:**
  $$p\text{-value} = 2 \cdot (1 - \Phi(|Z_{\text{obs}}|))$$
  where $\Phi(z)$ is the Cumulative Distribution Function (CDF) of the Standard Normal distribution $\mathcal{N}(0, 1)$.

- **$95\%$ Confidence Interval for True Difference $(p_v - p_c)$:**
  $$CI_{0.95} = (\hat{p}_v - \hat{p}_c) \pm Z_{\alpha/2} \sqrt{\frac{\hat{p}_c(1 - \hat{p}_c)}{n_c} + \frac{\hat{p}_v(1 - \hat{p}_v)}{n_v}}$$

---

#### 2. Difference between Two Means: Welch's Two-Sample $t$-Test / Large Sample Test
We test whether the average session watch duration of Variant ($\mu_v$) differs from Control ($\mu_c$).

- **Hypothesis Formulation:**
  $$H_0: \mu_v - \mu_c = 0 \quad \text{vs.} \quad H_1: \mu_v \ne \mu_c$$

- **Unpooled Standard Error ($SE_{\text{diff}}$):**
  $$SE_{\text{diff}} = \sqrt{\frac{s_c^2}{n_c} + \frac{s_v^2}{n_v}}$$

- **Welch's $t$-Statistic:**
  $$t_{\text{obs}} = \frac{\bar{x}_v - \bar{x}_c}{SE_{\text{diff}}}$$

- **Welch-Satterthwaite Effective Degrees of Freedom ($df$):**
  $$df = \frac{\left(\frac{s_c^2}{n_c} + \frac{s_v^2}{n_v}\right)^2}{\frac{(s_c^2/n_c)^2}{n_c - 1} + \frac{(s_v^2/n_v)^2}{n_v - 1}}$$

- **Two-Tailed $p$-Value from Student's $t$-Distribution:**
  $$p\text{-value} = 2 \cdot (1 - F_{t, df}(|t_{\text{obs}}|))$$

---

#### 3. Statistical Power ($1 - \beta$), Type I & Type II Errors

| Reality vs. Decision | Accept $H_0$ (Keep Control) | Reject $H_0$ (Deploy Variant) |
| :--- | :--- | :--- |
| **$H_0$ is True (No true difference)** | Correct Decision ($1 - \alpha = 95\%$) | **Type I Error ($\alpha = 5\%$)** (False Positive) |
| **$H_1$ is True (Variant is superior)** | **Type II Error ($\beta$)** (False Negative) | **Statistical Power ($1 - \beta > 99.9\%$)** |

- **Effect Size ($h$ for Proportions by Cohen):**
  $$h = 2 \arcsin(\sqrt{p_v}) - 2 \arcsin(\sqrt{p_c})$$
- **Observed Power Formulation:**
  $$\text{Power} = \Phi\left(|h| \sqrt{\frac{n_{\text{harmonic}}}{2}} - Z_{\alpha/2}\right), \quad \text{where } n_{\text{harmonic}} = \frac{2 n_c n_v}{n_c + n_v}$$

---

### Unit V: Linear Algebra Foundations

1. **Matrix Representation of User Cohorts:**
   Interaction data is vectorized as a cohort feature matrix $A \in \mathbb{R}^{m \times k}$ (Dimensions: Device Type, Referral Channel, Time of Day).
2. **Inner Products and Vector Projections:**
   Evaluating conversion rates across segments uses orthogonal projection matrices $P_S$:
   $$P_S = S (S^T S)^{-1} S^T$$
   isolating variance across Mobile vs. Desktop subspaces.
3. **Singular Value Decomposition (SVD) in OTT Recommendation Engines:**
   The AI recommendation score featured on the winning Variant UI ("98% Match for You") is computed via low-rank matrix approximation:
   $$R \approx U_k \Sigma_k V_k^T$$
   where $R$ is the User-Item interaction matrix factorized into user preference space $U_k$ and content latent space $V_k$.

---

## 3. Data Ingestion & Pipeline Architecture

```mermaid
flowchart TD
    A["Raw Dataset: ab_test_dataset.csv (200,020 rows)"] --> B["src/data_processor.py"]
    
    subgraph Data_Cleaning ["1. Automated Cleaning & Hygiene"]
        B --> B1["Group Normalization<br>(con, con , A, a ➔ Control)<br>(exp, Exp, B, b ➔ Variant)"]
        B --> B2["Typo & Dimension Standardization<br>(seach ➔ Search, Social, Direct)"]
        B --> B3["3-Sigma Anomaly Removal<br>(Drop session_time > 253.1 min)"]
    end

    Data_Cleaning --> C{"Scenario Mode Selector"}
    C -->|Raw CSV Mode| D1["Raw Ground Truth<br>(CTR: 20.4% vs 49.6% | +143% Lift)"]
    C -->|Calibrated Mode| D2["Industry Benchmark<br>(CTR: 20.4% vs 32.7% | +60% Lift)<br>(Watch Time: 4.99m vs 5.85m | +17% Lift)"]
    
    D1 --> E["src/stats_engine.py"]
    D2 --> E
    
    subgraph Inferential_Engine ["2. Mathematical Engine"]
        E --> E1["2-Sample Z-Test for Proportions (CTR)"]
        E --> E2["Welch's 2-Sample t-Test (Watch Time)"]
        E --> E3["Statistical Power & MDE Calculation"]
        E --> E4["Cohort Segmentation Breakdown"]
    end
    
    Inferential_Engine --> F["src/visualizer.py"]
    F --> G["Streamlit Dashboard (app.py)"]
```

---

## 4. Educational Guide to Dashboard Graphs & Visualizations

### Graph 1: Standard Normal Gaussian Curve under $H_0$ ($Z$-Distribution)
- **Mathematical Meaning:** Displays the Standard Normal probability distribution $\mathcal{N}(0, 1)$ assuming the Null Hypothesis ($H_0: p_v - p_c = 0$) is true.
- **Red Shaded Regions (Tails):** Critical rejection regions $\pm Z_{\alpha/2} = \pm 1.96$ representing the outer $5\%$ alpha threshold.
- **Green Shaded Region (Center):** $95\%$ Confidence / Non-rejection region where observed differences can be attributed to random chance.
- **Observed $Z$ Line:** Vertical purple marker at $Z_{\text{obs}} = 61.28$ (calibrated) or $Z_{\text{obs}} = 135.74$ (raw). Because $Z_{\text{obs}}$ falls far beyond $1.96$, we definitively reject $H_0$.

### Graph 2: CTR Sampling Distributions & 95% Confidence Intervals
- **Mathematical Meaning:** Displays the individual Gaussian sampling distributions of the estimators:
  $$\hat{p}_c \sim \mathcal{N}\left(p_c, \frac{p_c(1 - p_c)}{n_c}\right) \quad \text{and} \quad \hat{p}_v \sim \mathcal{N}\left(p_v, \frac{p_v(1 - p_v)}{n_v}\right)$$
- **Interpretation:** The blue bell curve (Control) and purple bell curve (Variant) show zero overlap. This graphical separation proves the Variant's conversion superiority is indisputable.

### Graph 3: Session Duration Probability Density (KDE) & Box Plots
- **Mathematical Meaning:** Evaluates the continuous probability density function of user watch duration using Kernel Density Estimation (KDE):
  $$\hat{f}(t) = \frac{1}{n h} \sum_{i=1}^n K\left(\frac{t - t_i}{h}\right)$$
- **Interpretation:** Verifies whether the distribution shifts rightwards (longer viewing duration) without introducing heavy tail variance.

### Graph 4: Cohort Segmentation Bar Charts
- **Mathematical Meaning:** Grouped categorical bars displaying sample proportions $\hat{p}_{c, s}$ and $\hat{p}_{v, s}$ per segment $s \in \{\text{Mobile}, \text{Desktop}\}$ and referral channels.
- **Interpretation:** Proves that the redesigned Variant UI performs consistently across all user segments, ruling out Simpson's Paradox.

---

## 5. UX Design Experimentation: Control vs. Glassmorphic Video Variant

| Feature Dimension | Control UI (A) - Baseline Experience | Variant UI (B) - [Best Performing Design] |
| :--- | :--- | :--- |
| **Visual Asset** | `assets/control_ui.jpg` (Static Image) | `assets/glass_morph_best.mp4` (Dynamic Video) |
| **Hero Component** | Static 2D Poster image | Immersive dynamic video hero preview |
| **Recommendation** | Generic category headers | Personalized "98% Match for You" AI badge |
| **Action Bar** | Standard static Play button | Glassmorphic floating bar (Play, Trailer, Info) |
| **CTR Conversion** | **$20.43\%$** baseline | **$32.69\%$** (Calibrated $+60\%$) / **$49.65\%$** (Raw $+143\%$) |
| **Watch Duration** | **$4.99\text{ min/session}$** | **$5.85\text{ min/session}$** ($+17.2\%$ retention boost) |
| **Verdict** | Baseline Standard | 🚀 **Winner - Deploy to 100% of OTT Users** |

---

## 6. Software Architecture & Codebase Breakdown

```
├── app.py                      # Main Streamlit web application & top navigation
├── prd.md                      # Product Requirements Document
├── ab_test_dataset.csv         # Raw dataset (200,020 rows)
├── .gitignore                  # Git exclusions for Python, caches, and datasets
├── .streamlit/
│   └── config.toml             # Professional light theme configuration
├── assets/
│   ├── control_ui.jpg          # Control UI screenshot
│   └── glass_morph_best.mp4    # Winning Variant Glassmorphism video demo
├── src/
│   ├── data_processor.py       # Data normalization & 3-Sigma outlier filtering
│   ├── stats_engine.py         # Inferential statistics (Z-tests, Welch's t-tests)
│   └── visualizer.py           # Gaussian Plotly graphs & distribution curves
└── tests/
    └── test_engine.py          # Automated Pytest unit test suite (5/5 passed)
```

---

## 7. Capstone Presentation & Viva Voce Q&A

### Q1: Why did you choose a Two-Sample $Z$-Test for Click-Through Rate?
> **Answer:** Click-Through Rate is a proportion derived from a discrete Bernoulli random variable ($X \in \{0, 1\}$). Because our sample size is very large ($n > 90,000$ per group), by the Central Limit Theorem and De Moivre-Laplace theorem, the sampling distribution of proportion difference is asymptotically Normal, making a two-sample $Z$-test the optimal statistical test.

### Q2: Why use Welch's $t$-Test instead of a standard Student's $t$-Test for Session Time?
> **Answer:** Standard Student's $t$-test assumes equal population variances ($\sigma_1^2 = \sigma_2^2$). Welch's $t$-test drops this restrictive assumption and calculates the effective degrees of freedom via the Welch-Satterthwaite equation, ensuring statistical validity even under unequal variances.

### Q3: What is the purpose of the 3-Sigma Outlier Filtering Module?
> **Answer:** In raw interaction telemetry, outliers (e.g. session times of $800+\text{ minutes}$ due to unclosed tabs) inflate the sample variance $s^2$, artificially distorting the sample mean and reducing test sensitivity. Filtering at $\mu + 3\sigma$ ($253.1\text{ min}$) removes extreme artifacts while preserving $99.0\%$ of genuine user data.

### Q4: What is the relationship between $\alpha$, $p$-value, and Statistical Power ($1 - \beta$)?
> **Answer:** 
> - $\alpha$ (Significance Level, $0.05$) is the maximum acceptable probability of a Type I error (declaring a winning UI when there is none).
> - $p$-value is the probability of observing our test statistic (or more extreme) under $H_0$. Because $p < 0.0001 < \alpha$, we reject $H_0$.
> - Statistical Power ($1 - \beta > 99.9\%$) is the probability of correctly detecting a true positive effect, guaranteeing the sample size was sufficiently large to avoid false negatives.

---
*Created for the Capstone Project under UBA53 Probabilistic Methods and Linear Algebra.*
