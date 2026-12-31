---
title: "Generative Models-Part II: Denoising Diffusion Probabilistic Models (DDPMs)"
date: 2026-12-31
permalink: /blog/Latent-Variable-Model-Part-II/
excerpt: "This blog presents descriptions and minimal implementation demos for denoising diffusion probabilistic models."
tags: [Machine Learning]
lang: en
published: true
---

A denoising diffusion probabilistic model (DDPM) uses two Markov chains. The forward chain gradually adds Gaussian noise to a data sample. The learned reverse chain starts from Gaussian noise and generates a sample by removing noise one step at a time.

| ![DDPM_Forward_Reverse](../img/DDPM_Forward_Reverse.png)     |
| ------------------------------------------------------------ |
| **Fig:** Illustration of denoising diffusion probabilistic models. Note that the generated sample is not exactly the same as the data sample. |

# The forward diffusion process

Let $$\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)$$ be a sample from the data distribution. Over $$T$$ steps, the forward process produces a sequence of increasingly noisy samples $$\boldsymbol{x}_1,\ldots,\boldsymbol{x}_T$$. The variance schedule $$\{\beta_t\}_{t=1}^T$$, with $$0<\beta_t<1$$, controls how much noise each step adds.

The forward transition and the joint conditional distribution of the chain are

$$
\begin{aligned}
q(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1})
&= \mathcal{N}\!\left(
\boldsymbol{x}_t;\sqrt{1-\beta_t}\,\boldsymbol{x}_{t-1},\,
\beta_t\boldsymbol{I}
\right), \\
q(\boldsymbol{x}_{1:T} \mid \boldsymbol{x}_0)
&= \prod_{t=1}^T q(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}).
\end{aligned}
$$

Define

$$
\alpha_t=1-\beta_t,\qquad
\bar{\alpha}_t=\prod_{i=1}^t\alpha_i,\qquad
\bar{\alpha}_0=1.
$$

Integrating out the intermediate states gives

$$
q(\boldsymbol{x}_t \mid \boldsymbol{x}_0)
= \int \prod_{i=1}^{t}q(\boldsymbol{x}_i \mid \boldsymbol{x}_{i-1})
\,\mathrm{d}\boldsymbol{x}_{1:t-1}.
$$

Each transition is linear and Gaussian. Repeated application of the Gaussian marginalization formula in Bishop's *Pattern Recognition and Machine Learning*, Eq. (2.115), gives

$$
q(\boldsymbol{x}_t \mid \boldsymbol{x}_0)
= \mathcal{N}\!\left(
\boldsymbol{x}_t;\sqrt{\bar{\alpha}_t}\,\boldsymbol{x}_0,\,
(1-\bar{\alpha}_t)\boldsymbol{I}
\right).
$$

This closed form lets us sample $$\boldsymbol{x}_t$$ directly, without simulating the preceding steps. We draw

$$
\boldsymbol{x}_t
= \sqrt{\bar{\alpha}_t}\,\boldsymbol{x}_0
+ \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},
\qquad
\boldsymbol{\epsilon}\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I}).
$$

Here $$\boldsymbol{\epsilon}$$ represents the accumulated noise up to time $$t$$, standardized to have identity covariance. If the schedule satisfies $$\bar{\alpha}_T\to 0$$ as $$T\to\infty$$, then $$q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)$$ converges to $$\mathcal{N}(\boldsymbol{0},\boldsymbol{I})$$.

# The reverse denoising process

## Learning the reverse transition

To reverse the forward chain, we would like to sample from $$q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)$$. Bayes' rule gives

$$
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
= \frac{
q(\boldsymbol{x}_t\mid\boldsymbol{x}_{t-1})\,q(\boldsymbol{x}_{t-1})
}{q(\boldsymbol{x}_t)}.
$$

Both marginals depend on the unknown data distribution. For example, if we replace the data distribution by the empirical distribution of $$N$$ training samples, the marginal at time $$t$$ becomes

$$
\hat q(\boldsymbol{x}_t)
= \frac{1}{N}\sum_{i=1}^{N}
q(\boldsymbol{x}_t\mid\boldsymbol{x}_0^{(i)}).
$$

Evaluating this sum directly requires all $$N$$ samples at every reverse step. We instead train a model $$p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)$$ that can generate samples without consulting the training set.

The true reverse transition need not be Gaussian. For sufficiently small diffusion steps, a Gaussian can approximate it when the noisy data density is smooth. A DDPM starts from the standard Gaussian prior $$p(\boldsymbol{x}_T)=\mathcal{N}(\boldsymbol{x}_T;\boldsymbol{0},\boldsymbol{I})$$ and defines the reverse Markov chain by

$$
\begin{aligned}
p_\theta(\boldsymbol{x}_{0:T})
&=p(\boldsymbol{x}_T)
\prod_{t=1}^{T}p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t),\\
p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
&=\mathcal{N}\!\left(
\boldsymbol{x}_{t-1};
\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t),\,
\boldsymbol{\Sigma}_\theta(\boldsymbol{x}_t,t)
\right).
\end{aligned}
$$

## The exact posterior given the clean sample

During training, we know which clean sample $$\boldsymbol{x}_0$$ produced $$\boldsymbol{x}_t$$. Conditioning on $$\boldsymbol{x}_0$$ makes the posterior of $$\boldsymbol{x}_{t-1}$$ exactly Gaussian for $$t\geq 2$$. By Bayes' rule and the Markov property,

$$
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
= \frac{
q(\boldsymbol{x}_t\mid\boldsymbol{x}_{t-1})\,
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_0)
}{
q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)
}.
$$

For fixed $$\boldsymbol{x}_t$$ and $$\boldsymbol{x}_0$$, the denominator is constant with respect to $$\boldsymbol{x}_{t-1}$$. Substituting the Gaussian densities yields

$$
\begin{aligned}
&q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)\\
&\quad\propto
\exp\!\left\{-\frac{1}{2}\left[
\frac{\|\boldsymbol{x}_t-\sqrt{\alpha_t}\,\boldsymbol{x}_{t-1}\|_2^2}{\beta_t}
+
\frac{\|\boldsymbol{x}_{t-1}-\sqrt{\bar{\alpha}_{t-1}}\,\boldsymbol{x}_0\|_2^2}
{1-\bar{\alpha}_{t-1}}
\right]\right\}.
\end{aligned}
$$

Expanding the squares and keeping only the terms that depend on $$\boldsymbol{x}_{t-1}$$ gives

$$
\begin{aligned}
&q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
\propto
\exp\!\left\{-\frac{1}{2}\left[
a_t\|\boldsymbol{x}_{t-1}\|_2^2
-2\langle\boldsymbol{b}_t,\boldsymbol{x}_{t-1}\rangle
\right]\right\},\\
&a_t=\frac{\alpha_t}{\beta_t}+\frac{1}{1-\bar{\alpha}_{t-1}},
\qquad
\boldsymbol{b}_t=
\frac{\sqrt{\alpha_t}}{\beta_t}\boldsymbol{x}_t
+\frac{\sqrt{\bar{\alpha}_{t-1}}}{1-\bar{\alpha}_{t-1}}\boldsymbol{x}_0.
\end{aligned}
$$

Completing the square gives the posterior

$$
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
=\mathcal{N}\!\left(
\boldsymbol{x}_{t-1};
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t,\boldsymbol{x}_0),\,
\tilde{\beta}_t\boldsymbol{I}
\right),
$$

with variance coefficient and mean

$$
\begin{aligned}
\tilde{\beta}_t
&= \frac{1}{a_t}
= \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t,\\
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t,\boldsymbol{x}_0)
&= \frac{\boldsymbol{b}_t}{a_t}\\
&= \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\,\boldsymbol{x}_t
+ \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1-\bar{\alpha}_t}\,\boldsymbol{x}_0.
\end{aligned}
$$

Solving the forward sampling equation for $$\boldsymbol{x}_0$$ gives

$$
\boldsymbol{x}_0
=\frac{1}{\sqrt{\bar{\alpha}_t}}
\left(\boldsymbol{x}_t-\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}\right).
$$

Substituting this expression into the posterior mean yields

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t,\boldsymbol{x}_0)
=\frac{1}{\sqrt{\alpha_t}}
\left(
\boldsymbol{x}_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}
\right).
$$

# The variational lower bound

Treat $$\boldsymbol{x}_{1:T}$$ as latent variables. For a fixed data sample $$\boldsymbol{x}_0$$, define the evidence lower bound (ELBO) by

$$
\mathcal{L}_{\mathrm{ELBO}}(\boldsymbol{x}_0;\theta)
=
\mathbb{E}_{q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)}
\left[
\log\frac{p_\theta(\boldsymbol{x}_{0:T})}
{q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)}
\right].
$$

The nonnegativity of the Kullback–Leibler (KL) divergence gives

$$
\begin{aligned}
&\log p_\theta(\boldsymbol{x}_0)
-\mathcal{L}_{\mathrm{ELBO}}(\boldsymbol{x}_0;\theta)\\
&\quad =
D_{\mathrm{KL}}\!\left(
q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)
\,\|\,p_\theta(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)
\right)\geq 0.
\end{aligned}
$$

Negating the bound and averaging over the data distribution gives an **upper bound on the expected negative log-likelihood**. With $$q(\boldsymbol{x}_{0:T})=q(\boldsymbol{x}_0)q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)$$, we have

$$
\begin{aligned}
\mathbb{E}_{q(\boldsymbol{x}_0)}[-\log p_\theta(\boldsymbol{x}_0)]
&\leq \underbrace{-\mathbb{E}_{q(\boldsymbol{x}_0)}
\left[\mathcal{L}_{\mathrm{ELBO}}(\boldsymbol{x}_0;\theta)\right]}_{L_{\mathrm{VLB}}}\\
&=\mathbb{E}_{q(\boldsymbol{x}_{0:T})}
\left[\log\frac{q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)}
{p_\theta(\boldsymbol{x}_{0:T})}\right].
\end{aligned}
$$

## Decomposing the negative ELBO

Substituting the forward and reverse factorizations gives

$$
L_{\mathrm{VLB}}
=\mathbb{E}_{q(\boldsymbol{x}_{0:T})}
\left[
\log\frac{
\prod_{t=1}^{T}q(\boldsymbol{x}_t\mid\boldsymbol{x}_{t-1})
}{
p(\boldsymbol{x}_T)
\prod_{t=1}^{T}p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
}
\right].
$$

We can compare the chains one transition at a time by factoring the forward path distribution in reverse order. For a fixed $$\boldsymbol{x}_0$$, the Markov property gives

$$
q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)
=q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)
\prod_{t=2}^{T}q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0).
$$

Taking the logarithm of the ratio and evaluating each conditional expectation gives

$$
L_{\mathrm{VLB}}=L_T+\sum_{t=2}^{T}L_{t-1}+L_0.
$$

The **prior matching term** measures the discrepancy between the terminal distribution and the chosen prior. It is given by

$$
L_T
=\mathbb{E}_{q(\boldsymbol{x}_0)}
\left[
D_{\mathrm{KL}}\!\left(
q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)\,\|\,p(\boldsymbol{x}_T)
\right)
\right].
$$

With a fixed variance schedule and a standard Gaussian prior, $$L_T$$ is independent of $$\theta$$.

Each **denoising term** compares the exact posterior conditioned on the clean sample with the learned reverse transition through the expected KL divergence

$$
L_{t-1}
=\mathbb{E}_{q(\boldsymbol{x}_0,\boldsymbol{x}_t)}
\left[
D_{\mathrm{KL}}\!\left(
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
\,\|\,p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
\right)
\right],
\qquad 2\leq t\leq T.
$$

Both distributions in this KL divergence are Gaussian, so the divergence has a closed form.

The **reconstruction term** is the expected negative log-likelihood of the clean sample given the first noisy state. It takes the form

$$
L_0=-\mathbb{E}_{q(\boldsymbol{x}_0,\boldsymbol{x}_1)}
\left[\log p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)\right].
$$

## KL divergence between two Gaussian distributions

Let $$Q_1=\mathcal{N}(\boldsymbol{\mu}_1,\boldsymbol{\Sigma}_1)$$ and $$Q_2=\mathcal{N}(\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)$$ be two Gaussian distributions on $$\mathbb{R}^d$$ with positive definite covariance matrices. Writing $$\boldsymbol{\Delta}=\boldsymbol{\mu}_1-\boldsymbol{\mu}_2$$, we have

$$
\begin{aligned}
D_{\mathrm{KL}}(Q_1\,\|\,Q_2)
=\frac{1}{2}\Bigg[
&\boldsymbol{\Delta}^{\mathsf T}\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Delta}
+\operatorname{tr}(\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Sigma}_1)\\
&-d+\log\frac{\det\boldsymbol{\Sigma}_2}{\det\boldsymbol{\Sigma}_1}
\Bigg].
\end{aligned}
$$

If $$\boldsymbol{\Sigma}_1=\boldsymbol{\Sigma}_2=\boldsymbol{\Sigma}$$, this reduces to

$$
D_{\mathrm{KL}}(Q_1\,\|\,Q_2)
=\frac{1}{2}
(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)^{\mathsf T}
\boldsymbol{\Sigma}^{-1}
(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2).
$$

# Optimizing the reverse process

## Predicting the posterior mean

For $$2\leq t\leq T$$, the two distributions in $$L_{t-1}$$ are

$$
\begin{aligned}
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
&=\mathcal{N}\!\left(
\boldsymbol{x}_{t-1};
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t,\boldsymbol{x}_0),\,
\tilde{\beta}_t\boldsymbol{I}
\right),\\
p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
&=\mathcal{N}\!\left(
\boldsymbol{x}_{t-1};
\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t),\,
\sigma_t^2\boldsymbol{I}
\right).
\end{aligned}
$$

We fix the reverse covariance at $$\boldsymbol{\Sigma}_\theta(\boldsymbol{x}_t,t)=\sigma_t^2\boldsymbol{I}$$. The two choices considered in DDPM are $$\sigma_t^2=\beta_t$$ and $$\sigma_t^2=\tilde{\beta}_t$$. In either case, the covariance terms in the Gaussian KL divergence are independent of $$\theta$$. Thus

$$
L_{t-1}
=\mathbb{E}_{q(\boldsymbol{x}_0,\boldsymbol{x}_t)}
\left[
\frac{1}{2\sigma_t^2}
\left\|
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t,\boldsymbol{x}_0)
-\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t)
\right\|_2^2
\right]+C_t,
\tag{23}
$$

where $$C_t$$ is independent of $$\theta$$ and vanishes when $$\sigma_t^2=\tilde{\beta}_t$$.

Equation (23) is a regression problem. We use the clean sample $$\boldsymbol{x}_0$$ to compute the target mean during training. The model must predict that mean using only $$\boldsymbol{x}_t$$ and $$t$$.

## From mean prediction to noise prediction

Draw $$\boldsymbol{x}_0\sim q(\boldsymbol{x}_0)$$ and $$\boldsymbol{\epsilon}\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I})$$ independently. In the following expectations, write $$\boldsymbol{x}_t$$ for the deterministic function

$$
\boldsymbol{x}_t(\boldsymbol{x}_0,\boldsymbol{\epsilon})
=\sqrt{\bar{\alpha}_t}\,\boldsymbol{x}_0
+\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}.
$$

Using the two expressions for the posterior mean from Section 2.2, we can rewrite Eq. (23) as

$$
\begin{aligned}
L_{t-1}-C_t
&=\mathbb{E}_{\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[\frac{1}{2\sigma_t^2}\left\|
\tilde{\boldsymbol{\mu}}_t\!\left(
\boldsymbol{x}_t,
\frac{\boldsymbol{x}_t-\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}}
{\sqrt{\bar{\alpha}_t}}
\right)
-\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t)
\right\|_2^2\right]\\
&=\mathbb{E}_{\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[\frac{1}{2\sigma_t^2}\left\|
\frac{1}{\sqrt{\alpha_t}}\left(
\boldsymbol{x}_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}
\right)
-\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t)
\right\|_2^2\right].
\end{aligned}
\tag{24}
$$

Given $$\boldsymbol{x}_t$$ and $$t$$, the only unknown quantity in the target on the second line of Eq. (24) is the noise $$\boldsymbol{\epsilon}$$. Let $$\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)$$ predict this noise. The corresponding estimate of the clean sample is

$$
\hat{\boldsymbol{x}}_{0,\theta}(\boldsymbol{x}_t,t)
=\frac{\boldsymbol{x}_t-\sqrt{1-\bar{\alpha}_t}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)}
{\sqrt{\bar{\alpha}_t}}.
$$

Substituting this estimate into the posterior mean gives the parameterization

$$
\begin{aligned}
\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t)
&=\tilde{\boldsymbol{\mu}}_t\!\left(
\boldsymbol{x}_t,\hat{\boldsymbol{x}}_{0,\theta}(\boldsymbol{x}_t,t)
\right)\\
&=\frac{1}{\sqrt{\alpha_t}}
\left(
\boldsymbol{x}_t-
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)
\right).
\end{aligned}
\tag{25}
$$

Substituting Eq. (25) into Eq. (24) cancels the terms involving $$\boldsymbol{x}_t$$ outside the noise predictor. This yields the weighted mean squared error

$$
L_{t-1}-C_t
=\mathbb{E}_{\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[
\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar{\alpha}_t)}
\left\|
\boldsymbol{\epsilon}-
\boldsymbol{\epsilon}_\theta\!\left(
\sqrt{\bar{\alpha}_t}\,\boldsymbol{x}_0+
\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},t
\right)
\right\|_2^2
\right].
\tag{26}
$$

## Sampling from the learned reverse process

To generate a sample, draw $$\boldsymbol{x}_T\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I})$$. For $$t=T,T-1,\ldots,1$$, apply the update

$$
\boldsymbol{x}_{t-1}
=\frac{1}{\sqrt{\alpha_t}}
\left(
\boldsymbol{x}_t-
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)
\right)
+\sigma_t\boldsymbol{z}_t.
\tag{27}
$$

Draw a fresh $$\boldsymbol{z}_t\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I})$$ at each step with $$t>1$$. At $$t=1$$, set $$\boldsymbol{z}_1=\boldsymbol{0}$$ and return $$\boldsymbol{x}_0$$.

**Connection to Langevin dynamics.** The time index $$t$$ tells the network which noise level it is processing. Let $$q_t$$ denote the marginal density of $$\boldsymbol{x}_t$$. The optimal noise predictor under squared loss satisfies

$$
\boldsymbol{\epsilon}^*(\boldsymbol{x}_t,t)
=\mathbb{E}[\boldsymbol{\epsilon}\mid\boldsymbol{x}_t,t]
=-\sqrt{1-\bar{\alpha}_t}\,\nabla_{\boldsymbol{x}_t}\log q_t(\boldsymbol{x}_t).
$$

Thus the noise predictor provides a scaled estimate of the negative score of the noisy data distribution. Before the final step, Eq. (27) combines a rescaled current state, a correction in the estimated score direction, and a Gaussian perturbation. The last two terms explain the resemblance to Langevin dynamics.

## The simplified training objective

Dropping the time-dependent weight in Eq. (26) gives the per-step noise prediction loss

$$
L_{\mathrm{simple},t}
=\mathbb{E}_{\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[
\left\|
\boldsymbol{\epsilon}
-\boldsymbol{\epsilon}_\theta\!\left(
\sqrt{\bar{\alpha}_t}\,\boldsymbol{x}_0
+\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},t
\right)
\right\|_2^2
\right].
$$

The simplified DDPM objective uses this loss at all time steps, including $$t=1$$, with equal weight for each step. Sampling $$t$$ uniformly from $$\{1,\ldots,T\}$$ gives

$$
L_{\mathrm{simple}}
=\frac{1}{T}\sum_{t=1}^{T}L_{\mathrm{simple},t}
=\mathbb{E}_{t,\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[
\left\|\boldsymbol{\epsilon}
-\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)\right\|_2^2
\right].
$$

At a fixed $$t\geq 2$$, removing a positive scalar weight leaves the minimizer of that term unchanged. When a single network serves all time steps, removing the weights changes their relative contributions to training. The simplified loss therefore differs from the original negative ELBO.

# DDPM training and sampling

**Shared setup.** Choose a variance schedule $$\{\beta_t\}_{t=1}^T$$ with $$0<\beta_t<1$$ and precompute

$$
\bar{\alpha}_0=1,\qquad
\alpha_t=1-\beta_t,\qquad
\bar{\alpha}_t=\alpha_t\bar{\alpha}_{t-1}
\quad (t=1,\ldots,T).
$$

### Algorithm 1. Training

**Input** — Training data $$\mathcal{D}$$, noise predictor $$\boldsymbol{\epsilon}_\theta$$, and learning rate $$\eta$$.

$$
\begin{array}{rl}
1 & \text{Initialize }\theta.\\
2 & \textbf{repeat}\\
3 & \quad \boldsymbol{x}_0 \sim \mathrm{Uniform}(\mathcal{D})\\
4 & \quad t \sim \mathrm{Uniform}(\{1,\ldots,T\})\\
5 & \quad \boldsymbol{\epsilon}\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I})\\
6 & \quad \boldsymbol{x}_t \gets
\sqrt{\bar{\alpha}_t}\,\boldsymbol{x}_0+
\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}\\
7 & \quad \hat{\boldsymbol{\epsilon}}\gets
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)\\
8 & \quad \ell \gets \|\boldsymbol{\epsilon}-\hat{\boldsymbol{\epsilon}}\|_2^2\\
9 & \quad \theta\gets\theta-\eta\nabla_\theta\ell\\
10 & \textbf{until }\text{the stopping criterion is met}\\
11 & \textbf{return }\theta
\end{array}
$$

Line 6 samples directly from $$q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)$$. Line 8 estimates the simplified objective in Section 4.4, which drops the time-dependent weight in Eq. (26). For a mini-batch, repeat lines 3–8 independently for each example and use the mean loss in line 9.

### Algorithm 2. Sampling

**Input** — Trained noise predictor $$\boldsymbol{\epsilon}_\theta$$ and reverse standard deviations $$\{\sigma_t\}_{t=1}^T$$. The two variance choices in Section 4.1 are

$$
\sigma_t^2=\beta_t
\qquad\text{or}\qquad
\sigma_t^2=\tilde{\beta}_t
=\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t
\qquad (t\geq 2).
$$

$$
\begin{array}{rl}
1 & \boldsymbol{x}_T\sim \mathcal{N}(\boldsymbol{0},\boldsymbol{I})\\
2 & \textbf{for }t=T,T-1,\ldots,1\textbf{ do}\\
3 & \quad \hat{\boldsymbol{\epsilon}}\gets
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)\\
4 & \quad \boldsymbol{\mu}_t\gets
\displaystyle\frac{1}{\sqrt{\alpha_t}}\left(
\boldsymbol{x}_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,
\hat{\boldsymbol{\epsilon}}\right)\\[6pt]
5 & \quad \textbf{if }t>1\textbf{ then }\boldsymbol{z}_t\sim
\mathcal{N}(\boldsymbol{0},\boldsymbol{I})
\textbf{ else }\boldsymbol{z}_t\gets\boldsymbol{0}\\
6 & \quad \boldsymbol{x}_{t-1}\gets \boldsymbol{\mu}_t+\sigma_t\boldsymbol{z}_t\\
7 & \textbf{end for}\\
8 & \textbf{return }\boldsymbol{x}_0
\end{array}
$$

Line 4 computes the reverse mean in Eq. (25). Lines 5–6 implement Eq. (27) with fresh noise at each step except the last. The predicted noise $$\hat{\boldsymbol{\epsilon}}$$ determines the mean, while $$\boldsymbol{z}_t$$ supplies the randomness of the reverse transition.

# References
1. Ho, Jonathan, et al. “Denoising Diffusion Probabilistic Models.” Advances in Neural Information Processing Systems, vol. 33, Curran Associates, 2020, pp. 6840–6851.