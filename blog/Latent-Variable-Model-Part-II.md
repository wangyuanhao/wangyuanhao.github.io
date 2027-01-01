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

![DDPM_Forward_Reverse](../img/DDPM_Forward_Reverse.png)

**Fig. 1:** *Illustration of denoising diffusion probabilistic models. Note that the generated sample is not exactly the same as the data sample.*

# 1. The forward diffusion process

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

# 2. The reverse denoising process

## 2.1. Learning the reverse transition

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

For 8-bit images, the last step $$t=1$$ uses the Gaussian to assign probabilities to discrete pixel values. [Appendix B](#appendix-b-discretizing-the-gaussian-decoder) derives the discrete likelihood and evaluates it on a full RGB image.

## 2.2. The exact posterior given the clean sample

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

# 3. The variational lower bound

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

## 3.1. Decomposing the negative ELBO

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

## 3.2. KL divergence between two Gaussian distributions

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

# 4. Optimizing the reverse process

## 4.1. Predicting the posterior mean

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

## 4.2. From mean prediction to noise prediction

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
\right\|_2^2\right]. \\
& = \mathbb{E}_{\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[\frac{1}{2\sigma_t^2}\left\|\frac{\beta_t}{\sqrt{\alpha_{t}}\sqrt{1-\bar{\alpha}_t}}\left[ \frac{\sqrt{\alpha_{t}}\sqrt{1-\bar{\alpha}_t}}{\beta_{t}}\left(\frac{1}{\sqrt{\alpha}_{t}}\boldsymbol{x}_{t}- \boldsymbol{\mu}_{\theta}(\boldsymbol{x}_{t}, t)\right)  - \boldsymbol{\epsilon}\right]
\right\|_2^2\right]. 
\end{aligned}
\tag{24}
$$

Let 

$$
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)=\frac{\sqrt{\alpha_{t}}\sqrt{1-\bar{\alpha}_t}}{\beta_{t}}\left(\frac{1}{\sqrt{\alpha}_{t}}\boldsymbol{x}_{t}- \boldsymbol{\mu}_{\theta}(\boldsymbol{x}_{t}, t)\right)
\tag{25}
$$

be the noise predictor. Then we have

$$
\boldsymbol{\mu}_\theta(\boldsymbol{x}_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(
\boldsymbol{x}_t-
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)
\right).
$$

The corresponding estimate of the clean sample is

$$
\hat{\boldsymbol{x}}_{0,\theta}(\boldsymbol{x}_t,t)
=\frac{\boldsymbol{x}_t-\sqrt{1-\bar{\alpha}_t}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)}
{\sqrt{\bar{\alpha}_t}}.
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

#### The reconstruction term as a noise prediction loss

Equation (26) follows from a Gaussian KL divergence for $$t\geq 2$$. At $$t=1$$, conditioning on $$\boldsymbol{x}_0$$ already determines the target of the reverse step, so the posterior variance is $$\tilde{\beta}_1=0$$. We therefore derive the loss for $$\boldsymbol{x}_1\to\boldsymbol{x}_0$$ directly from the reconstruction likelihood in Section 3.1.

For a continuous Gaussian decoder with fixed variance $$\sigma_1^2>0$$, let

$$
p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)
=\mathcal{N}\!\left(
\boldsymbol{x}_0;
\boldsymbol{\mu}_\theta(\boldsymbol{x}_1,1),
\sigma_1^2\boldsymbol{I}
\right).
$$

Expanding the negative log-likelihood gives

$$
\begin{aligned}
L_0
&=-\mathbb{E}_{q(\boldsymbol{x}_0,\boldsymbol{x}_1)}
\left[\log p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)\right]\\
&=\frac{1}{2\sigma_1^2}
\mathbb{E}_{q(\boldsymbol{x}_0,\boldsymbol{x}_1)}
\left[
\left\|\boldsymbol{x}_0-\boldsymbol{\mu}_\theta(\boldsymbol{x}_1,1)\right\|_2^2
\right]+C_0,
\end{aligned}
$$

where $$C_0$$ is independent of $$\theta$$. Since $$\bar{\alpha}_1=\alpha_1=1-\beta_1$$, the first forward step is $$\boldsymbol{x}_1=\sqrt{\alpha_1}\,\boldsymbol{x}_0+\sqrt{\beta_1}\,\boldsymbol{\epsilon}$$. We can now solve for the clean sample and compare it with the reverse mean from Eq. (25) at $$t=1$$.

$$
\begin{aligned}
\boldsymbol{x}_0
&=\frac{1}{\sqrt{\alpha_1}}
\left(\boldsymbol{x}_1-\sqrt{\beta_1}\,\boldsymbol{\epsilon}\right),\\
\boldsymbol{\mu}_\theta(\boldsymbol{x}_1,1)
&=\frac{1}{\sqrt{\alpha_1}}
\left(\boldsymbol{x}_1-\sqrt{\beta_1}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_1,1)\right).
\end{aligned}
$$

The observed noisy sample cancels when we subtract the two expressions. The reconstruction error is therefore proportional to the noise prediction error.

$$
\boldsymbol{x}_0-\boldsymbol{\mu}_\theta(\boldsymbol{x}_1,1)
=\sqrt{\frac{\beta_1}{\alpha_1}}
\left(\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_1,1)-\boldsymbol{\epsilon}\right).
$$

Substituting this identity into the reconstruction loss yields

$$
\boxed{
L_0-C_0
=\frac{\beta_1}{2\sigma_1^2\alpha_1}
\mathbb{E}_{\boldsymbol{x}_0,\boldsymbol{\epsilon}}
\left[
\left\|\boldsymbol{\epsilon}-
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_1,1)\right\|_2^2
\right].
}
$$

The coefficient agrees with the weight in Eq. (26) evaluated at $$t=1$$.

$$
\frac{\beta_1^2}{2\sigma_1^2\alpha_1(1-\bar{\alpha}_1)}
=\frac{\beta_1}{2\sigma_1^2\alpha_1}.
$$

Thus $$L_0$$ contributes to training through the noise prediction loss at $$t=1$$. This equivalence is exact for the continuous Gaussian decoder. [Appendix B](#appendix-b-discretizing-the-gaussian-decoder) shows how to compute the corresponding probability for each discrete pixel value.

## 4.3. Sampling from the learned reverse process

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

[Appendix A](#appendix-a-the-score-function-and-langevin-dynamics) explains how the predicted noise determines the direction of the update and why the sampler also draws fresh Gaussian noise.

## 4.4. The simplified training objective

Equation (26) gives the weighted noise prediction loss for $$t\geq 2$$. Section 4.2 derives the corresponding loss for $$t=1$$. Dropping the time-dependent weights yields the per-step loss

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

# 5. DDPM training and sampling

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

![minimal_ddpm_demo](../img/minimal_ddpm_demo.png)

**Fig. 2:** *Results of an implementation demo.*

# Appendix A. The score function and Langevin dynamics

## A.1. What does the noise predictor learn?

Several clean images can give rise to the same noisy observation $$\boldsymbol{x}_t$$, each with a different noise realization. During training we know the noise we added. During sampling the network sees only $$\boldsymbol{x}_t$$ and $$t$$. What prediction minimizes the squared error given this information?

Write $$\boldsymbol{m}_t=\mathbb{E}[\boldsymbol{\epsilon}\mid\boldsymbol{x}_t,t]$$. For any prediction $$\boldsymbol{u}$$ based on $$\boldsymbol{x}_t$$ and $$t$$, expanding the square gives

$$
\begin{aligned}
&\mathbb{E}\!\left[\|\boldsymbol{\epsilon}-\boldsymbol{u}\|_2^2
\mid\boldsymbol{x}_t,t\right]\\
&\quad=\mathbb{E}\!\left[\|\boldsymbol{\epsilon}-\boldsymbol{m}_t\|_2^2
\mid\boldsymbol{x}_t,t\right]
+\|\boldsymbol{m}_t-\boldsymbol{u}\|_2^2.
\end{aligned}
$$

The cross term vanishes because the conditional mean of $$\boldsymbol{\epsilon}-\boldsymbol{m}_t$$ is zero. Only the second term depends on the prediction. The optimal noise predictor under squared loss is therefore

$$
\boldsymbol{\epsilon}^*(\boldsymbol{x}_t,t)
=\mathbb{E}[\boldsymbol{\epsilon}\mid\boldsymbol{x}_t,t].
$$

## A.2. The score of a probability density

For a differentiable density $$p$$, its **score function** in diffusion modeling is the gradient of the log density with respect to the input $$\boldsymbol{x}$$ wherever $$p(\boldsymbol{x})>0$$.

$$
\boldsymbol{s}_p(\boldsymbol{x})=\nabla_{\boldsymbol{x}}\log p(\boldsymbol{x}).
$$

Where the score is nonzero, it points in the direction of steepest local increase in the log density. For example, if $$p=\mathcal{N}(\boldsymbol{\mu},\sigma^2\boldsymbol{I})$$, then

$$
\log p(\boldsymbol{x})=C-\frac{\|\boldsymbol{x}-\boldsymbol{\mu}\|_2^2}{2\sigma^2},
\qquad
\boldsymbol{s}_p(\boldsymbol{x})=\frac{\boldsymbol{\mu}-\boldsymbol{x}}{\sigma^2}.
$$

The score points toward the Gaussian mean. For example, if $$p=\mathcal N(2,1)$$, the score is $$+2$$ at $$x=0$$, zero at $$x=2$$, and $$-2$$ at $$x=4$$. In each case we differentiate with respect to the observation.

## A.3. From the conditional score to the marginal score

Fix a time step $$t$$ and write $$a_t=\sqrt{\bar{\alpha}_t}$$ and $$b_t=\sqrt{1-\bar{\alpha}_t}$$. Given a clean sample $$\boldsymbol{x}_0$$, the forward process draws $$\boldsymbol{x}_t=a_t\boldsymbol{x}_0+b_t\boldsymbol{\epsilon}$$. Applying the Gaussian score formula to this forward step gives the **conditional score**.

$$
\nabla_{\boldsymbol{x}_t}\log q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)
=\frac{a_t\boldsymbol{x}_0-\boldsymbol{x}_t}{b_t^2}
=-\frac{\boldsymbol{\epsilon}}{b_t}.
$$

This score points toward the scaled clean sample $$a_t\boldsymbol{x}_0$$. At sampling time we do not know which clean sample produced the observation. We therefore consider the **marginal density** of the noisy data.

$$
q_t(\boldsymbol{x}_t)
=\int q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)\,q(\mathrm{d}\boldsymbol{x}_0).
$$

Here $$q(\mathrm{d}\boldsymbol{x}_0)$$ denotes the data distribution. For the empirical distribution in Section 2.1, this integral is an average over the training set.

Differentiate the Gaussian mixture under the integral and use $$\nabla q=q\,\nabla\log q$$. Bayes' rule turns the weighted average in the second line into a conditional expectation in the third line.

$$
\begin{aligned}
\nabla_{\boldsymbol{x}_t}\log q_t(\boldsymbol{x}_t)
&=\frac{\int\nabla_{\boldsymbol{x}_t}q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)
\,q(\mathrm{d}\boldsymbol{x}_0)}{q_t(\boldsymbol{x}_t)}\\
&=\int\nabla_{\boldsymbol{x}_t}\log q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)
\,\frac{q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)}{q_t(\boldsymbol{x}_t)}
\,q(\mathrm{d}\boldsymbol{x}_0)\\
&=\mathbb{E}\!\left[
\nabla_{\boldsymbol{x}_t}\log q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)
\mid\boldsymbol{x}_t,t\right]\\
&=-\frac{1}{b_t}\mathbb{E}[\boldsymbol{\epsilon}\mid\boldsymbol{x}_t,t].
\end{aligned}
$$

Thus the marginal score averages the conditional scores, giving more weight to clean samples that are more likely given the observation. Combining this identity with the squared-loss optimum yields

$$
\boxed{
\boldsymbol{\epsilon}^*(\boldsymbol{x}_t,t)
=-\sqrt{1-\bar{\alpha}_t}\,
\nabla_{\boldsymbol{x}_t}\log q_t(\boldsymbol{x}_t).
}
$$

This explains why the network takes $$t$$ as an input. Each noise level has its own marginal density $$q_t$$ and noise scale $$b_t$$. By regressing on the noise added during training, the network learns to estimate the score at each level without evaluating the mixture over the entire training set.

**How does the score denoise an observation?** Take the conditional expectation of $$\boldsymbol{x}_t=a_t\boldsymbol{x}_0+b_t\boldsymbol{\epsilon}$$ given $$\boldsymbol{x}_t$$ and $$t$$. Substituting the optimal predictor gives

$$
\begin{aligned}
a_t\,\mathbb E[\boldsymbol{x}_0\mid\boldsymbol{x}_t,t]
&=\boldsymbol{x}_t-b_t\,\boldsymbol{\epsilon}^*(\boldsymbol{x}_t,t)\\
&=\boldsymbol{x}_t+b_t^2\,\nabla_{\boldsymbol{x}_t}\log q_t(\boldsymbol{x}_t).
\end{aligned}
$$

The score correction moves the observation to the posterior mean of the **scaled** clean sample. Dividing by $$a_t$$ gives the optimal squared-error estimate of $$\boldsymbol{x}_0$$. Equation (27) uses the same score direction to estimate the mean of the preceding state $$\boldsymbol{x}_{t-1}$$.

## A.4. Connection to Langevin dynamics

Define the learned score by $$\boldsymbol{s}_\theta(\boldsymbol{x}_t,t)=-\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)/b_t$$. Substituting it into Eq. (27) gives

$$
\boldsymbol{x}_{t-1}
=\underbrace{\frac{\boldsymbol{x}_t}{\sqrt{\alpha_t}}}_{\text{rescaling}}
+\underbrace{\frac{\beta_t}{\sqrt{\alpha_t}}\,
\boldsymbol{s}_\theta(\boldsymbol{x}_t,t)}_{\text{score correction}}
+\underbrace{\sigma_t\boldsymbol{z}_t}_{\text{Gaussian perturbation}}.
$$

The two minus signs cancel. The correction that subtracts predicted noise in Eq. (27) therefore points along the estimated score.

<mark>To see why a sampler adds noise while denoising</mark>, consider overdamped Langevin dynamics for a fixed, smooth target density $$p$$. Let $$\tau$$ denote continuous time and let $$\boldsymbol{W}_\tau$$ be standard Brownian motion. One common convention is
$$
\mathrm d\boldsymbol{u}_\tau
=\nabla\log p(\boldsymbol{u}_\tau)\,\mathrm d\tau
+\sqrt{2}\,\mathrm d\boldsymbol{W}_\tau.
$$

Under the usual regularity conditions, $$p$$ is a stationary density of this process. Over a time interval of length $$\eta$$, a Brownian increment has distribution $$\mathcal N(\boldsymbol{0},\eta\boldsymbol{I})$$. Holding the drift fixed over the interval yields the Euler–Maruyama update

$$
\boldsymbol{u}_{k+1}
=\boldsymbol{u}_k
+\underbrace{\eta\,\nabla\log p(\boldsymbol{u}_k)}_{\text{score correction}}
+\underbrace{\sqrt{2\eta}\,\boldsymbol{z}_k}_{\text{Gaussian perturbation}},
\qquad
\boldsymbol{z}_k\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I}).
$$

**Why keep the perturbation?** For $$p=\mathcal N(0,1)$$ the score is $$-u$$. With only the drift, the update $$u_{k+1}=(1-\eta)u_k$$ sends every starting point to zero when $$0<\eta<1$$. Adding fresh noise preserves variation across samples. In continuous time the drift and noise balance exactly at the target distribution. A finite Euler step generally introduces discretization error.

**How does the DDPM update differ?** Langevin dynamics above uses a fixed score field. In Eq. (27), the network estimates the score of a different marginal $$q_t$$ at each step. The factor $$1/\sqrt{\alpha_t}$$ reverses the forward rescaling, and the reverse variance sets the size of the random perturbation. Each reverse step aims to move samples from $$q_t$$ toward $$q_{t-1}$$. See also the discussion of [annealed Langevin dynamics](https://arxiv.org/abs/1907.05600) for sampling across noise levels.

A Gaussian example makes the role of the two noise terms explicit. Suppose $$\boldsymbol{x}_0\sim\mathcal N(\boldsymbol{0},\boldsymbol{I})$$. Since $$a_t^2+b_t^2=1$$, every forward marginal is standard Gaussian and its score is $$-\boldsymbol{x}_t$$. With an exact score and the choice $$\sigma_t^2=\beta_t$$, Eq. (27) for $$t>1$$ reduces to

$$
\begin{aligned}
\boldsymbol{x}_{t-1}
&=\frac{\boldsymbol{x}_t-\beta_t\boldsymbol{x}_t}{\sqrt{\alpha_t}}
+\sqrt{\beta_t}\,\boldsymbol{z}_t\\
&=\sqrt{\alpha_t}\,\boldsymbol{x}_t+\sqrt{\beta_t}\,\boldsymbol{z}_t.
\end{aligned}
$$

The mean update alone would shrink the covariance to $$\alpha_t\boldsymbol{I}$$. Independent noise adds $$\beta_t\boldsymbol{I}$$, restoring the required covariance $$\boldsymbol{I}$$. The predicted noise determines the mean update, while the fresh noise supplies the remaining variability. At $$t=1$$, Algorithm 2 returns the decoder mean for display.

# Appendix B. Discretizing the Gaussian decoder

## B.1. From a continuous draw to an 8-bit pixel

Consider one color channel of a single pixel and fix the noisy image $$\boldsymbol{x}_1$$. Let $$X_0\in\{0,\ldots,255\}$$ be the original integer intensity. Introduce an **auxiliary continuous random variable** $$Y$$ in the same intensity units. The decoder first specifies a Gaussian density for $$Y$$. Rounding to the nearest integer and clipping to the allowed range determine the observed intensity.

$$
\begin{aligned}
Y\mid\boldsymbol{x}_1 &\sim \mathcal N(m_\theta,s^2),\\
X_0 &= Q(Y),\qquad
Q(y)=\min\{255,\max\{0,\lfloor y+1/2\rfloor\}\}.
\end{aligned}
$$

Here $$m_\theta$$ and $$s$$ are the decoder mean and standard deviation expressed on the 8-bit scale. The same network output determines all 256 probabilities. To see how, let $$f_\theta(y\mid\boldsymbol{x}_1)$$ denote the Gaussian density. The probability mass at integer $$k$$ is the total area under that density over all values that map to $$k$$.

$$
\begin{aligned}
p_\theta(X_0=k\mid\boldsymbol{x}_1)
&=\int_{\mathbb R}\mathbf{1}_{\{Q(y)=k\}}\,
 f_\theta(y\mid\boldsymbol{x}_1)\,\mathrm{d}y\\
&=\int_{B_k}f_\theta(y\mid\boldsymbol{x}_1)\,\mathrm{d}y,
\qquad B_k=\{y:Q(y)=k\}.
\end{aligned}
$$

**Example.** Suppose $$m_\theta=128$$ and $$s=1$$. Here are six possible draws and the corresponding pixel values.

| Draw of $$Y$$            | 127.81 | 128.32 | 129.17 | 126.92 | 128.48 | 129.63 |
| ------------------------ | :----: | :----: | :----: | :----: | :----: | :----: |
| Pixel value $$X_0=Q(Y)$$ |  128   |  128   |  129   |  127   |  128   |  130   |

Every draw in $$[127.5,128.5)$$ maps to 128. Although $$P(Y=128\mid\boldsymbol{x}_1)=0$$, the interval has positive probability. With $$\Phi$$ denoting the standard normal cumulative distribution function,

$$
\begin{aligned}
p_\theta(X_0=128\mid\boldsymbol{x}_1)
&=P(127.5\leq Y<128.5\mid\boldsymbol{x}_1)\\
&=\int_{127.5}^{128.5}\mathcal N(y;128,1^2)\,\mathrm{d}y\\
&=\Phi(0.5)-\Phi(-0.5)\\
&\approx 0.382925.
\end{aligned}
$$

If the observed intensity is 128, this coordinate contributes $$-\log(0.382925)\approx 0.9599$$ nats to the reconstruction loss for this example. Clipping sends all draws below $$0.5$$ to 0 and all draws at or above $$254.5$$ to 255. These two tails complete the partition of the real line, so the 256 probabilities sum to one.

## B.2. The same decoder on the DDPM scale

The [original DDPM paper](https://arxiv.org/pdf/2006.11239#page=4) maps each integer $$k$$ to $$x=2k/255-1$$. The spacing between adjacent values is $$2/255$$, so each interior bin extends $$1/255$$ to either side of its center. For instance,

$$
128\ \longmapsto\ \frac{1}{255},
\qquad
[127.5,128.5)\ \longmapsto\
\left[0,\frac{2}{255}\right).
$$

The transformed variable $$Y'=2Y/255-1$$ has mean $$2m_\theta/255-1$$ and standard deviation $$2s/255$$. Transforming both the Gaussian and the interval leaves the probability of observing 128 unchanged.

For coordinate $$i$$ write $$\mu_i=[\boldsymbol{\mu}_\theta(\boldsymbol{x}_1,1)]_i$$ and $$x=[\boldsymbol{x}_0]_i$$ in these normalized units. The bin boundaries in Eq. (13) of the paper are

$$
\begin{aligned}
\delta_-(x)&=
\begin{cases}
-\infty & x=-1,\\
x-1/255 & x>-1,
\end{cases}
&
\delta_+(x)&=
\begin{cases}
x+1/255 & x<1,\\
+\infty & x=1.
\end{cases}
\end{aligned}
$$

The probability of the observed value at coordinate $$i$$ is

$$
\begin{aligned}
p_i
&=\int_{\delta_-(x)}^{\delta_+(x)}
\mathcal N(y;\mu_i,\sigma_1^2)\,\mathrm{d}y\\
&=\Phi\!\left(\frac{\delta_+(x)-\mu_i}{\sigma_1}\right)
-\Phi\!\left(\frac{\delta_-(x)-\mu_i}{\sigma_1}\right).
\end{aligned}
$$

The decoder treats the $$D$$ coordinates as conditionally independent given $$\boldsymbol{x}_1$$. The image likelihood and the exact discrete reconstruction loss are therefore

$$
p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)=\prod_{i=1}^{D}p_i,
\qquad
L_0=-\mathbb E_{q(\boldsymbol{x}_0,\boldsymbol{x}_1)}
\left[\sum_{i=1}^{D}\log p_i\right].
$$

## B.3. Why does the simplified loss still use squared error?

For an interior bin, the midpoint approximation replaces the integral by its width times the density at the center. It is accurate when the density varies little across the bin.

$$
\begin{aligned}
p_i &\approx \frac{2}{255}\,\mathcal N(x;\mu_i,\sigma_1^2),\\
-\log p_i &\approx \frac{(x-\mu_i)^2}{2\sigma_1^2}
+\log\!\left(\frac{255\,\sqrt{2\pi}\,\sigma_1}{2}\right).
\end{aligned}
$$

With fixed $$\sigma_1$$, the second term is constant in $$\theta$$. Ignoring boundary effects and summing over coordinates recovers the continuous Gaussian reconstruction loss derived in Section 4.2. The simplified objective in Section 4.4 then drops the weight on the noise prediction error. Training with that objective requires no Gaussian bin integrals.

The auxiliary variable $$Y$$ explains the discrete likelihood. For image generation, the original DDPM sampler displays the final decoder mean without drawing extra noise, as in Algorithm 2.

## B.4. Python example with a full RGB image

How much probability does the decoder assign to an entire photograph? We will evaluate the reconstruction term for a noisy version of a $$256\times256$$ RGB flower image. Each of the $$D=256\times256\times3=196{,}608$$ channel values contributes one log probability.

**Predict the decoder mean.** To keep the example small, we fit a single $$3\times3$$ linear filter to predict noise from local patches of a different photograph. We use the same filter for all three channels. This is a model for the last reverse step only. A trained DDPM would supply its own prediction $$\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_1,1)$$.

For this demonstration, choose $$\beta_1=0.01$$ so that the noise is visible and set $$\sigma_1=\sqrt{\beta_1}=0.1$$. We use Eq. (25) to compute the mean from the noisy flower image.

$$
\begin{aligned}
\boldsymbol{x}_1
&=\sqrt{1-\beta_1}\,\boldsymbol{x}_0+\sqrt{\beta_1}\,\boldsymbol{\epsilon},\\
\boldsymbol{\mu}_\theta(\boldsymbol{x}_1,1)
&=\frac{\boldsymbol{x}_1-\sqrt{\beta_1}\,\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_1,1)}
{\sqrt{1-\beta_1}}.
\end{aligned}
$$

![A clean flower, its noisy observation, the quantized decoder mean Q(../img/DDPM_Gaussian_Decoder.png), a quantized Gaussian draw Q(Y), the reconstruction cost map and a red-channel probability distribution](../img/DDPM_Gaussian_Decoder.png)

**Fig. 3:** *The example uses two photographs distributed with scikit-learn under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The filter is fitted on [china.jpg](https://www.flickr.com/photos/danielbuechele/6061409035/) from danielbuechele's Flickr photostream. The figure shows [flower.jpg](https://www.flickr.com/photos/vultilion/6056698931/) from Vultilion's Flickr photostream. Both photos were center-cropped, resized and processed with Gaussian noise.*

**Image quantization** produces one 8-bit value per channel, either $$Q(\mu_\theta)$$ from the decoder mean (03) or $$Q(Y)$$ from a Gaussian draw (04).

**Distribution discretization** integrates the Gaussian over each bin to assign probabilities to all 256 values (06). Panel 05 uses these probabilities to score the observed image (01).

**Follow one pixel through the calculation.** In the reference run, the pixel at zero-based row 130 and column 135 has RGB values $$(128,26,15)$$. Its red channel matches the target value in Section B.1, but the Gaussian parameters now come from the image example. In 8-bit units the predicted mean is $$131.8529$$ and the standard deviation is $$12.75$$. Integrating over the same bin gives

$$
\begin{aligned}
p_{\mathrm{red}}
&=\Phi\!\left(\frac{128.5-131.8529}{12.75}\right)
-\Phi\!\left(\frac{127.5-131.8529}{12.75}\right)\\
&\approx 0.029886,\qquad
-\log_2 p_{\mathrm{red}}\approx 5.0644\ \text{bits}.
\end{aligned}
$$

For this channel, panel 03 displays $$Q(131.8529)=132$$ and panel 04 displays $$Q(Y)=155$$. The likelihood uses the observed value, 128.

**Compute the image likelihood.** For the observed image and this particular noise realization, sum the negative log probabilities across all channels and pixels. This gives one sample of the reconstruction term whose expectation is $$L_0$$.

$$
\begin{aligned}
\ell_0(\boldsymbol{x}_0,\boldsymbol{x}_1)
&=-\sum_{i=1}^D\log p_i,\\
\text{Reconstruction bits per dimension}
&=\frac{\ell_0(\boldsymbol{x}_0,\boldsymbol{x}_1)}{D\log 2}.
\end{aligned}
$$

The heatmap averages $$-\log_2 p_i$$ over the three channels at each pixel. Averaging this map over the image gives the reconstruction cost per dimension. The full variational bound also includes the intermediate KL terms and the prior term.

**Run the example.** The following code reproduces the numerical results independently.

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps
from scipy.special import ndtr
from sklearn.datasets import load_sample_image


def load_rgb(name):
    image = Image.fromarray(load_sample_image(name))
    return np.asarray(ImageOps.fit(image, (256, 256), Image.Resampling.LANCZOS))


def patches(x):
    # One 3 x 3 patch per spatial location and color channel.
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    return sliding_window_view(padded, (3, 3), axis=(0, 1)).reshape(-1, 9)


def bin_mass(k, mean, sd):
    """Probability of each observed 8-bit value in normalized DDPM units."""
    x = k / 127.5 - 1.0
    lo = np.where(k == 0, -np.inf, (x - 1 / 255 - mean) / sd)
    hi = np.where(k == 255, np.inf, (x + 1 / 255 - mean) / sd)
    # Reflect right-tail intervals to avoid subtracting two CDFs close to 1.
    return np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))


def quantize(y):
    return np.clip(np.floor(127.5 * (y + 1.0) + 0.5), 0, 255).astype(np.uint8)


def example():
    rng = np.random.default_rng(42)
    beta = 0.01
    a, b = np.sqrt(1 - beta), np.sqrt(beta)

    def add_noise(k):
        eps = rng.standard_normal(k.shape)
        return a * (k / 127.5 - 1.0) + b * eps, eps

    # Fit a single noise-prediction filter on a different photograph.
    train_x1, train_eps = add_noise(load_rgb("china.jpg"))
    w = np.linalg.lstsq(patches(train_x1), train_eps.ravel(), rcond=None)[0]

    # Decode the noisy flower using only x1 and the learned weights.
    k = load_rgb("flower.jpg")
    x1, _ = add_noise(k)
    eps_hat = (patches(x1) @ w).reshape(k.shape)
    mean = (x1 - b * eps_hat) / a
    sd = b

    # Score the observed image. Independently draw a sample for comparison.
    p = bin_mass(k, mean, sd)
    bits = -np.log2(p)
    y = mean + sd * rng.standard_normal(k.shape)
    sample = quantize(y)
    return k, x1, mean, sd, sample, p, bits


def report(k, x1, mean, sd, sample, p, bits):
    i = (130, 135, 0)  # zero-based (row, column, red)
    pmf = bin_mass(np.arange(256), mean[i], sd)
    assert np.isclose(pmf.sum(), 1.0) and np.isclose(pmf[k[i]], p[i])
    print(f"Image shape = {k.shape}, D = {k.size:,}")
    print(f"RGB at (130, 135) = {k[130, 135].tolist()}")
    print(f"Red mean = {127.5 * (mean[i] + 1):.4f}, SD = {127.5 * sd:.2f}")
    print(f"P(red = {k[i]}) = {p[i]:.8f}, cost = {bits[i]:.4f} bits")
    print(f"Sampled red = {sample[i]}")
    print(f"Image reconstruction NLL = {-np.log(p).sum():,.2f} nats")
    print(f"Mean reconstruction cost = {bits.mean():.4f} bits/dim")


result = example()
report(*result)
```

# References

1. Ho, Jonathan, et al. “Denoising Diffusion Probabilistic Models.” Advances in Neural Information Processing Systems, vol. 33, Curran Associates, 2020, pp. 6840–6851.
2. [Implementation Demo](https://github.com/wangyuanhao/wangyuanhao.github.io/tree/master/files/minimal_ddpm_demo.py)