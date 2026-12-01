#!/usr/bin/env python3
"""Session 22: weather HMM and both Dynamax casino exercises.

Casino sections adapted from probml/dynamax docs/notebooks/hmm/ (MIT).
Install: python -m pip install -r requirements-session22.txt
Run: python src/session22_hidden_markov_models.py [--quick] [--no-show]
"""

# MIT License
# 
# Copyright (c) 2022 Probabilistic machine learning
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# 

import argparse

def weather_example(iterations=12):
    """Unscaled forward-backward and EM for a tiny sequence only."""
    from itertools import product
    import numpy as np

    obs = np.array([0, 1, 1, 0, 1])
    pi = np.array([.6, .4])
    A = np.array([[.7, .3], [.4, .6]])
    B = np.array([[.9, .1], [.2, .8]])
    T = len(obs)

    def expectation(pi, A, B):
        alpha = np.zeros((T, 2))
        beta = np.ones((T, 2))
        alpha[0] = pi * B[:, obs[0]]
        for t in range(1, T):
            alpha[t] = (alpha[t-1] @ A) * B[:, obs[t]]
        for t in range(T-2, -1, -1):
            beta[t] = A @ (B[:, obs[t+1]] * beta[t+1])
        likelihood = alpha[-1].sum()
        gamma = alpha * beta / likelihood
        xi = np.array([
            alpha[t, :, None] * A *
            (B[:, obs[t+1]] * beta[t+1])[None, :] / likelihood
            for t in range(T-1)
        ])
        return likelihood, gamma, xi

    L, gamma, xi = expectation(pi, A, B)
    paths = list(product(range(2), repeat=T))
    def joint(path):
        weight = pi[path[0]] * B[path[0], obs[0]]
        for t in range(1, T):
            weight *= A[path[t-1], path[t]] * B[path[t], obs[t]]
        return weight

    weights = np.array([joint(path) for path in paths])
    assert np.isclose(weights.sum(), L)
    best = paths[int(weights.argmax())]
    print("Most likely weather:", ["Rainy" if x else "Sunny" for x in best])
    print("Path posterior:", weights.max() / L)
    print("Initial likelihood:", L)
    print("Smoothed state probabilities:\n", gamma)
    print("First transition posterior:\n", xi[0])
    print("Expected transition counts:\n", xi.sum(axis=0))
    history = [L]
    for iteration in range(iterations):
        _, gamma, xi = expectation(pi, A, B)
        pi = gamma[0].copy()
        counts = xi.sum(axis=0)
        A = counts / counts.sum(axis=1, keepdims=True)
        B = np.stack([gamma[obs == k].sum(axis=0) for k in range(2)], axis=1)
        B /= B.sum(axis=1, keepdims=True)
        L, _, _ = expectation(pi, A, B)
        assert L >= history[-1] - 1e-12
        history.append(L)
        if iteration == 0:
            print("After one EM step:\npi =", pi, "\nA =", A, "\nB =", B)
    print("Final likelihood:", history[-1])
    return np.array(history), pi, A, B

def run_inference(quick=False):
    """Run the original Dynamax inference exercise."""
    from functools import partial

    import jax.numpy as jnp
    import jax.random as jr
    import matplotlib.pyplot as plt
    from jax import vmap
    from jax.nn import one_hot

    from dynamax.hidden_markov_model import CategoricalHMM

    initial_probs = jnp.array([0.5, 0.5])
    transition_matrix = jnp.array([[0.95, 0.05], 
                                   [0.10, 0.90]])
    emission_probs = jnp.array([[1/6,  1/6,  1/6,  1/6,  1/6,  1/6],    # fair die
                                [1/10, 1/10, 1/10, 1/10, 1/10, 5/10]])  # loaded die

    print(f"A.shape: {transition_matrix.shape}")
    print(f"B.shape: {emission_probs.shape}")

    num_states = 2      # two types of dice (fair and loaded)
    num_emissions = 1   # only one die is rolled at a time
    num_classes = 6     # each die has six faces

    # Construct the HMM
    hmm = CategoricalHMM(num_states, num_emissions, num_classes)

    # Initialize the parameters struct with known values
    params, _ = hmm.initialize(initial_probs=initial_probs,
                               transition_matrix=transition_matrix,
                               emission_probs=emission_probs.reshape(num_states, num_emissions, num_classes))

    print(params)

    try:
        params.initial.probs = jnp.array([0.75, 0.25])
    except Exception as e:
        print("Caught exception:", e)

    num_timesteps = 300
    true_states, emissions = hmm.sample(params, jr.PRNGKey(42), num_timesteps)

    print(f"true_states.shape: {true_states.shape}")
    print(f"emissions.shape: {emissions.shape}")
    print("")
    print("First few states:    ", true_states[:5])
    print("First few emissions: ", emissions[:5, 0])

    # To sample multiple sequences, just use vmap
    num_batches = 5

    batch_states, batch_emissions = \
        vmap(partial(hmm.sample, params, num_timesteps=num_timesteps))(
            jr.split(jr.PRNGKey(0), num_batches))

    print(f"batch_states.shape: {batch_states.shape}")
    print(f"batch_emissions.shape: {batch_emissions.shape}")

    def plot_sequence(states, emissions):
        plt.imshow(one_hot(emissions[:, 0], 6).T, 
                   aspect="auto", interpolation="none", cmap="Greys")
        plt.imshow(states[None, :], extent=(0, num_timesteps, num_classes-.5, -.5), 
                   interpolation="none", aspect="auto", cmap="Greys", alpha=0.25)
        plt.xlabel("time")
        plt.ylabel("emission")
        plt.yticks(jnp.arange(6), jnp.arange(6) + 1)    # b/c python is zero indexed!
        plt.title("sampled sequence (white=fair, gray=loaded)")

    plt.figure()
    plot_sequence(batch_states[0], batch_emissions[0])

    # count fraction of times we see 6 in each state
    # remember that python is zero-indexed, so we have to add one!
    p0 = jnp.mean(emissions[true_states==0] + 1 == 6)   # fair
    p1 = jnp.mean(emissions[true_states==1] + 1 == 6)   # loaded
    print("empirical frequencies: ", jnp.array([p0, p1]))
    print("expected frequencies:  ", emission_probs[:, -1])

    posterior = hmm.filter(params, emissions)
    print(f"marginal log likelihood: {posterior.marginal_loglik: .2f}")
    print(f"posterior.filtered_probs.shape: {posterior.filtered_probs.shape}")

    def plot_posterior_probs(probs, states, title=""):
        plt.imshow(states[None, :], extent=(0, num_timesteps, 0, 1), 
                   interpolation="none", aspect="auto", cmap="Greys", alpha=0.25)
        plt.plot(probs[:, 1])   # probability of the loaded state (z=1)
        plt.xlabel("time")
        plt.ylabel("p(loaded)")
        plt.ylim(0, 1)
        plt.title(title)

    plt.figure()
    plot_posterior_probs(posterior.filtered_probs, true_states,
                         title="Filtering Distribution")

    posterior = hmm.smoother(params, emissions)
    print(f"posterior.smoothed_probs.shape: {posterior.smoothed_probs.shape}")

    plt.figure()
    plot_posterior_probs(posterior.smoothed_probs, true_states,
                         title="Smoothing Distribution")

    def plot_map_sequence(most_likely_states, states):
        plt.imshow(states[None, :], extent=(0, num_timesteps, -0.05, 1.05), 
                   interpolation="none", aspect="auto", cmap="Greys", alpha=0.25)
        plt.plot(most_likely_states)
        plt.xlabel("time")
        plt.ylabel("MAP state")
        plt.ylim(-0.05, 1.05)
        plt.yticks([0, 1])
        plt.title("Viterbi estimate")

    most_likely_states = hmm.most_likely_states(params, emissions)
    plt.figure()
    plot_map_sequence(most_likely_states, true_states)


def run_learning(quick=False):
    """Run the original Dynamax learning exercise."""
    from functools import partial

    import jax.numpy as jnp
    import jax.random as jr
    import matplotlib.pyplot as plt
    import optax
    from jax import vmap

    from dynamax.hidden_markov_model import CategoricalHMM

    num_states = 2      # two types of dice (fair and loaded)
    num_emissions = 1   # only one die is rolled at a time
    num_classes = 6     # each die has six faces

    initial_probs = jnp.array([0.5, 0.5])
    transition_matrix = jnp.array([[0.95, 0.05], 
                                   [0.10, 0.90]])
    emission_probs = jnp.array([[1/6,  1/6,  1/6,  1/6,  1/6,  1/6],    # fair die
                                [1/10, 1/10, 1/10, 1/10, 1/10, 5/10]])  # loaded die


    # Construct the HMM
    hmm = CategoricalHMM(num_states, num_emissions, num_classes)

    # Initialize the parameters struct with known values
    params, _ = hmm.initialize(initial_probs=initial_probs,
                               transition_matrix=transition_matrix,
                               emission_probs=emission_probs.reshape(num_states, num_emissions, num_classes))

    num_batches = 5
    num_timesteps = 100 if quick else 5000
    hmm = CategoricalHMM(num_states, num_emissions, num_classes)

    batch_states, batch_emissions = \
        vmap(partial(hmm.sample, params, num_timesteps=num_timesteps))(
            jr.split(jr.PRNGKey(42), num_batches))

    print(f"batch_states.shape:    {batch_states.shape}") 
    print(f"batch_emissions.shape: {batch_emissions.shape}") 

    def print_params(params):
        jnp.set_printoptions(formatter={'float': lambda x: "{0:0.3f}".format(x)})
        print("initial probs:")
        print(params.initial.probs)
        print("transition matrix:")
        print(params.transitions.transition_matrix)
        print("emission probs:")
        print(params.emissions.probs[:, 0, :]) # since num_emissions = 1
        
    print_params(params)

    hmm = CategoricalHMM(num_states, num_emissions, num_classes,
                         transition_matrix_stickiness=10.0)

    key = jr.PRNGKey(0)
    init_params, props = hmm.initialize(key)

    print("Randomly initialized parameters")
    print_params(init_params)

    fbgd_key = jr.PRNGKey(0)
    fbgd_params, fbgd_losses = hmm.fit_sgd(init_params, 
                                           props, 
                                           batch_emissions, 
                                           optimizer=optax.sgd(learning_rate=0.025, momentum=0.95),
                                           batch_size=num_batches, 
                                           num_epochs=3 if quick else 500, 
                                           key=fbgd_key)

    sgd_key = jr.PRNGKey(0)
    sgd_params, sgd_losses = hmm.fit_sgd(init_params, 
                                         props, 
                                         batch_emissions, 
                                         optimizer=optax.sgd(learning_rate=0.025, momentum=0.95),
                                         batch_size=2, 
                                         num_epochs=3 if quick else 500, 
                                         key=sgd_key)

    adam_key = jr.PRNGKey(0)
    adam_learning_rates = [0.001, 0.01, 0.1, 0.25, 0.5]
    adam_results = dict()
    for lr in adam_learning_rates:
        print(f"Training with Adam, learning rate = {lr}")
        this_key, adam_key = jr.split(adam_key)
        these_params, these_losses = hmm.fit_sgd(init_params, 
                                                 props, 
                                                 batch_emissions, 
                                                 optimizer=optax.adam(learning_rate=lr),
                                                 batch_size=2, 
                                                 num_epochs=3 if quick else 500, 
                                                 key=this_key)
        
        adam_results[lr] = (these_params, these_losses)

    key = jr.PRNGKey(0)
    em_params, log_probs = hmm.fit_em(init_params, 
                                      props, 
                                      batch_emissions, 
                                      num_iters=3 if quick else 500)

    # Compute the "losses" from EM 
    em_losses = -log_probs / batch_emissions.size 

    # Compute the loss if you used the parameters that generated the data
    true_loss = vmap(partial(hmm.marginal_log_prob, params))(batch_emissions).sum()
    true_loss += hmm.log_prior(params)
    true_loss = -true_loss / batch_emissions.size

    # Plot the learning curves
    plt.figure()
    plt.plot(fbgd_losses, label="full batch GD")
    plt.plot(sgd_losses, label="SGD (m.b. size=2)")
    for lr, (_, adam_losses) in adam_results.items():
        plt.plot(adam_losses, label=f"Adam (m.b. size=2, lr={lr})")
    # plt.plot(adam_losses, label="Adam (mini-batch size = 2)")
    plt.plot(em_losses, label="EM", color='k')
    plt.axhline(true_loss, color='k', linestyle=':', label="True Params")
    plt.legend()
    plt.xlim(-1, 3 if quick else 500)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    _ = plt.title("Learning Curve Comparison")

    print("True Parameters:")
    print_params(params)
    print("")
    print("EM Estimated Parameters:")
    print_params(em_params)
    print("")
    print("Adam (lr=0.1) Estimated Parameters:")
    print_params(adam_results[0.1][0])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Shorten learning exercise to three iterations/epochs; not a convergence test.")
    parser.add_argument("--no-show", action="store_true", help="Use a noninteractive plotting backend.")
    parser.add_argument("--section", choices=["all", "weather", "inference", "learning"], default="all")
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if args.section in ("all", "weather"):
        history, _, _, _ = weather_example()
        plt.figure()
        plt.plot(range(len(history)), history, marker="o")
        plt.xlabel("EM iteration")
        plt.ylabel("Sequence likelihood")
        plt.title("Weather example: Baum–Welch")
    if args.section in ("all", "inference"):
        run_inference(quick=args.quick)
    if args.section in ("all", "learning"):
        run_learning(quick=args.quick)
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
