"""Left-to-right GMM-HMM with diagonal covariance and log-domain inference."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


VARIANCE_FLOOR = 0.02
PROBABILITY_FLOOR = 1e-8
LOG_TWO_PI = np.log(2 * np.pi)


@dataclass
class WordModels:
    labels: list[str]
    mean: np.ndarray
    scale: np.ndarray
    self_probability: np.ndarray
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    histories: list[list[float]]


def padded_sequences(sequences):
    lengths = np.array([len(sequence) for sequence in sequences])
    frames = np.zeros((len(sequences), lengths.max(), sequences[0].shape[1]))
    for index, sequence in enumerate(sequences):
        frames[index, :len(sequence)] = sequence
    return frames, lengths


def gaussian_log_probabilities(frames, weights, means, variances):
    # Evaluate the diagonal Mahalanobis quadratic using matrix multiplication.
    precision = (1 / variances).reshape(-1, frames.shape[-1])
    means_flat = means.reshape(precision.shape)
    linear = means_flat * precision
    constant = (
        (means_flat * linear).sum(axis=-1)
        + np.log(variances).reshape(precision.shape).sum(axis=-1)
        + frames.shape[-1] * LOG_TWO_PI
    )
    quadratic = (frames**2) @ precision.T - 2 * (frames @ linear.T) + constant
    return -0.5 * quadratic.reshape(*frames.shape[:-1], *weights.shape) + np.log(weights)


def transition_logs(self_probability):
    with np.errstate(divide="ignore"):
        return np.log(self_probability), np.log1p(-self_probability[..., :-1])


def forward(emissions, lengths, log_self, log_next, retain=False):
    # Emissions have shape (utterance, frame, [...model], state).
    current = np.full_like(emissions[:, 0], -np.inf)
    current[..., 0] = emissions[:, 0, ..., 0]
    history = np.empty_like(emissions) if retain else None
    if retain:
        history[:, 0] = current
    active_shape = (len(lengths),) + (1,) * (current.ndim - 1)
    for time in range(1, emissions.shape[1]):
        updated = current + log_self
        updated[..., 1:] = np.logaddexp(updated[..., 1:], current[..., :-1] + log_next)
        updated += emissions[:, time]
        current = np.where((lengths > time).reshape(active_shape), updated, current)
        if retain:
            history[:, time] = current
    return logsumexp(current, axis=-1), history


def backward(emissions, lengths, log_self, log_next):
    beta = np.zeros_like(emissions)
    for time in range(emissions.shape[1] - 2, -1, -1):
        continuation = beta[:, time + 1] + emissions[:, time + 1]
        beta[:, time] = continuation + log_self
        beta[:, time, :-1] = np.logaddexp(
            beta[:, time, :-1], continuation[:, 1:] + log_next,
        )
        beta[lengths <= time + 1, time] = 0.0
    return beta


def initialize_emissions(sequences, states, mixes, seed, variance_floor):
    sections = [np.array_split(sequence, states) for sequence in sequences]
    initial = []
    for state in range(states):
        observations = np.concatenate([parts[state] for parts in sections])
        if len(observations) < mixes:
            raise ValueError("Không đủ khung để khởi tạo hỗn hợp Gaussian")
        if mixes == 1:
            initial.append((np.ones(1), observations.mean(axis=0)[None, :],
                            np.maximum(observations.var(axis=0), variance_floor)[None, :]))
        else:
            gmm = GaussianMixture(n_components=mixes, covariance_type="diag",
                                  reg_covar=variance_floor, max_iter=100,
                                  random_state=seed).fit(observations)
            initial.append((gmm.weights_, gmm.means_, gmm.covariances_))
    return tuple(map(np.stack, zip(*initial)))


def fit_word(sequences, states, mixes, iterations, seed, variance_floor):
    weights, means, variances = initialize_emissions(sequences, states, mixes, seed, variance_floor)
    self_probability = np.full(states, 0.8)
    self_probability[-1] = 1.0
    frames, lengths = padded_sequences(sequences)
    active = np.arange(frames.shape[1])[None, :] < lengths[:, None]
    active_frames = frames[active]
    histories = []
    for iteration in range(iterations + 1):
        components = gaussian_log_probabilities(frames, weights, means, variances)
        emissions = logsumexp(components, axis=-1)
        log_self, log_next = transition_logs(self_probability)
        scores, alpha = forward(emissions, lengths, log_self, log_next, retain=True)
        histories.append(float(scores.sum()))
        if not np.isfinite(histories[-1]):
            raise ValueError("Log-likelihood không hữu hạn")
        if iteration == iterations or (iteration and abs(histories[-1] - histories[-2]) < 0.1):
            break
        beta = backward(emissions, lengths, log_self, log_next)
        state_log_posterior = alpha + beta - scores[:, None, None]
        component_log_posterior = components - emissions[..., None]
        responsibility = np.exp(
            state_log_posterior[active, :, None] + component_log_posterior[active],
        ).reshape(len(active_frames), -1)
        counts = responsibility.sum(axis=0).reshape(states, mixes)
        valid = counts > PROBABILITY_FLOOR
        denominator = np.maximum(counts, PROBABILITY_FLOOR)[..., None]
        first = (responsibility.T @ active_frames).reshape(means.shape) / denominator
        second = (responsibility.T @ (active_frames**2)).reshape(means.shape) / denominator
        means = np.where(valid[..., None], first, means)
        variances = np.where(valid[..., None], np.maximum(second - first**2, variance_floor), variances)
        weights = np.maximum(counts, PROBABILITY_FLOOR)
        weights /= weights.sum(axis=1, keepdims=True)

        # Expected counts of the only allowed transitions at each state.
        previous = alpha[:, :-1][active[:, 1:]]
        following = (beta[:, 1:] + emissions[:, 1:] - scores[:, None, None])[active[:, 1:]]
        stay = np.exp(previous[:, :-1] + log_self[:-1] + following[:, :-1]).sum(axis=0)
        advance = np.exp(previous[:, :-1] + log_next + following[:, 1:]).sum(axis=0)
        self_probability[:-1] = np.clip(
            (stay + PROBABILITY_FLOOR) / (stay + advance + 2 * PROBABILITY_FLOOR),
            PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR,
        )
    return self_probability, weights, means, variances, histories


def train_models(sequences, labels, states, mixes, iterations, seed, variance_floor=VARIANCE_FLOOR):
    frames = np.concatenate(sequences)
    mean = frames.mean(axis=0)
    scale = np.maximum(frames.std(axis=0), 1e-6)
    model_labels, fitted = [], []
    sorted_items = sorted(zip(labels, sequences), key=lambda item: item[0])
    for code, group in groupby(sorted_items, key=lambda item: item[0]):
        word_sequences = [(sequence - mean) / scale for _, sequence in group]
        fitted.append(fit_word(word_sequences, states, mixes, iterations, seed, variance_floor))
        model_labels.append(code)
    self_probability, weights, means, variances, histories = zip(*fitted)
    return WordModels(model_labels, mean, scale, np.stack(self_probability),
                      np.stack(weights), np.stack(means), np.stack(variances), list(histories))


def score_models(bank, sequences, batch_size=16):
    log_self, log_next = transition_logs(bank.self_probability)
    batches = []
    for start in range(0, len(sequences), batch_size):
        batch = [(frames - bank.mean) / bank.scale for frames in sequences[start:start + batch_size]]
        frames, lengths = padded_sequences(batch)
        components = gaussian_log_probabilities(frames, bank.weights, bank.means, bank.variances)
        scores, _ = forward(logsumexp(components, axis=-1), lengths, log_self, log_next)
        if not np.isfinite(scores).all():
            raise ValueError("Kết quả Forward không hữu hạn")
        batches.append(scores)
    return np.concatenate(batches, axis=0)


def predict(bank, sequences, batch_size=16):
    if not sequences:
        return []
    scores = score_models(bank, sequences, batch_size)
    return [(bank.labels[index], float(row[index])) for index, row in
            zip(np.argmax(scores, axis=1), scores)]


def decode(bank, code, frames):
    model = bank.labels.index(code)
    observations = (frames - bank.mean) / bank.scale
    components = gaussian_log_probabilities(
        observations, bank.weights[model], bank.means[model], bank.variances[model],
    )
    emissions = logsumexp(components, axis=-1)
    log_self, log_next = transition_logs(bank.self_probability[model])
    values = np.full(emissions.shape[1], -np.inf)
    values[0] = emissions[0, 0]
    came_from_previous = np.zeros_like(emissions, dtype=bool)
    for time in range(1, len(emissions)):
        stay = values + log_self
        advance = values[:-1] + log_next
        came_from_previous[time, 1:] = advance > stay[1:]
        stay[1:] = np.maximum(stay[1:], advance)
        values = emissions[time] + stay
    path = np.empty(len(emissions), dtype=int)
    path[-1] = values.argmax()
    for time in range(len(path) - 1, 0, -1):
        path[time - 1] = path[time] - int(came_from_previous[time, path[time]])
    return path


def save_models(path, bank):
    np.savez_compressed(
        path, labels=np.array(bank.labels), mean=bank.mean, scale=bank.scale,
        self_probability=bank.self_probability, weights=bank.weights,
        means=bank.means, variances=bank.variances,
    )


def load_models(path):
    with np.load(path, allow_pickle=False) as data:
        return WordModels(data["labels"].tolist(), data["mean"], data["scale"],
                          data["self_probability"], data["weights"], data["means"],
                          data["variances"], [])
