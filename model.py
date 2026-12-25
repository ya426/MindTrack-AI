import numpy as np
import pandas as pd

STATES = ["Low", "Moderate", "High"]

DOMAINS = {
    "AcademicStress": ["Low", "Medium", "High"],
    "SleepQuality": ["Poor", "Average", "Good"],
    "Anxiety": ["Low", "Medium", "High"],
    "PhysicalActivity": ["Low", "Medium", "High"],
    "SocialInteraction": ["Low", "Medium", "High"],
    "Workload": ["Low", "Medium", "High"],
}

# Bayesian-network structure:
# Workload -> AcademicStress -> Anxiety -> DepressionRisk
#                      |            |
#                      v            v
#                 SleepQuality -> DepressionRisk
# PhysicalActivity -> SleepQuality
# PhysicalActivity -> DepressionRisk
# SocialInteraction -> Anxiety
BN_EDGES = [
    ("Workload", "AcademicStress"),
    ("AcademicStress", "Anxiety"),
    ("AcademicStress", "SleepQuality"),
    ("SocialInteraction", "Anxiety"),
    ("PhysicalActivity", "SleepQuality"),
    ("PhysicalActivity", "DepressionRisk"),
    ("Workload", "SleepQuality"),
    ("SleepQuality", "DepressionRisk"),
    ("Anxiety", "DepressionRisk"),
]

PARENTS = {
    "Workload": [],
    "AcademicStress": ["Workload"],
    "SocialInteraction": [],
    "PhysicalActivity": [],
    "Anxiety": ["AcademicStress", "SocialInteraction"],
    "SleepQuality": ["AcademicStress", "PhysicalActivity", "Workload"],
    "DepressionRisk": ["SleepQuality", "Anxiety", "PhysicalActivity"],
}

ALL_VALUES = {**DOMAINS, "DepressionRisk": STATES}


def weighted_choice(rng, labels, probs):
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return labels[rng.choice(len(labels), p=probs)]


def risk_prob_from_features(row):
    """Synthetic data-generating mechanism used only for simulation."""
    score = 0.0
    score += {"Low": 0.00, "Medium": 0.20, "High": 0.45}[row["AcademicStress"]]
    score += {"Poor": 0.45, "Average": 0.18, "Good": 0.00}[row["SleepQuality"]]
    score += {"Low": 0.00, "Medium": 0.20, "High": 0.42}[row["Anxiety"]]
    score += {"Low": 0.28, "Medium": 0.10, "High": 0.00}[row["PhysicalActivity"]]
    score += {"Low": 0.18, "Medium": 0.08, "High": 0.00}[row["SocialInteraction"]]
    score += {"Low": 0.00, "Medium": 0.10, "High": 0.22}[row["Workload"]]
    # Keep the probability in a sensible range.
    return float(np.clip(0.05 + score, 0.02, 0.92))


def generate_training_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n):
        workload = weighted_choice(rng, ["Low", "Medium", "High"], [0.35, 0.45, 0.20])

        if workload == "Low":
            academic = weighted_choice(rng, ["Low", "Medium", "High"], [0.60, 0.32, 0.08])
        elif workload == "Medium":
            academic = weighted_choice(rng, ["Low", "Medium", "High"], [0.18, 0.58, 0.24])
        else:
            academic = weighted_choice(rng, ["Low", "Medium", "High"], [0.06, 0.34, 0.60])

        social = weighted_choice(rng, ["Low", "Medium", "High"], [0.18, 0.52, 0.30])
        activity = weighted_choice(rng, ["Low", "Medium", "High"], [0.25, 0.50, 0.25])

        # Anxiety depends on academic stress and social interaction.
        anxiety_score = (
            {"Low": 0, "Medium": 1, "High": 2}[academic]
            + {"Low": 1, "Medium": 0, "High": -1}[social]
        )
        if anxiety_score <= 0:
            anxiety = weighted_choice(rng, ["Low", "Medium", "High"], [0.72, 0.25, 0.03])
        elif anxiety_score == 1:
            anxiety = weighted_choice(rng, ["Low", "Medium", "High"], [0.20, 0.62, 0.18])
        else:
            anxiety = weighted_choice(rng, ["Low", "Medium", "High"], [0.05, 0.35, 0.60])

        # Sleep depends on stress, workload and activity.
        sleep_bad = (
            {"Low": 0.0, "Medium": 0.18, "High": 0.38}[academic]
            + {"Low": 0.22, "Medium": 0.08, "High": 0.0}[activity]
            + {"Low": 0.0, "Medium": 0.08, "High": 0.18}[workload]
        )
        poor_p = np.clip(0.12 + sleep_bad, 0.08, 0.78)
        good_p = np.clip(0.58 - sleep_bad * 0.45, 0.12, 0.70)
        avg_p = max(0.05, 1 - poor_p - good_p)
        sleep = weighted_choice(rng, ["Poor", "Average", "Good"], [poor_p, avg_p, good_p])

        row = {
            "Workload": workload,
            "AcademicStress": academic,
            "SocialInteraction": social,
            "PhysicalActivity": activity,
            "Anxiety": anxiety,
            "SleepQuality": sleep,
        }
        p_high = risk_prob_from_features(row)

        # Convert the latent risk score into 3 ordered classes.
        # Small random noise creates overlap while preserving the intended
        # relationship between the evidence and the target class.
        latent = np.clip(p_high + rng.normal(0, 0.08), 0.0, 1.0)
        if latent >= 0.62:
            risk = "High"
        elif latent >= 0.35:
            risk = "Moderate"
        else:
            risk = "Low"

        row["DepressionRisk"] = risk
        rows.append(row)

    return pd.DataFrame(rows)


class BayesianNetworkSimulator:
    """Discrete Bayesian Network using maximum-likelihood CPTs + exact enumeration."""

    def __init__(self, data):
        self.data = data.copy()
        self.cpt = {}
        self._fit()

    def _fit(self):
        # For every node, estimate P(node | parents) by frequency with Laplace smoothing.
        for node in ALL_VALUES:
            parents = PARENTS[node]
            table = {}

            if not parents:
                counts = self.data[node].value_counts()
                total = len(self.data)
                probs = {}
                k = len(ALL_VALUES[node])
                for value in ALL_VALUES[node]:
                    probs[value] = (counts.get(value, 0) + 1) / (total + k)
                table[()] = probs
            else:
                grouped = self.data.groupby(parents + [node], dropna=False).size()
                parent_counts = self.data.groupby(parents, dropna=False).size()
                k = len(ALL_VALUES[node])

                for parent_values in self._parent_combinations(parents):
                    if not isinstance(parent_values, tuple):
                        parent_values = (parent_values,)
                    denom = parent_counts.get(parent_values, 0)
                    probs = {}
                    for value in ALL_VALUES[node]:
                        key = tuple(parent_values) + (value,)
                        count = grouped.get(key, 0)
                        probs[value] = (count + 1) / (denom + k)
                    table[parent_values] = probs

            self.cpt[node] = table

    def _parent_combinations(self, parents):
        import itertools
        return list(itertools.product(*[ALL_VALUES[p] for p in parents]))

    def p_node(self, node, value, assignment):
        parents = PARENTS[node]
        key = tuple(assignment[p] for p in parents)
        return self.cpt[node][key][value]

    def joint_probability(self, assignment):
        p = 1.0
        # Topological order for this network.
        order = [
            "Workload", "SocialInteraction", "PhysicalActivity",
            "AcademicStress", "Anxiety", "SleepQuality", "DepressionRisk"
        ]
        for node in order:
            p *= self.p_node(node, assignment[node], assignment)
        return p

    def posterior_risk(self, evidence):
        """Exact enumeration for P(DepressionRisk | evidence)."""
        import itertools
        query_node = "DepressionRisk"
        result = {s: 0.0 for s in STATES}

        hidden_nodes = [n for n in ALL_VALUES if n not in evidence and n != query_node]
        hidden_domains = [ALL_VALUES[n] for n in hidden_nodes]

        for q in STATES:
            total = 0.0
            for hidden_values in itertools.product(*hidden_domains):
                assignment = dict(evidence)
                assignment[query_node] = q
                assignment.update(dict(zip(hidden_nodes, hidden_values)))
                total += self.joint_probability(assignment)
            result[q] = total

        normalizer = sum(result.values())
        if normalizer == 0:
            return {s: 1 / len(STATES) for s in STATES}
        return {s: result[s] / normalizer for s in STATES}

    def feature_risk_score(self, evidence):
        posterior = self.posterior_risk(evidence)
        return posterior["Low"] * 0 + posterior["Moderate"] * 1 + posterior["High"] * 2


def build_hmm():
    """Educational 3-state discrete HMM.

    Hidden state = underlying risk state.
    Observation = risk-evidence level derived from the BN posterior:
        0 = low, 1 = moderate, 2 = high.
    """
    transition = np.array([
        [0.78, 0.18, 0.04],
        [0.14, 0.68, 0.18],
        [0.04, 0.18, 0.78],
    ])

    emission = np.array([
        [0.78, 0.18, 0.04],  # Low hidden state
        [0.18, 0.64, 0.18],  # Moderate hidden state
        [0.04, 0.18, 0.78],  # High hidden state
    ])

    initial = np.array([0.65, 0.25, 0.10])
    return initial, transition, emission


def observation_from_posterior(posterior):
    expected = posterior["Moderate"] + 2 * posterior["High"]
    if expected < 0.75:
        return 0
    if expected < 1.40:
        return 1
    return 2


def hmm_forward(observations, initial, transition, emission):
    """Forward algorithm. Returns normalized P(hidden_state_t | observations_1:t)."""
    alpha = initial * emission[:, observations[0]]
    alpha = alpha / alpha.sum()
    history = [alpha.copy()]

    for obs in observations[1:]:
        alpha = (alpha @ transition) * emission[:, obs]
        alpha = alpha / alpha.sum()
        history.append(alpha.copy())

    return np.array(history)


def simulate_student_trajectory(bn, base_evidence, weeks=8, seed=7):
    """Generate an evidence-driven 8-week HMM simulation.

    The selected student evidence is used to calculate the Bayesian posterior.
    That posterior becomes the HMM's initial hidden-state distribution, so
    changing the evidence also changes the HMM trajectory.
    """
    # The seed is kept for API compatibility with earlier notebook versions.
    _ = seed

    _, transition, emission = build_hmm()

    # Start the HMM from the current Bayesian posterior.
    base_posterior = bn.posterior_risk(base_evidence)
    initial = np.array(
        [base_posterior[state] for state in STATES],
        dtype=float
    )
    initial = initial / initial.sum()

    # Controlled weekly scenario around the student's currently selected
    # evidence. Week 1 is exactly the selected evidence.
    patterns = [0, 0, 1, 1, 2, 2, 1, 0]

    order = {
        "AcademicStress": ["Low", "Medium", "High"],
        "SleepQuality": ["Good", "Average", "Poor"],
        "Anxiety": ["Low", "Medium", "High"],
        "PhysicalActivity": ["High", "Medium", "Low"],
        "SocialInteraction": ["High", "Medium", "Low"],
        "Workload": ["Low", "Medium", "High"],
    }

    posteriors = []
    observations = []
    evidence_rows = []

    for w in range(weeks):
        shift = patterns[w % len(patterns)]
        e = dict(base_evidence)

        if shift == 1:
            # Gradually increase stress-related factors by one level.
            for feature in ["AcademicStress", "SleepQuality", "Anxiety"]:
                current = e[feature]
                e[feature] = order[feature][
                    min(2, order[feature].index(current) + 1)
                ]

        elif shift == 2:
            # Peak-stress scenario.
            e["AcademicStress"] = "High"
            e["SleepQuality"] = "Poor"
            e["Anxiety"] = "High"
            e["PhysicalActivity"] = "Low"

        posterior = bn.posterior_risk(e)
        obs = observation_from_posterior(posterior)

        posteriors.append(posterior)
        observations.append(obs)
        evidence_rows.append(e)

    states = hmm_forward(observations, initial, transition, emission)

    hmm_df = pd.DataFrame(
        states,
        columns=STATES,
        index=[f"Week {i+1}" for i in range(weeks)]
    )

    return hmm_df, pd.DataFrame(evidence_rows), observations, posteriors

def save_synthetic_dataset(path="synthetic_student_mental_health.csv"):
    df = generate_training_data()
    df.to_csv(path, index=False)
    return df
