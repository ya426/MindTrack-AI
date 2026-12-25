from model import generate_training_data, BayesianNetworkSimulator, simulate_student_trajectory

data = generate_training_data(n=5000, seed=42)
bn = BayesianNetworkSimulator(data)

evidence = {
    "AcademicStress": "High",
    "SleepQuality": "Poor",
    "Anxiety": "High",
    "PhysicalActivity": "Low",
    "SocialInteraction": "Low",
    "Workload": "High",
}

posterior = bn.posterior_risk(evidence)
print("Bayesian Network posterior:")
for k, v in posterior.items():
    print(f"  {k:9s}: {v*100:.2f}%")

hmm_df, weekly_evidence, observations, weekly_posteriors = simulate_student_trajectory(
    bn, evidence, weeks=8, seed=7
)

print("\nHMM weekly state probabilities:")
print(hmm_df.round(3))
