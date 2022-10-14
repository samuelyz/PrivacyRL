from agent import init_agent

if __name__ == "__main__":
    K = 1; eps = 2; delta = 0.01; N = 1000; t_limit = 120
    hedge_agent, best_expert = init_agent(K, eps, delta, N, train=False, t_limit=t_limit)

    for expert in hedge_agent.experts:
        print(f"{expert.id}: {len(expert.MC_table)}, {len(expert.Qt)}")

