import pretty_errors
import pickle
import time

from environment import *
from agent import *
from util import *
from multiprocessing import Queue

def expert_init():
    K = init_K_models(num_models=5)

    e = MDPExpert(K[0], len(K[0].actions))
    q = Queue()
    e.compute(q)

    M = q.get()


def agent_init(models):
    experts = [MDPExpert(x, len(x.actions)) for x in models]
    agent = HedgeMDP(experts, eps=2, delta=0.01, T=200)

    start = time.time()
    agent.train_experts()

    t = time.time() - start

    print(f"{N} models: {t}")

    agent.save()


def true_model_test():
    N = 10
    models = init_K_models(num_models=N)
    true_model = models[-1]
    # agent_init(models)
    with open('experts_10.pkl', 'rb') as f:
        experts = pickle.load(f)

    for i in range(len(experts)):
        Qt = experts[i].Qt
        states = list(Qt.keys())

        if np.allclose(experts[i].model.params,true_model.params):
            print(true_model.id, experts[i].model.id)


if __name__ == "__main__":
    agent, best_expert = init_agent(N=10, eps=2, delta=0.01, T=200)
    for i in agent.experts:
        print(i.model.params)

    print(best_expert.model.params)