import pretty_errors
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


def agent_init():
    N = 10
    models = init_K_models(num_models=N)
    experts = [MDPExpert(x, len(x.actions)) for x in models]
    agent = HedgeMDP(experts, 2, 0.01, 200)

    start = time.time()
    agent.train_experts()

    t = time.time() - start

    # for M in agent.experts:
    #     print(M)
    #     print(len(M.Qt))

    print(f"{N} models: {t}")


if __name__ == "__main__":
    agent_init()