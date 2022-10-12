import pretty_errors
import pickle
import pandas as pd
from environment import *


# def run(agent, env):



def main():
    K = init_K_models()
    for m in K:
        print(m.params)

if __name__ == "__main__":
    main()