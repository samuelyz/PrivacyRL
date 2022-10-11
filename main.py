import pretty_errors
from environment import *

def main():
    K = init_K_models()
    for m in K:
        print(m.params)

if __name__ == "__main__":
    main()