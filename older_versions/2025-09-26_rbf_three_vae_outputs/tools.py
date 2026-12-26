import copy
import time

class mem_state():
    def __init__(self, **args):
        self.__dict__ = args
    
    def vars(self):
        return self.__dict__
    
    def vals(self):
        return self.__dict__.copy()

    def merge(self, **args):
        c = self.__dict__.copy()
        c.update(args)
        return mem_state(**c)

    def update(self, **args) -> None:
        self.__dict__.update(args)

    def copy(self):
        return copy.copy(self)
    
    def __iter__(self):
        return self.__dict__.__iter__()

    def keys(self):
        return self.__dict__.__iter__()

    def __getitem__(self, __name: str):
        return self.__dict__[__name]

    def __setitem__(self, __name: str, __value) -> None:
        self.__dict__[__name] = __value

    # def __delattr__(self, __name: str) -> None:
    #     del self.__dict__[__name]
    
    # def __delitem__(self, __name: str) -> None:
    #     del self.__dict__[__name]


class mem_stack(mem_state):
    def __init__(self, stack):
        keys = stack[0].keys()
        self.__dict__ = {k:[m[k] for m in stack] for k in keys}

import time
from collections import deque

class timekeeper():
    def __init__(self, save_path="", save_every=10000, transpose=True, max_len=100000, window=1, locked=False) -> None:
        self.last_time = time.time()
        self.T = {}
        self.hist = {}
        self.step = 0
        self.transpose = transpose
        self.save_every = save_every
        self.max_len = max_len
        self.window = window
        self.locked = locked
        self.save_path = f"time_keeper_{save_path}.csv"

    def update(self, gate:str) -> float:
        if self.locked:
            return
        new_time = time.time()
        t = new_time - self.last_time

        gate = gate.replace(",", "")

        if gate in self.T:
            self.T[gate].append(t)
            self.hist[gate].append(sum(self.T[gate])/len(self.T[gate]))
        else:
            self.T[gate] = deque([t], maxlen=self.window)
            self.hist[gate] = [t]

        self.step+=1

        self.hist[gate] = self.hist[gate][-self.max_len:]

        if self.step % self.save_every == 0:
            s = ""

            if self.transpose:
                s += ",".join([str(gate)+":" for gate in self.hist]) + "\n"
                for i in range(max([len(self.hist[gate]) for gate in self.hist])):
                    s += ",".join([str(self.hist[gate][i]) if i < len(self.hist[gate]) else "" for gate in self.hist]) + "\n"

            else:
                for gate in self.hist:
                    s += ",".join([str(gate)+":"] + list(map(str, self.hist[gate]))) + "\n"

            f = open(self.save_path, "w+")
            f.write(s)
            f.close()

        self.last_time = time.time()

        return self.hist[gate][-1]