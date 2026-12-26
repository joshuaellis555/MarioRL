import time

class timekeeper():
    def __init__(self, save_path="", save_every=10000, transpose=False) -> None:
        self.last_time = time.time()
        self.T = {}
        self.n = {}
        self.hist = {}
        self.step = 0
        self.transpose = transpose
        self.save_every = save_every
        self.save_path = f"time_keeper_{save_path}.csv"

    def update(self, gate:str) -> float:
        new_time = time.time()
        t = new_time - self.last_time

        gate = gate.replace(",", "")

        if gate in self.T:
            self.T[gate] += t
            self.n[gate] += 1
            self.hist[gate].append(self.T[gate] / self.n[gate])
        else:
            self.T[gate] = t
            self.n[gate] = 1
            self.hist[gate] = [t / 1]

        self.step+=1

        if self.step % self.save_every == 0:
            s = ""

            if self.transpose:
                s += ",".join([str(gate)+":" for gate in self.hist]) + "\n"
                for i in range(max([len(self.hist[gate])+":" for gate in self.hist])):
                    s += ",".join([str(self.hist[gate][i]) if i < len(self.hist[gate]) else "" +":" for gate in self.hist]) + "\n"

            else:
                for gate in self.hist:
                    s += ",".join([str(gate)+":"] + list(map(str, self.hist[gate]))) + "\n"

            f = open(self.save_path, "w+")
            f.write(s)
            f.close()

        self.last_time = time.time()

        return self.hist[gate][-1]