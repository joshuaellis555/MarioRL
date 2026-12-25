# import importlib

import numpy as np
import time, datetime
import matplotlib.pyplot as plt

from tools import mem_state

from time import sleep

class MetricLogger():
    def __init__(self, save_dir, agent=None):
        self.save_dir = save_dir
        self.plt_lock = False

        self.frame = 0

        self.reset()


    def log_step(self, reward=None, loss=None, AEnc_loss=None, q=None, reward_total=None):
        if reward is not None:
            self.frame += 1

            self.curr_ep.reward.append(reward)
            self.curr_ep.length += 1

        if loss is not None:
            self.curr_ep.loss.append(loss)

        if q is not None:
            self.curr_ep.q.append(q)

        if AEnc_loss is not None:
            self.curr_ep.AEnc_loss.append(AEnc_loss)

        if reward_total is not None:
            self.curr_ep.reward_total.append(reward_total)
            

    def log_episode(self):
        "Mark end of episode"
        self.history.reward.append(sum(self.curr_ep.reward))
        self.history.length.append(self.curr_ep.length)

        if len(self.curr_ep.loss) == 0:
            self.history.loss.append(None)
            self.history.sd_loss.append(None)
        else:
            self.history.loss.append( np.mean(self.curr_ep.loss) )
            self.history.sd_loss.append( np.std(self.curr_ep.loss) )

        if len(self.curr_ep.AEnc_loss) == 0:
            self.history.AEnc_loss.append(None)
            self.history.sd_AEnc_loss.append(None)
        else:
            self.history.AEnc_loss.append( np.mean(self.curr_ep.AEnc_loss) )
            self.history.sd_AEnc_loss.append( np.std(self.curr_ep.AEnc_loss) )

        if len(self.curr_ep.q) == 0:
            self.history.q.append(None)
            self.history.sd_q.append(None)
        else:
            self.history.q.append( np.mean(self.curr_ep.q) )
            self.history.sd_q.append( np.std(self.curr_ep.q) )

        if len(self.curr_ep.reward_total) == 0:
            self.history.reward_total.append(None)
            self.history.sd_reward_total.append(None)
        else:
            self.history.reward_total.append( np.mean(self.curr_ep.reward_total) )
            self.history.sd_reward_total.append( np.std(self.curr_ep.reward_total) )

        self.init_episode()


    def init_episode(self):
        self.curr_ep = mem_state(
            reward=[],
            length=0,
            loss=[],
            AEnc_loss=[],
            q=[],
            reward_total=[]
        )
        

    def reset(self):
        # History metrics
        self.history = mem_state(
            reward=[None],
            length=[None],
            loss=[None],
            AEnc_loss=[None],
            q=[None],
            reward_total=[None],
            sd_loss=[None],
            sd_AEnc_loss=[None],
            sd_q=[None],
            sd_reward_total=[None],
        )

        # Current episode metric
        self.init_episode()

        self.record_time = time.time()

    def reset_time(self):
        self.record_time = time.time()

    def report(self, episode, epsilon, target_epsilon, learningrate, memory, level, cur_level, step, last_record_time=None, passive_report=False):
        if not passive_report:
            if last_record_time is not None:
                time_since_last_record = np.round(self.record_time - last_record_time, 4)

            total_episodes = max([len(self.history[k]) for k in self.history]+[1])
            for k in self.history:
                self.history[k] = self.history[k] + [None for _ in range(total_episodes - len(self.history[k]))]

        print(
            f"Episode {episode} - ",
            f"Frame {step} - ",
            f"Epsilon {round(epsilon,3)} - ",
            f"Target Epsilon {round(target_epsilon,3)} - ",
            f"log_LR {round(learningrate,3)} - ",
            f"Mean Reward {self.history.reward[-1]} - ",
            f"Mean Length {self.history.length[-1]} - ",
            f"Mean Loss {(self.history.loss[-1], self.history.sd_loss[-1])} - ",
            f"Mean AEnc_Loss {(self.history.AEnc_loss[-1], self.history.sd_AEnc_loss[-1])} - ",
            f"Mean Q Value {(self.history.q[-1], self.history.sd_q[-1])} - ",
            f"Mean Reward Total {(self.history.reward_total[-1], self.history.sd_reward_total[-1])} - ",
            f"Final Level {level} - ",
            f"Max Level {cur_level+1} - ",
            f"Memory {memory} - ",
            *([
                f"Time Delta {time_since_last_record} - ",
                f"Time Per Frame {time_since_last_record/self.history.length[-1]} - ",
                f"Time {datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}",
            ] if last_record_time is not None else [""]),
        )

    def record(self, episode, epsilon, target_epsilon, learningrate, memory, level, cur_level, step, save_dir):
        last_record_time = self.record_time
        self.record_time = time.time()

        self.save_dir = save_dir

        self.report(episode, epsilon, target_epsilon, learningrate, memory, level, cur_level, step, last_record_time)

        self.plot()


    def plot(self):

        if len(self.history["reward"]) < 2:
            return
        
        # total_episodes = max([len(self.history[k]) for k in self.history]+[1])
        # for k in self.history:
        #     self.history[k] = self.history[k] + [None for _ in range(total_episodes - len(self.history[k]))]

        while self.plt_lock == True:
            sleep(0.01)
        self.plt_lock = True

        plt.clf()

        for metric in ["reward", "length"]:
            # y = self.history[metric]
            y = [self.history[metric][i] if self.history[metric][i] not in [0, None] else np.nan for i in range(len(self.history[metric]))]
        for i in range(1, len(y)):
            if np.isnan(y[i]):
                if not np.isnan(y[i-1]):
                    y[i] = y[i-1]
                else:
                    y[i] = 0
            if len(y)>3:
                plt.plot(y[:-2])
                plt.plot([len(y)-3,len(y)-2],y[-3:-1], color = 'magenta')
                plt.plot([len(y)-2,len(y)-1],y[-2:], color = 'red')
            else:
                plt.plot(y)
            plt.savefig(self.save_dir / f"{metric}_plot", transparent=False)
            plt.clf()
            sleep(0.1)

        y = [self.history["reward"][i] / self.history["length"][i] if self.history["length"][i] not in [0, None] else np.nan for i in range(min(len(self.history["reward"]),len(self.history["length"])))]
        for i in range(1, len(y)):
            if np.isnan(y[i]):
                if not np.isnan(y[i-1]):
                    y[i] = y[i-1]
                else:
                    y[i] = 0
        if len(y)>3:
            plt.plot(y[:-2])
            plt.plot([len(y)-3,len(y)-2],y[-3:-1], color = 'magenta')
            plt.plot([len(y)-2,len(y)-1],y[-2:], color = 'red')
        else:
            plt.plot(y)
        plt.savefig(self.save_dir / f"reward_rate_plot", transparent=False)
        plt.clf()
        sleep(0.1)

        # if len([q for q in self.history[metric] if q is not None])>=2:
        metric = "q"
        y = np.array(self.history[metric], dtype=float)
        for i in range(1, len(y)):
            if np.isnan(y[i]) and not np.isnan(y[i-1]):
                y[i] = y[i-1]
        
        z = np.array(self.history[f"sd_{metric}"], dtype=float)
        for i in range(1, len(z)):
            if np.isnan(z[i]) and not np.isnan(z[i-1]):
                z[i] = z[i-1]

        plt.fill_between(list(range(len(y))),y-z, y+z, alpha=0.4)
        if len(y)>3:
            plt.plot(y[:-2])
            plt.plot([len(y)-3,len(y)-2],y[-3:-1], color = 'magenta')
            plt.plot([len(y)-2,len(y)-1],y[-2:], color = 'red')
        else:
            plt.plot(y)
        plt.savefig(self.save_dir / f"{metric}_plot", transparent=False)
        plt.clf()
        sleep(0.1)

        metric = "reward_total"
        y = np.array(self.history[metric], dtype=float)
        for i in range(1, len(y)):
            if np.isnan(y[i]) and not np.isnan(y[i-1]):
                y[i] = y[i-1]
        
        z = np.array(self.history[f"sd_{metric}"], dtype=float)
        for i in range(1, len(z)):
                if np.isnan(z[i]) and not np.isnan(z[i-1]):
                    z[i] = z[i-1]

        plt.fill_between(list(range(len(y))),y-z, y+z, alpha=0.4)
        if len(y)>3:
            plt.plot(y[:-2])
            plt.plot([len(y)-3,len(y)-2],y[-3:-1], color = 'magenta')
            plt.plot([len(y)-2,len(y)-1],y[-2:], color = 'red')
        else:
            plt.plot(y)
        plt.savefig(self.save_dir / f"{metric}_plot", transparent=False)
        plt.clf()
        sleep(0.1)


        for metric in ["loss", "AEnc_loss"]:#, ]:
        # for metric in ["loss"]:
            y = np.array(self.history[metric], dtype=float)
            z = np.array(self.history[f"sd_{metric}"], dtype=float)
            if metric == "loss":
                for i in range(1, len(y)):
                    if np.isnan(y[i]) and not np.isnan(y[i-1]):
                        y[i] = y[i-1]
                for i in range(1, len(z)):
                    if np.isnan(z[i]) and not np.isnan(z[i-1]):
                        z[i] = z[i-1]

            plt.fill_between(list(range(len(y))), y-z, y+z, alpha=0.4)
            if len(y)>3:
                plt.plot(y[:-2], label=metric)
                plt.plot([len(y)-3,len(y)-2], y[-3:-1], color = 'magenta')
                plt.plot([len(y)-2,len(y)-1], y[-2:], color = 'red')
            else:
                plt.plot(y)
        plt.legend()   
        plt.savefig(self.save_dir / f"{metric}_plot", transparent=False)
        plt.clf()
        sleep(0.1)

        # for metric in ["ep_rewards", "ep_lengths", "ep_avg_losses", "ep_avg_AEnc_losses", "ep_avg_qs"]:
        #     y = np.array(getattr(self, f"moving_avg_{metric}"))
        #     if len(set(y)) < 2:
        #         continue
        #     y = y-np.min(y)
        #     y = y/np.max(y)
        #     plt.plot(y, label = metric)
        # # plt.yscale('log')
        # plt.legend()
        # plt.savefig(getattr(self, "ep_avg_all_plot"))
        # plt.clf()

        # importlib.reload(plt)

        self.plt_lock = False
