import numpy as np
from scipy.special import factorial  # fast, handles arrays
from scipy.stats import poisson
from typing import Dict, List, Tuple, Union
import math
from .SwitchedPoissonModel import fit_switched_poisson

from .utilityKernel import UtilityKernel

class ConstSchdule:
    def __init__(self, B, max_Ax, cx, LEN_horizon):
        self.rX = min(max_Ax, B/cx/LEN_horizon)

    def getActions(self):
        return (self.rX, 0)

class BinarySchdule:
    def __init__(self, trafficData, MAX_traffic, B, max_A, cost, LEN_horizon, epsilon_f=0.2):
        self.MAX_traffic = MAX_traffic
        self.max_A = max_A
        self.cost = cost
        self.B = B
        self.LEN_horizon = LEN_horizon
        self.trafficData = trafficData.reshape(-1).astype(int)
        self.epsilon_f = epsilon_f
        self.utilityKernel = UtilityKernel(MAX_arrival_packet=MAX_traffic, min_Ax=0, max_Ax=max_A, min_Ay=0, max_Ay=1)
        self.actionHigh = None
        self.actionLow = None
        self.threshold = None
        self.initialize()

    def initialize(self):
        result = fit_switched_poisson(self.trafficData, self.MAX_traffic, long_range=True)
        if result['model'] == 'MMPP':
            self.lam_H, self.lam_L, self.Pr_high, self.Pr_low = result['lambda1'], result['lambda2'], result['a'], 1-result['a']
        else:
            self.lam_H, self.lam_L, self.Pr_high, self.Pr_low = result['lambda1'], result['lambda2'], 0.5, 0.5
        print(self.lam_H, self.lam_L, self.Pr_high, self.Pr_low)
        self.threshold = optimize_threshold_poisson(self.MAX_traffic, self.lam_H, self.lam_L, self.epsilon_f)
        self.compute_conditons_likelihood()
        self.optizePolicy()

    def getActions(self, traffic):
        if traffic > self.threshold:
            return (0, self.actionHigh)
        else:
            return (0, self.actionLow)
    
    def compute_conditons_likelihood(self):
        self.P_low_given_high = poisson.cdf(self.threshold, self.MAX_traffic*self.lam_H)
        self.P_high_given_high = 1-self.P_low_given_high
        self.P_low_given_low = poisson.cdf(self.threshold, self.MAX_traffic*self.lam_L)
        self.P_high_given_low = 1-self.P_low_given_low
        self.P_action_high = self.Pr_high*self.P_high_given_high + self.Pr_low*self.P_high_given_low
        self.P_action_low = self.Pr_high*self.P_low_given_high + self.Pr_low*self.P_low_given_low

    def utilityFunction(self, state, actionHigh, actionLow):
        # state = {high, low}
        utility = 0.0
        for traffic in range(self.MAX_traffic+1):
            p_traffic_high, p_traffic_low = compute_likelihoods_poisson(traffic, self.MAX_traffic, self.lam_H, self.lam_L)
            if state == "high":
                utility += p_traffic_high*(
                    self.P_low_given_high*self.utilityKernel.serveRateTable[traffic, actionHigh, 0]
                    + self.P_high_given_high*self.utilityKernel.serveRateTable[traffic, actionLow, 0]
                )
            else:
                utility += p_traffic_low*(
                    self.P_high_given_low*self.utilityKernel.serveRateTable[traffic, actionHigh, 0]
                    + self.P_low_given_low*self.utilityKernel.serveRateTable[traffic, actionLow, 0]
                )
        return utility
    
    def optizePolicy(self):
        uList = []
        actionCandidate = []
        for actionHigh in range(self.max_A):  
            for actionLow in range(self.max_A):
                avgAction = self.P_action_high*actionHigh + self.P_action_low*actionLow
                if avgAction <= self.B/self.cost/self.LEN_horizon:
                    uHigh = self.utilityFunction('high', actionHigh, actionLow)
                    uLow = self.utilityFunction('low', actionHigh, actionLow)
                    u = self.Pr_high*uHigh + self.Pr_low*uLow
                    uList.append(u)
                    actionCandidate.append((actionHigh, actionLow))
        
        maxIdx = np.argmax(uList)
        self.actionHigh, self.actionLow = actionCandidate[maxIdx]
        return uList, actionCandidate
        
    
def compute_likelihoods_poisson(y, T_w, mu_H, mu_L):
    lam_H = T_w * mu_H
    lam_L = T_w * mu_L
    y = np.asarray(y, dtype=int)
    L0 = np.exp(-lam_H) * lam_H**y / factorial(y)
    L1 = np.exp(-lam_L) * lam_L**y / factorial(y)
    return L0, L1

def optimize_threshold_poisson(T_w, mu_H, mu_L, epsilon_f):
    # Candidate thresholds 0,1,...,T_w
    taus = np.arange(0, T_w + 1)
    # False-alarm CDF under H0
    Pf = poisson.cdf(taus, T_w * mu_H)
    # Feasible taus that respect the budget
    feasible = taus[Pf <= epsilon_f]
    if feasible.size == 0:
        raise ValueError("No τ satisfies P_f ≤ ε_f; relax ε_f or adjust parameters.")
    threshold = int(feasible[-1])
    return threshold

