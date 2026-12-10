import numpy as np

class MdpSchdule:
    def __init__(self, mdpSolverInterface, mdpParams):
        self.mdpSolverInterface = mdpSolverInterface
        self.mdpParams = mdpParams
        policy_x, policy_y = self.mdpSolverInterface.fromVariableToPolicy()
        self.policy_x = policy_x.cpu().detach().numpy()
        self.policy_y = policy_y.cpu().detach().numpy()
        self.r_list_x = self.mdpSolverInterface.mdpSolver.r_list_x
        self.r_list_y = self.mdpSolverInterface.mdpSolver.r_list_y
        self.AoS_th = mdpParams['AoS_th']
        #print(self.policy_x.shape)
        #print(self.policy_y.shape)
        #print(self.r_list_x.shape)
        #print(self.r_list_y.shape)

    def getActions(self, t, traffic, AoS):
        def getActionFromDistribution(actionDistribution):
            if not np.isclose(np.sum(actionDistribution), 1.0):
                raise ValueError("The distribution should sum to 1.")
            
            return np.random.choice(len(actionDistribution), p=actionDistribution)
        
        AosForPolicy = np.clip(AoS, 0, self.AoS_th)
        
        sEst = self.mdpSolverInterface.mdpSolver.mdpKernel.fromStatesToMarkovVariable(traffic, AosForPolicy)
        #print(traffic, AosForPolicy, sEst)
        return (
            self.r_list_x[getActionFromDistribution(self.policy_x[t, :])],
            self.r_list_y[getActionFromDistribution(self.policy_y[t, :, sEst])]
        )