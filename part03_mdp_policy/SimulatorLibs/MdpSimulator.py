import numpy as np
from MdpLibs import RbRequirementExpOneShort
from .baselines import ConstSchdule, BinarySchdule
from .utilityKernel import UtilityKernel
from .mdpSchdule import MdpSchdule

class PolicySimulator:
    def __init__(self, mdpParams, aggregateMarkovModel, mdpSolverInterface):
        self.aggregatedMdpModel = aggregateMarkovModel
        self.mdpParams = mdpParams
        self.constSchdule = ConstSchdule(
            mdpParams['B'], mdpParams['max_Ax'], mdpParams['max_cost_x'], mdpParams['LEN_horizon']
        )
        self.binarySchdule = BinarySchdule(
            aggregateMarkovModel['trafficData'], mdpParams['N_traffic']-1, 
            mdpParams['B'], 100, mdpParams['max_cost_y'], mdpParams['LEN_horizon'], epsilon_f=0.9
        )
        print(self.binarySchdule.actionHigh, self.binarySchdule.actionLow)
        self.mdpSchdule = MdpSchdule(mdpSolverInterface, mdpParams)
        self.utilityKernel = UtilityKernel(mdpParams['N_traffic']-1, mdpParams['min_Ax'], 100, mdpParams['min_Ay'], 100)

    def simulation(self, policyType="mdp"):
        trafficData = self.aggregatedMdpModel['trafficData'] # For evaluation
        trafficAggregatedEstData = self.aggregatedMdpModel['trafficDataAggregatedEst'] # For policy
        LEN_traffic = len(trafficData)
        cost_schedule_x = self.mdpParams['c_schdule_x']
        cost_schedule_y = self.mdpParams['c_schdule_y']
        utility_ref = self.mdpParams['utility_ref']
        LEN_horizon = self.mdpParams['LEN_horizon']

        simTrafficEst_history = []
        simTraffic_history = []
        simU_history = []
        simServeRate_history = []
        simAoS_history = []
        simAoSTrue_history = []
        simRx_history = []
        simRy_history = []
        simCx_history = []
        simCy_history = []
        simCostWindow_history = []
        simPacketTransmittedHistory = []
        simPacketReceivedHistory = []

        N_window = int(np.floor(LEN_traffic/LEN_horizon))-1
        AoS = 0
        AoSTrue = 0
        for e in range(1):
            for i in range(N_window):
                trafficWindow = trafficData[i*LEN_horizon:(i+1)*LEN_horizon]
                trafficAggregatedEstWindow = trafficAggregatedEstData[i*LEN_horizon:(i+1)*LEN_horizon]
                costWindow = 0
                for t in range(LEN_horizon):
                    traffic = int(trafficWindow[t])
                    trafficAggregatedEst = int(trafficAggregatedEstWindow[t])
                    (cX, cY) = (cost_schedule_x[t], cost_schedule_y[t])
                    # ======================get action=====================
                    if policyType == "const":
                        (rX, rY) = self.constSchdule.getActions()
                    elif policyType == "binary":
                        (rX, rY) = self.binarySchdule.getActions(traffic)
                    elif policyType == "mdp":
                        (rX, rY) = self.mdpSchdule.getActions(t, trafficAggregatedEst, AoS)
                        #(rX, rY) = self.mdpSchdule.getActions(t, trafficAggregatedEst, AoSTrue)
                    # ======================Sim resource comsuption and packet received=====================
                    RB_consume = RbRequirementExpOneShort(traffic)
                    packet_received = 0
                    for n in range(len(RB_consume)):
                        if RB_consume[n] <= rX + rY:
                            packet_received = n+1
                    # ======================AoS=====================
                    u = self.utilityKernel.serveRateTable[traffic, int(rX), int(rY)]
                    if u >= utility_ref:
                        AoS = 0
                    else:
                        AoS = AoS + 1
                    # ---------------------------------------
                    if trafficWindow[t] == 0:
                        serveRate = 1.0
                    else:   
                        serveRate = packet_received / int(trafficWindow[t]+1e-10)
                    if serveRate >= utility_ref:
                        AoSTrue = 0
                    else:
                        AoSTrue = AoSTrue + 1
                    # ======================Record results=====================
                
                    costWindow += (rX*cX + rY*cY)
                    simU_history.append(u)
                    simServeRate_history.append(serveRate)
                    simAoS_history.append(AoS)
                    simAoSTrue_history.append(AoSTrue)
                    simTraffic_history.append(trafficWindow[t])
                    simTrafficEst_history.append(trafficAggregatedEstWindow[t]) 
                    simPacketTransmittedHistory.append(int(trafficWindow[t]))
                    simPacketReceivedHistory.append(packet_received)
                    simRx_history.append(rX)
                    simRy_history.append(rY)
                    simCx_history.append(cX)
                    simCy_history.append(cY)
                simCostWindow_history.append(costWindow)

        simResults = {}     
        simResults['u_ref'] = utility_ref
        simResults['simU_history'] = np.array(simU_history)
        simResults['simServeRate_history'] = np.array(simServeRate_history)
        simResults['simAoS_history'] = np.array(simAoS_history)
        simResults['simAoSTrue_history'] = np.array(simAoSTrue_history)
        simResults['simTraffic_history'] = np.array(simTraffic_history)
        simResults['simTrafficEst_history'] = np.array(simTrafficEst_history)
        simResults['simPacketTransmittedHistory'] = np.array(simPacketTransmittedHistory)
        simResults['simPacketReceivedHistory'] = np.array(simPacketReceivedHistory)
        simResults['simRx_history'] = np.array(simRx_history)
        simResults['simRy_history'] = np.array(simRy_history)
        simResults['simCx_history'] = np.array(simCx_history)
        simResults['simCy_history'] = np.array(simCy_history)
        simResults['simCostWindow_history'] = np.array(simCostWindow_history)

        return simResults
    
