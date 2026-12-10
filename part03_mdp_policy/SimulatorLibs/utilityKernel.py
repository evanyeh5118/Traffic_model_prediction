import numpy as np
from MdpLibs import createUtilityTable

class UtilityKernel:
    def __init__(self, MAX_arrival_packet, min_Ax, max_Ax, min_Ay, max_Ay):
        self.MAX_arrival_packet = MAX_arrival_packet
        self.min_Ax = min_Ax
        self.max_Ax = max_Ax
        self.min_Ay = min_Ay
        self.max_Ay = max_Ay
        self.N_Ax = int(max_Ax-min_Ax)+1
        self.N_Ay = int(max_Ay-min_Ay)+1
        self.utilityTable = None
        self.r_list_x = None
        self.r_list_y = None
        self.serveRateTable = None  
        self.initialize()

    def initialize(self):
        self.utilityTable, self.r_list_x, self.r_list_y = buildUtilityTable(self.min_Ax, self.max_Ax, self.N_Ax, self.min_Ay, self.max_Ay, self.N_Ay, self.MAX_arrival_packet)
        self.serveRateTable = buildServeRateTable(self.MAX_arrival_packet, self.N_Ax, self.N_Ay, self.utilityTable)

def buildUtilityTable(min_Ax, max_Ax, N_Ax, min_Ay, max_Ay, N_Ay, MAX_arrival_packet):
    r_params = (min_Ax, max_Ax, N_Ax, min_Ay, max_Ay, N_Ay)
    _utilityTable, r_list_x, r_list_y =  createUtilityTable(MAX_arrival_packet, r_list_mixed=r_params)
    utilityTable = np.zeros((1, N_Ax, N_Ay))
    utilityTable = np.concatenate((utilityTable, _utilityTable), axis=0)

    return utilityTable, r_list_x, r_list_y

def buildServeRateTable(MAX_arrival_packet, N_Ax, N_Ay, utilityTable):
    serveRateTable = np.zeros((MAX_arrival_packet+1, N_Ax, N_Ay))
    for traffic in range(MAX_arrival_packet+1):
        for x in range(N_Ax):
            for y in range(N_Ay):
                if traffic == 0:
                    serveRateTable[traffic, x, y] = 1.0
                else:
                    serveRateTable[traffic, x, y] = computeServeRateHelper(utilityTable, traffic, x, y)
    return serveRateTable

def computeServeRateHelper(utilityTable, packetArrival, x_i, y_i):
    packetIdx = packetArrival
    pr = np.array([
        1.0-utilityTable[0,x_i,y_i], 
        *[utilityTable[i,x_i,y_i] - utilityTable[i+1,x_i,y_i] for i in range(packetIdx)],
        utilityTable[packetIdx,x_i,y_i]
    ])
    serveRate = 0
    # pr : [0~packetArrival]
    for i in range(len(pr)):
        serveRate += pr[i] * i/packetArrival
    return serveRate



