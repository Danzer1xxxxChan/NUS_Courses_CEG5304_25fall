# If you need to import additional packages or classes, please import here.
import numpy as np
import sys
import random

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class LstmParam:
    def __init__(self, hidden_size, x_dim):
        self.hidden_size = hidden_size
        self.x_dim = x_dim

        #TODO: Fix seed=42 and initialize weights here
        #total dim = hidden_size + x_dim
        #wg,wi,wf,wo R^{H x (H + D)}~U(-0.1,0.1)
        #bg,bi,bf,bo R^{H}~U(-0.1,0.1)
        np.random.seed(42)
        total_dim = hidden_size + x_dim
        self.wg = np.random.uniform(-0.1, 0.1, (hidden_size, total_dim))
        self.wi = np.random.uniform(-0.1, 0.1, (hidden_size, total_dim))
        self.wf = np.random.uniform(-0.1, 0.1, (hidden_size, total_dim))
        self.wo = np.random.uniform(-0.1, 0.1, (hidden_size, total_dim))
        self.bg = np.random.uniform(-0.1, 0.1, (hidden_size,))
        self.bi = np.random.uniform(-0.1, 0.1, (hidden_size,))
        self.bf = np.random.uniform(-0.1, 0.1, (hidden_size,))
        self.bo = np.random.uniform(-0.1, 0.1, (hidden_size,))

class LstmState:
    def __init__(self, hidden_size,x_dim):
        #initialize g,i,f,o,s,h as zero vectors of shape (H,)
        self.g = np.zeros((hidden_size,))
        self.i = np.zeros((hidden_size,))
        self.f = np.zeros((hidden_size,))
        self.o = np.zeros((hidden_size,))
        self.s = np.zeros((hidden_size,))
        self.h = np.zeros((hidden_size,))
        self.x = np.zeros((x_dim,))

class LstmNode:
    def __init__(self, param, state):
        #TODO: store reference to self.param and self.state and prefix self.xc
        self.param = param
        self.state = state
        self.xc = None

    def forward(self, x, s_prev, h_prev):
        #TODO:
        #xc = concatenate x and h_prev
        self.xc = np.hstack((x, h_prev))
        #g = tanh(wg@xc + bg)
        self.state.g = np.tanh(np.dot(self.param.wg, self.xc) + self.param.bg)

        #i = sigmoid(wi@xc + bi)
        self.state.i = sigmoid(np.dot(self.param.wi, self.xc) + self.param.bi)

        #f = sigmoid(wf@xc + bf)
        self.state.f = sigmoid(np.dot(self.param.wf, self.xc) + self.param.bf)

        #o = sigmoid(wo@xc + bo)
        self.state.o = sigmoid(np.dot(self.param.wo, self.xc) + self.param.bo)

        #s = g * i + s_prev * f
        self.state.s = self.state.g * self.state.i + s_prev * self.state.f

        #h = tanh(s) * o
        self.state.h = np.tanh(self.state.s) * self.state.o

        #return s,h
        return self.state.s, self.state.h

    
class LstmNetwork:
    def __init__(self, lstm_param):
        self.lstm_param = lstm_param
        self.lstm_node_list = []
        self.x_list = []

    def x_list_clear(self):
        self.x_list=[]
        self.lstm_node_list=[]

    def x_list_add(self, x):
        #TODO:
        #append x to x_list
        self.x_list.append(x)
        #get(s_prev,h_prev)=zeros  if first step else from last lstm_node
        if len(self.lstm_node_list) == 0:
            s_prev = np.zeros((self.lstm_param.hidden_size,))
            h_prev = np.zeros((self.lstm_param.hidden_size,))
        else:
            last_node = self.lstm_node_list[-1]
            s_prev = last_node.state.s
            h_prev = last_node.state.h
        
        #create new LstmState and LstmNode,call forward,append to lstm_node_list
        state = LstmState(self.lstm_param.hidden_size, self.lstm_param.x_dim)
        node = LstmNode(self.lstm_param, state)
        s, h = node.forward(x, s_prev, h_prev)
        self.lstm_node_list.append(node)




def func():
    # Driver: do not modify
    np.random.seed(42)
    sequence_length = 5
    x_dim = 7
    hidden_size = 5

    lstm_param = LstmParam(hidden_size, x_dim)
    lstm_net = LstmNetwork(lstm_param)

    # Two random sequences of shape (5,7)
    inputs = [
        np.random.rand(sequence_length, x_dim),
        np.random.rand(sequence_length, x_dim)
    ]

    for sample in inputs:
        for xt in sample:
            lstm_net.x_list_add(xt)
        for node in lstm_net.lstm_node_list:
            print(round(float(node.state.h[0]), 6))
        print("\n")
        lstm_net.x_list_clear()

if __name__ == "__main__":
    func()

