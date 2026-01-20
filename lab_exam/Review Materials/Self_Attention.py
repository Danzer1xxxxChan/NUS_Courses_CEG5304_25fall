

#博主
# 自注意力 torch
# import torch
# class SelfAttention(torch.nn.Module):
#     def __init__(self,n_head,d_k,d_v,d_x,d_o)


import torch
import torch.nn as nn
import torch.nn.functional as F

#最简
class SelfAttention(torch.nn.Module):
    def __init__(self, embed_size):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)
    def forward(self, datas):
        Q = self.query(datas)
        K = self.key(datas)
        V = self.value(datas)
        P = torch.matmul(Q, K.transpose(-2, -1))
        #Q:[batch, seq_len, embed_size]
        #K:[batch, seq_len, embed_size] -> [batch, embed_size, seq_len]
        #P:[batch, seq_len, seq_len]
        attention_scores = P / torch.sqrt(torch.tensor(self.embed_size))
        #attention_scores = P / (self.embed_size ** 0.5)
        #softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        out = torch.matmul(attention_weights, V)
        return out
    
#测试
datas = torch.randn(2, 4, 8) #batch=2, seq_len=4, embed_size=8
net = SelfAttention(embed_size=8)
out = net(datas)
print(out.shape)  # Expected output: torch.Size([2, 4, 8])