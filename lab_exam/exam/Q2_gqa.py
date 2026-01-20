import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention 
    num_query_heads for Q
    fewer num_kv_heads for K and V
    the query heads are divided into groups, each group shares the same K and V

    Args:
        d_model (int): dimension of input features
        num_query_heads (int): number of query heads
        num_kv_heads (int): number of key/value heads(must divide num_query_heads)

    """
    def __init__(self, d_model, num_query_heads, num_kv_heads):
        
        super(GroupedQueryAttention, self).__init__()
        assert d_model % num_query_heads == 0, "d_model must be divisible by num_query_heads"
        assert num_query_heads % num_kv_heads == 0, "num_query_heads must be divisible by num_kv_heads" 
        self.d_model = d_model
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_query_heads // num_kv_heads
        self.head_dim = d_model // num_query_heads
        self.kv_dim = self.head_dim * num_kv_heads

        #linear projections
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, self.kv_dim)
        self.Wv = nn.Linear(d_model, self.kv_dim)

        #final linear after concatenating heads
        self.dense = nn.Linear(d_model, d_model)

    def split_query_heads(self,x):
        """
        implement split query heads
        """
        B, L, D = x.size()
        x = x.view(B, L, self.num_query_heads, self.head_dim)
        return x.transpose(1, 2)  # [B, num_query_heads, L, head_dim]
        
    def split_kv_heads(self, x):
        """
        implement split key/value heads
        """
        B, L, D = x.size()
        x = x.view(B, L, self.num_kv_heads, self.head_dim)
        return x.transpose(1, 2)  # [B, num_kv_heads, L, head_dim]
    
        
    def scale_dot_product_attention(self, q,k,v,):
        """
            Scaled Dot-Product Attention
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v)
        return output
    
    def forward(self, query, key, value):
        B, L, D = query.size()

        #linear projections
        Q = self.Wq(query)  # [B, L, D]
        K = self.Wk(key)    # [B, L, kv_dim]
        V = self.Wv(value)  # [B, L, kv_dim]

        #split heads
        Q = Q.view(B, L, self.num_query_heads, self.head_dim).transpose(1, 2)  # [B, num_query_heads, L, head_dim]
        K = K.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)     # [B, num_kv_heads, L, head_dim]
        V = V.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)     # [B, num_kv_heads, L, head_dim]

        #expand K and V to match Q heads
        K = K.unsqueeze(1).expand(-1, self.num_query_heads, -1, -1, -1)  # [B, num_query_heads, num_kv_heads, L, head_dim]
        V = V.unsqueeze(1).expand(-1, self.num_query_heads, -1, -1, -1)  # [B, num_query_heads, num_kv_heads, L, head_dim]
        #File "/Users/chendanze/Desktop/NUS/CEG5304/lab_exam/exam/Q2_gqa.py", line 59, in scale_dot_product_attention scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        #RuntimeError: The size of tensor a (12) must match the size of tensor b (6) at non-singleton dimension 2
        K = K.contiguous().view(B * self.num_query_heads, L, self.head_dim)  # [B * num_query_heads, L, head_dim]
        V = V.contiguous().view(B * self.num_query_heads, L, self.head_dim)  # [B * num_query_heads, L, head_dim]
        Q = Q.contiguous().view(B * self.num_query_heads, L, self.head_dim)  # [B * num_query_heads, L, head_dim]
        

        attention_weights = self.scale_dot_product_attention(Q, K, V)  # [B, num_query_heads, L, head_dim]
        context = attention_weights.transpose(1, 2).contiguous().view(B, L, D)  # [B, L, D]
        output = self.dense(context)  # [B, L, D]
        return output

        

if __name__ == "__main__":
    # Example usage:
    # 12 total Q heads, but only 6 heads for K/V => 2 groups of queries
    batch_size, seq_len, d_model = 2, 1024, 768
    num_query_heads = 12
    num_kv_heads = 6 # Must divide num_query_heads

    gqa = GroupedQueryAttention(d_model, num_query_heads, num_kv_heads)
    print("GQA module initialized successfully.")

    query = torch.randn(batch_size, seq_len, d_model)
    key = torch.randn(batch_size, seq_len, d_model)
    value = torch.randn(batch_size, seq_len, d_model)

    out = gqa(query, key, value)
    print("Output shape:", out.shape)
    assert out.shape == (batch_size, seq_len, d_model)
    print("Test passed!")

