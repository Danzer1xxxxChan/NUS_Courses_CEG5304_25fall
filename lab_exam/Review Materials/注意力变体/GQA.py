import torch
import torch.nn as nn


class GroupedQueryAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, group_size=2, dropout=0.0):
        """
        Grouped Query Attention 实现。

        Args:
            hidden_size (int): 输入特征的维度。
            num_heads (int): 查询头的数量。
            group_size (int): 每个组中包含的查询头数量。
            dropout (float): dropout 的概率。
        """
        super(GroupedQueryAttention, self).__init__()
        assert hidden_size % num_heads == 0, "hidden_size 必须能被 num_heads 整除"
        assert num_heads % group_size == 0, "num_heads 必须能被 group_size 整除"

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.group_size = group_size
        self.group_num = num_heads // group_size
        self.head_dim = hidden_size // num_heads

        # 查询头（独立）
        self.query = nn.Linear(hidden_size, hidden_size)

        # 键和值头（分组共享）
        self.key = nn.Linear(hidden_size, self.group_num * self.head_dim)
        self.value = nn.Linear(hidden_size, self.group_num * self.head_dim)

        self.dropout = nn.Dropout(dropout)
        self.out_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_state, attention_mask=None):
        """
        前向传播函数。

        Args:
            hidden_state (torch.Tensor): [batch_size, seq_len, hidden_size]
            attention_mask (torch.Tensor, optional): [batch_size, seq_len]
        Returns:
            torch.Tensor: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, _ = hidden_state.size()

        # 1. 通过线性层生成 Q, K, V
        query = self.query(hidden_state)  # [B, L, H]
        key = self.key(hidden_state)      # [B, L, G * D]
        value = self.value(hidden_state)  # [B, L, G * D]

        # 2. Q 拆成多头
        query = query.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # [B, num_heads, L, D]

        # 3. K, V 拆分成 group 并复制扩展到对应的 query 头
        key = key.view(batch_size, seq_len, self.group_num, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.group_num, self.head_dim).transpose(1, 2)
        # [B, G, L, D]

        # 将每个 group 的 K/V 复制 group_size 次 → 对齐 num_heads
        key = (
            key.unsqueeze(2)
            .expand(-1, -1, self.group_size, -1, -1)
            .contiguous()
            .view(batch_size, self.num_heads, seq_len, self.head_dim)
        )
        value = (
            value.unsqueeze(2)
            .expand(-1, -1, self.group_size, -1, -1)
            .contiguous()
            .view(batch_size, self.num_heads, seq_len, self.head_dim)
        )

        # 4. 计算注意力权重
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            attn_scores = attn_scores.masked_fill(attention_mask[:, None, None, :] == 0, float('-inf'))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 5. 加权求和
        context = torch.matmul(attn_weights, value)

        # 6. 合并多头
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

        # 7. 输出映射
        output = self.out_projection(context)
        return output


# ========== 测试部分 ==========
if __name__ == '__main__':
    batch_size = 2
    seq_len = 10
    hidden_size = 256
    num_heads = 8
    group_size = 2  # 每组 2 个头 → 4 组

    gqa = GroupedQueryAttention(hidden_size, num_heads, group_size)
    hidden_state = torch.randn(batch_size, seq_len, hidden_size)
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0  # 屏蔽后 5 个位置

    output = gqa(hidden_state, attention_mask)
    print("输出形状:", output.shape)  # torch.Size([2, 10, 256])
