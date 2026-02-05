import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.nn.modules.module import Module
from torch_geometric.nn import GCNConv

class Mamba(nn.Module):
    """改进的 Mamba 实现，增加局部卷积和特征扩展（接近官方库设计）"""
    def __init__(self, d_model, state_dim=None, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model  # 输入/输出特征维度
        self.state_dim = state_dim if state_dim is not None else d_model // 2  # 状态维度
        self.d_conv = d_conv  # 卷积核维度（捕捉局部序列依赖）
        self.expand = expand  # 特征扩展因子（增强表达能力）
        self.d_inner = d_model * expand  # 扩展后的内部特征维度

        # 1. 局部卷积层（官方库的优化：捕捉相邻序列的局部依赖）
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,  # 保持序列长度不变
            groups=self.d_inner  # 深度可分离卷积，减少计算量
        )

        # 2. 输入投影：将原始d_model映射到扩展后的d_inner
        self.in_proj = nn.Linear(d_model, self.d_inner)

        # 3. 状态空间模型（SSM）核心参数
        # A: 状态转移矩阵，shape=(state_dim, state_dim)（控制状态自身的更新）
        self.A = nn.Parameter(torch.randn(self.state_dim, self.state_dim))
        # B: 输入到状态的映射矩阵，shape=(d_inner, state_dim)（输入特征影响状态）
        self.B = nn.Parameter(torch.randn(self.d_inner, self.state_dim))
        # C: 状态到输出的映射矩阵，shape=(state_dim, d_inner)（状态影响输出）
        self.C = nn.Parameter(torch.randn(self.state_dim, self.d_inner))
        # D: 直接传递偏置，shape=(d_inner,)
        self.D = nn.Parameter(torch.zeros(self.d_inner))

        # 4. 输出投影：将扩展后的d_inner映射回原始d_model
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        batch_size, seq_len, d_model = x.size()

        # 步骤1：输入投影（扩展特征维度）
        x = self.in_proj(x)  # (batch, seq_len, d_inner)

        # 步骤2：局部卷积（捕捉相邻序列的局部依赖）
        # Conv1d要求输入格式为 (batch, channels, seq_len)，因此先转置
        x = x.transpose(1, 2)  # (batch, d_inner, seq_len)
        x = self.conv1d(x)     # (batch, d_inner, seq_len)
        x = self.conv1d(x)[:, :, :seq_len]  # 移除卷积引入的多余长度（保持与输入序列长度一致）
        x = x.transpose(1, 2)  # 转回 (batch, seq_len, d_inner)
        x = F.silu(x)          # 激活函数（官方库用SiLU，增强非线性）

        # 步骤3：状态空间模型（SSM）计算（适配扩展维度）
        state = torch.zeros(batch_size, self.state_dim, device=x.device)  # (batch, state_dim)
        output_sequence = []

        for t in range(seq_len):
            input_t = x[:, t, :]  # (batch, d_inner)
            state = torch.matmul(state, self.A) + torch.matmul(input_t, self.B)
            state = F.silu(state)

            # 输出计算：output = state * C + input * D
            output_t = torch.matmul(state, self.C) + input_t * self.D  # (batch, d_inner)
            output_sequence.append(output_t.unsqueeze(1))  # (batch, 1, d_inner)

        # 拼接输出序列
        out = torch.cat(output_sequence, dim=1)  # (batch, seq_len, d_inner)

        # 步骤4：输出投影（将扩展维度映射回原始d_model）
        out = self.out_proj(out)  # (batch, seq_len, d_model)

        return out

class InnerProductDecoder(Module):
    """
    decoder 解码器
    """

    def __init__(self, input_dim, num_drug, dropout=0.1):
        super(InnerProductDecoder, self).__init__()
        self.weight = nn.Parameter(
            torch.empty(size=(input_dim, input_dim))
        )  # 建立一个w权重，用于对特征数进行线性变化
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)  # 对权重矩阵进行初始化
        self.dropout = dropout
        self.num_drug = num_drug

    def forward(self, inputs):
        inputs = F.dropout(inputs, self.dropout)
        D = inputs[0: self.num_drug, :]
        M = inputs[self.num_drug:, :]
        D = torch.mm(D, self.weight)
        M = torch.t(M)  # 转置
        #D = torch.t(D)
        x = torch.mm(D, M)

        outputs = torch.sigmoid(x)

        return outputs
        # return x


class ResGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList()  #存储GCN
        self.gates = nn.ModuleList()   #存储门控
        self.norms = nn.ModuleList()  # 存储LayerNorm模块
        self.dropout = dropout


        self.liner = nn.Linear(input_dim, hidden_dim)  #将输入特征维度投影到hidden_dim维度

        # 第一层
        self.layers.append(GCNConv(input_dim, hidden_dim))
        self.gates.append(nn.Linear(hidden_dim * 2, hidden_dim))  #门控输入是拼接后的特征，
        self.norms.append(nn.LayerNorm(hidden_dim))

        # 后续GCN层
        for _ in range(1, num_layers):
            self.layers.append(GCNConv(hidden_dim, hidden_dim))
            self.gates.append(nn.Linear(hidden_dim * 2, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x, edge_index):
        res = self.liner(x)  # 初始残差向量：将输入特征x投影到hidden_dim

        for i, conv in enumerate(self.layers):  #self.layers 是存储 GCNConv 实例的列表）。i 是层索引（用于区分不同层），conv 是当前层的图卷积操作
            #1. 图卷积操作：提取当前层特征
            x_ = conv(x, edge_index)
            x_ = F.relu(x_)

            # 2门控融合
            gate_input = torch.cat([x_, res], dim=1)
            gate = torch.sigmoid(self.gates[i](gate_input))  #self.gates[i](gate_input)通过第i个门控层进行线性变换后再sigmoid
            x = gate * x_ + (1 - gate) * res

            # 3.归一化
            x = self.norms[i](x)

        return x


class MambaEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, K=7, use_sparse=False, mamba_num_layers=1, dropout=0.1): # K=7 ,mamba_num_layers=1, dropout=0.1
        super().__init__()
        self.K = K
        self.use_sparse = use_sparse
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.dropout = dropout
        self.mamba_num_layers = mamba_num_layers  # 记录 Mamba 层数
        #self.mamba = Mamba(d_model=hidden_dim)
        #定义一个模块列表，其中包含一个或多个mamba
        self.mamba_layers = nn.ModuleList([
            Mamba(
                d_model=hidden_dim,  # 与输入投影维度一致
                state_dim=hidden_dim // 2,  # 状态维度（每层一致）
                d_conv=4,  # 卷积核维度（每层一致）
                expand=2  # 扩展因子（每层一致）
            ) for _ in range(mamba_num_layers)
        ])
        self.mamba_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(mamba_num_layers)
        ])

        self.ln = nn.LayerNorm(input_dim)
        self.agg_attention = nn.Sequential(
            nn.Linear(hidden_dim, 1),  # 输出每跳的注意力权重
            nn.Sigmoid()  # 用 Sigmoid 进行归一化
        )

    def normalize(self, x):
            return self.ln(x)


#  多跳邻居特征
    def propagate_multi_hop(self, adj, features):
        """
        构建每个节点的0~K跳邻居特征序列，输出shape: (N, K+1, d)
        """
        adj = adj.to(features.dtype)
        N, d = features.shape
        x = features.clone().float()
        node_seq = torch.empty(N, self.K + 1, d, dtype=torch.float32, device=features.device)

        x = self.normalize(x)
        node_seq[:, 0, :] = x  # 第0跳特征

        for k in range(1, self.K + 1):
            if self.use_sparse:
                x = torch.sparse.mm(adj, x)
            else:
                x = torch.matmul(adj, x)
            x = self.normalize(x)
            node_seq[:, k, :] = x

        return node_seq.float()  # [N, K+1, d]

    def forward(self, adj, features):
        """
        features: 节点特征矩阵，shape=(N, d_in)
        returns: 结构感知特征，shape=(N, d_out)
        """
        node_seq = self.propagate_multi_hop(adj, features)  # [N, K+1, d_in]
        node_seq = self.input_proj(node_seq)  # [N, K+1, hidden_dim]
        # out_seq = self.mamba(node_seq)  # [N, K+1, hidden_dim]
        for i in range(self.mamba_num_layers):
            residual = node_seq  # 残差保存
            node_seq = self.mamba_norms[i](node_seq)  # 层归一化
            node_seq = self.mamba_layers[i](node_seq)  # 调用第 i 层 Mamba
            node_seq = F.dropout(node_seq, p=self.dropout, training=self.training)
            node_seq = node_seq + residual  # 残差连接

            weights = torch.softmax(self.agg_attention(node_seq), dim=1)  # [N, K+1, 1]
            out = torch.sum(weights * node_seq, dim=1)

            return out

#两种特征嵌入的融合
class EmbeddingFusion(nn.Module):
    def __init__(self, input_dim, output_dim, num_heads=8, dropout=0.3):
        super().__init__()
        self.put_dim = input_dim
        self.proj = nn.Linear(input_dim, output_dim)
        self.cross_attn= nn.MultiheadAttention(
                input_dim, num_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(input_dim)


    def forward(self, h_m, h_g):

            qm = h_m.unsqueeze(1)
            kg = h_g.unsqueeze(1)

            out_m, _ = self.cross_attn(qm, kg, kg)

            out_m = out_m.squeeze(1)  #维度压缩成[N, dim]

            out = self.proj(self.norm(out_m))

            return out
