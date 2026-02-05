from layers2 import *
from parame import parameter_parser

args = parameter_parser()
class GCN(nn.Module):

    def __init__(
        self,
        feat_dim,
        hidden_dim,
        out_dim,
        gcn_num_layers,  # 残差连接gcn的层数
        num_drug,
        # att_dropout=0.1,  # 注意力dropout率
        # num_heads=8,     #GCN后的注意力头数
    ):
        super(GCN, self).__init__()
        self.feat_dim = (feat_dim,)
        self.hidden_dim = (hidden_dim,)
        self.out_dim = (out_dim,)
        self.num_drug = (num_drug,)
        # 同构图卷积层：(残差连接)
        self.resgcnlayer = ResGCN(
            feat_dim, hidden_dim, gcn_num_layers, args.att_dropout
        )
        #self.attention_layer = MultiHeadAttentionWrapper(hidden_dim, num_heads, att_dropout)
        # 异构视角编码器
        self.strencoder = MambaEncoder(
            feat_dim, hidden_dim, args.hops, False, args.agg
        )


        self.fusion = EmbeddingFusion(
                hidden_dim, out_dim
            )

        # 解码器：链路预测
        self.decoder = InnerProductDecoder(out_dim, num_drug)

    def forward(self, dis_data, drug_data, feature, adj):

        # === 属性视角的特征更新 ===
        x_dis = self.resgcnlayer(dis_data.x, dis_data.edge_index)
        x_drug = self.resgcnlayer(drug_data.x, drug_data.edge_index)
        # enhanced_dis = self.attention_layer(x_dis)
        # enhanced_drug = self.attention_layer(x_drug)
        # x_att = torch.cat((enhanced_drug, enhanced_dis), dim=0)
        x_att = torch.cat((x_drug,x_dis), dim=0)  #GCN特征
        # ===mamba===
        x_str = self.strencoder(adj, feature)   #mamba特征

        # =两种视角属性融合 ===
        x_fusion = self.fusion(x_str,x_att)

        # =解码为链路分数
        output = self.decoder(x_fusion)
        #=== 消融实验 x_fusion  x_str   x_att
        #output = self.decoder(x_str)
        return output,  x_fusion  #修改前返回的
