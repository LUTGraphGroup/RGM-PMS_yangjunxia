import argparse

def parameter_parser():
    parser = argparse.ArgumentParser()

    # ========= 模型结构参数 =========
    parser.add_argument("--feat_dim", type=int, default=64, help="输入节点特征维度")
    parser.add_argument("--hidden_dim", type=int, default=128, help="隐层维度")
    parser.add_argument("--out_dim", type=int, default=64, help="输出维度")


    # ====特征融合方式=====

    parser.add_argument(
        "--fusion_head", type=int, default=8, help="注意力融合时的头数") #B:8
    parser.add_argument(
        "--fusion_dropout", type=float, default=0.3, help="注意力融合时的dropout") #0.1 B:0.3

    # ========= gcn参数 =========
    parser.add_argument("--gcn_layers", type=int, default=5, help="残差连接层数") #10  B:5
    parser.add_argument(
        "--att_dropout", type=float, default=0.3, help="Dropout")#0.1  B:0.2
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="相似矩阵的阈值") #0.5

    # ========= mamba邻居跳数 =========
    parser.add_argument("--hops", type=int, default=7, help="邻居跳数") #5

    parser.add_argument("-- mamba_num_layers", type=int, default=1, help="mamba层") #1  B:1
    parser.add_argument("--mam_dropout", type=float, default=0.1, help="mambaDropout")  # 0.1  B:0.1


    # ========= 优化器与学习率调度 =========
    parser.add_argument("--peak_lr", type=float, default=0.001, help="初始学习率")
    parser.add_argument(
        "--weight_decay", type=float, default=5e-4, help="权重衰减 (L2 正则化)")#1e-4

    # ========= 训练参数 =========
    parser.add_argument("--epochs", type=int, default=500, help="训练轮数") #B:1000
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--no-cuda", action="store_true", default=False, help="禁用 CUDA"
    )

    return parser.parse_args()
