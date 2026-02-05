from parame import *
from pathlib import Path
from utils import *
from torch_geometric.data import Data
import pandas as pd

project_root = Path(__file__).parent.parent
data_dir = project_root / "data"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    args = parameter_parser()

    # 读取邻接矩阵（疾病-代谢物关联）
    CAdj = pd.read_csv('../output/C_association_matrix_completed_fusion.csv', header=0) #c:association_matrix_completed_5.csv   jaccard补全后为C_association_matrix_completed_fusion,f:F_association_matrix_completed.csv,B:output/B_association_matrix_completed.csv' 或者B_association_matrix_completed_fusion_1.csv
    Adj = pd.read_csv('../data/C-dataset/adj.csv', header=0)  # header=0第一行作为列名  #c:adj.csv,f:adj_1,B:adj

    Ori_adj = np.asmatrix(np.where(Adj == 1))  # 交叉验证用
    COri_adj = np.asmatrix(np.where(CAdj == 1))  # 交叉验证用

    print(f"药物疾病邻接矩阵：\n{Adj}")

    # 读取疾病相似性矩阵
    Dis_simi = pd.read_csv('../output/C_disease_network_simi_fusion.csv', header=0) #c:原始C_disease_network_simi,C,F:F_disease_network_simi_fusion.csv

    print(f"疾病相似性矩阵：\n{Dis_simi}")
    Dis_adj = np.where(Dis_simi > args.threshold, 1, 0)
    Ori_dis_index_matrix = np.asmatrix(np.where(Dis_adj == 1))
    Dis_index_matrix = torch.tensor(Ori_dis_index_matrix, dtype=torch.long).to(device)

    # 相似矩阵作为特征矩阵
    Dis_features = pd.read_csv('../output/C_disease_network_simi_fusion.csv', header=0)
    Dis_features = pca_reduce(Dis_features, n_components=64)
    Dis_features = torch.tensor(Dis_features, dtype=torch.float).to(device)



    # 读取药物相似性矩阵

    Drug_simi = pd.read_csv('../output/C_drug_network_simi_fusion.csv', header=0)
    print(f"药物相似性矩阵：\n{Drug_simi}")
    Drug_adj = np.where(Drug_simi > args.threshold, 1, 0)
    Ori_drug_index_matrix = np.asmatrix(np.where(Drug_adj == 1))
    Drug_index_matrix = torch.tensor(Ori_drug_index_matrix, dtype=torch.long).to(device)

    #相似矩阵作为特征矩阵
    Drug_features = pd.read_csv('../output/C_drug_network_simi_fusion.csv', header=0)
    Drug_features = pca_reduce(Drug_features, n_components=64)
    Drug_features = torch.tensor(Drug_features, dtype=torch.float).to(device)

    Drug_data = Data(
        x=Drug_features,edge_index=Drug_index_matrix,Meta_adj=Drug_adj,Drug_simi=Drug_simi,
    )
    Dis_data = Data(
        x=Dis_features, edge_index=Dis_index_matrix, Dis_adj=Dis_adj, Dis_simi=Dis_simi
    )

    feature = torch.cat((Drug_features,Dis_features))
    Dis_adj=to_tensor(Dis_adj)
    Drug_adj=to_tensor(Drug_adj)
    return CAdj,Adj, Dis_data, Drug_data, Ori_adj, COri_adj,Dis_adj, Drug_adj, feature
