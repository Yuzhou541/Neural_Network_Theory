# matrixrnn.py

import torch
from Matrix.Matrix import Matrix

class matrixrnn(Matrix):
    def __init__(
        self,
        m: int,
        init_W_xh: float = 0.1,
        init_W_hh: float = 0.1,
        device: torch.device = None
    ):
        """
        m: 序列长度（矩阵大小 m×m）
        init_W_xh, init_W_hh: 初始的可训练标量
        """
        device = device or torch.device("cpu")
        self.m = m
        # 用 0-dim tensor 保存，自动开启 grad
        self.W_xh = torch.tensor(init_W_xh, dtype=torch.float32,
                                 device=device, requires_grad=True)
        self.W_hh = torch.tensor(init_W_hh, dtype=torch.float32,
                                 device=device, requires_grad=True)
        # 构造初始大矩阵
        big_mat = self._build_big_mat()
        super().__init__(big_mat, device=device)

    def _build_big_mat(self) -> torch.Tensor:
        """根据当前 W_xh, W_hh 重建 m×m 下三角矩阵。"""
        m = self.m
        dev = self.W_xh.device
        # 预先计算 W_hh 的幂
        hh_pows = [self.W_hh**k for k in range(m)]

        mat = torch.zeros((m, m), dtype=torch.float32, device=dev)
        for i in range(m):
            for j in range(i+1):
                # i-j 阶的 W_hh，并乘以 W_xh
                coeff = self.W_xh * hh_pows[i-j]
                mat[i, j] = coeff
        return mat

    def rebuild(self):
        """
        如果手动修改了 self.W_xh 或 self.W_hh，
        调用此方法同步更新 self.data。
        """
        self.data = self._build_big_mat()

    def __repr__(self):
        return (f"matrixrnn(m={self.m}, "
                f"W_xh={self.W_xh.item():.4f}, "
                f"W_hh={self.W_hh.item():.4f})")


if __name__ == "__main__":
    # 简单测试
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = 10
    Mrnn = matrixrnn(m, init_W_xh=2.0, init_W_hh=0.5, device=device)
    print("初始大矩阵:")
    print(Mrnn.data)

    # 修改标量，并 rebuild
    with torch.no_grad():
        Mrnn.W_xh.fill_(1.0)
        Mrnn.W_hh.fill_(1.0)
    Mrnn.rebuild()
    print("\n修改 W_xh=1, W_hh=1 后的大矩阵:")
    print(Mrnn.data)



'''
如
m=10, n = 7(构建矩阵也不需要n),不需要h
形状m*m
[
    [W_xh, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [W_xh*W_hh, W_xh, 0, 0, 0, 0, 0, 0, 0, 0],
    [W_xh*W_hh^2, W_xh*W_hh, W_xh, 0, 0, 0, 0, 0, 0, 0],
    [W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh, 0, 0, 0, 0, 0, 0],
    [W_xh*W_hh^4, W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh, 0, 0, 0, 0, 0],
    [W_xh*W_hh^5, W_xh*W_hh^4, W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh, 0, 0, 0, 0],
    [W_xh*W_hh^6, W_xh*W_hh^5, W_xh*W_hh^4, W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh, 0, 0, 0],
    [W_xh*W_hh^7, W_xh*W_hh^6, W_xh*W_hh^5, W_xh*W_hh^4, W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh, 0, 0],
    [W_xh*W_hh^8, W_xh*W_hh^7, W_xh*W_hh^6, W_xh*W_hh^5, W_xh*W_hh^4, W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh, 0],
    [W_xh*W_hh^9, W_xh*W_hh^8, W_xh*W_hh^7, W_xh*W_hh^6, W_xh*W_hh^5, W_xh*W_hh^4, W_xh*W_hh^3, W_xh*W_hh^2, W_xh*W_hh, W_xh]
]



'''