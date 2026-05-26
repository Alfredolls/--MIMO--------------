"""
信道编码模块：LDPC编码与译码
实现 (3,6)-regular LDPC码的编码和置信传播(BP)译码
"""

import numpy as np
from scipy.sparse import csr_matrix


class LDPCEncoder:
    """LDPC编码器 — PEG算法构造校验矩阵"""

    def __init__(self, n, k, max_iter=20):
        self.n = n          # 码字长度
        self.k = k          # 信息位长度
        self.m = n - k      # 校验位长度
        self.max_iter = max_iter
        self.H = None       # 校验矩阵
        self.P = None       # 校验部分矩阵 (m x k)
        self.col_order = None  # 高斯消元后列置换顺序
        self._build_regular_ldpc()

    def _build_regular_ldpc(self):
        """构造 (3,6) 近似规则LDPC校验矩阵"""
        dv = 3  # 变量节点度
        dc = 6  # 校验节点度
        np.random.seed(42)

        H = np.zeros((self.m, self.n), dtype=int)

        # 使用渐进边增长(PEG)的简化版本构造
        for j in range(self.n):
            # 每个变量节点连接dv个校验节点
            connected = 0
            attempts = 0
            while connected < dv and attempts < 200:
                i = np.random.randint(0, self.m)
                # 检查该校验节点的度数
                if np.sum(H[i, :]) < dc and H[i, j] == 0:
                    # 检查是否形成长度为4的环
                    if not self._has_cycle4(H, i, j):
                        H[i, j] = 1
                        connected += 1
                attempts += 1

        # 确保所有校验节点至少有一条边
        for i in range(self.m):
            if np.sum(H[i, :]) == 0:
                j = np.random.randint(0, self.n)
                H[i, j] = 1

        self.H = H

        # 构造系统生成矩阵 (基于高斯消元)
        self._build_generator_matrix()

    def _has_cycle4(self, H, row, col):
        """检查添加(row, col)边后是否形成长度为4的环"""
        for c in range(H.shape[1]):
            if c != col and H[row, c] == 1:
                for r in range(H.shape[0]):
                    if r != row and H[r, c] == 1 and H[r, col] == 1:
                        return True
        return False

    def _build_generator_matrix(self):
        """通过高斯消元将H转换为 [I_m | P] 形式，追踪列置换col_order。

        消元后 H_gf2 = [I_m | P] (P为m x k矩阵)。
        编码: c[col_order[0:m]] = parity, c[col_order[m:n]] = info
        """
        m, n = self.m, self.n
        k = n - m

        col_order = list(range(n))
        H_gf2 = self.H.copy().astype(int)

        for i in range(m):
            pivot_found = False
            for j in range(i, n):
                if H_gf2[i, j] == 1:
                    if j != i:
                        H_gf2[:, [i, j]] = H_gf2[:, [j, i]]
                        col_order[i], col_order[j] = col_order[j], col_order[i]
                    pivot_found = True
                    break

            if not pivot_found:
                continue

            for r in range(m):
                if r != i and H_gf2[r, i] == 1:
                    H_gf2[r, :] = (H_gf2[r, :] + H_gf2[i, :]) % 2

        # H_gf2 = [I_m | P] where I_m is m x m, P is m x k (columns m to n-1)
        self.P = H_gf2[:, m:]  # m x k
        self.col_order = col_order

    def encode(self, info_bits):
        """LDPC编码

        H_gf2 = [I_m | P], 对应码字满足 [I_m | P] @ c'^T = 0
        c' = [parity | info], 其中 parity = P @ info (mod 2)
        原码字: c[col_order[j]] = c'[j]
        即: col_order[0:m] 对应校验位, col_order[m:n] 对应信息位
        """
        info = info_bits.astype(int)
        if len(info) < self.k:
            info = np.pad(info, (0, self.k - len(info)), 'constant')
        elif len(info) > self.k:
            info = info[:self.k]

        # 计算校验位: parity = P @ info (mod 2)
        parity = (self.P @ info.reshape(-1, 1)) % 2

        # 按列置换顺序组装码字
        codeword = np.zeros(self.n, dtype=int)
        for i in range(self.m):
            codeword[self.col_order[i]] = parity[i, 0]
        for j in range(self.k):
            codeword[self.col_order[self.m + j]] = info[j]

        return codeword


class LDPCDecoder:
    """LDPC BP译码器 (对数域)"""

    def __init__(self, H, max_iter=20, col_order=None):
        self.H = H
        self.m, self.n = H.shape
        self.max_iter = max_iter
        self.k = self.n - self.m
        self.col_order = col_order if col_order is not None else list(range(self.n))
        self._precompute_connections()

    def _precompute_connections(self):
        """预计算变量节点和校验节点的连接关系"""
        self.var_to_chk = [[] for _ in range(self.n)]
        self.chk_to_var = [[] for _ in range(self.m)]
        for i in range(self.m):
            for j in range(self.n):
                if self.H[i, j] == 1:
                    self.var_to_chk[j].append(i)
                    self.chk_to_var[i].append(j)

    def decode(self, llr_input):
        """
        LLR BP译码 (对数域)
        llr_input: 来自解调器的LLR值，shape = (n,)
        返回: 译码后的信息比特 [0, 1]
        """
        if len(llr_input) < self.n:
            llr_input = np.pad(llr_input, (0, self.n - len(llr_input)), 'constant')

        # 初始化消息
        L_q = np.zeros((self.n, self.m))  # 变量节点 → 校验节点
        L_r = np.zeros((self.m, self.n))  # 校验节点 → 变量节点

        # 初始化变量节点消息 (来自信道的LLR)
        for j in range(self.n):
            for i in self.var_to_chk[j]:
                L_q[j, i] = llr_input[j]

        for iteration in range(self.max_iter):
            # 校验节点更新
            for i in range(self.m):
                conn = self.chk_to_var[i]
                if len(conn) == 0:
                    continue
                for j in conn:
                    # 计算 prod(tanh(L_q/2)) for all j' != j
                    prod = 1.0
                    for jp in conn:
                        if jp != j:
                            prod *= np.tanh(L_q[jp, i] / 2.0)
                    # 防止数值溢出
                    prod = np.clip(prod, -0.999999, 0.999999)
                    L_r[i, j] = 2.0 * np.arctanh(prod)

            # 变量节点更新
            for j in range(self.n):
                conn = self.var_to_chk[j]
                if len(conn) == 0:
                    continue
                for i in conn:
                    total = llr_input[j]
                    for ip in conn:
                        if ip != i:
                            total += L_r[ip, j]
                    L_q[j, i] = total

            # 计算后验LLR并做硬判决
            L_posterior = np.zeros(self.n)
            for j in range(self.n):
                total = llr_input[j]
                for ip in self.var_to_chk[j]:
                    total += L_r[ip, j]
                L_posterior[j] = total

            decoded = (L_posterior < 0).astype(int)

            # 检查校验方程
            syndrome = (self.H @ decoded) % 2
            if np.all(syndrome == 0):
                break

        # 提取信息位 (col_order[m:n]位置)
        info = np.zeros(self.k, dtype=int)
        for i in range(self.k):
            info[i] = decoded[self.col_order[self.m + i]]
        return info
