import torch

class Matrix:
    def __init__(self, data, 
                 device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 activation=None, activation_deriv=None):
        if isinstance(data, list):
            self.data = torch.tensor(data, dtype=torch.float32, device=device)
        elif isinstance(data, torch.Tensor):
            self.data = data.float().to(device)
        else:
            raise TypeError("data must be list or torch.Tensor")
        self.device = device
        self.activation = activation
        self.activation_deriv = activation_deriv

    def __repr__(self):
        return f"Matrix(shape={self.data.shape})"
    
    @property
    def shape(self):
        return self.data.shape

    def add(self, other):
        if isinstance(other, Matrix):
            if self.data.shape == other.data.shape:
                return Matrix(self.data + other.data, device=self.device,
                              activation=self.activation, activation_deriv=self.activation_deriv)
            else:
                r_new = max(self.data.shape[0], other.data.shape[0])
                c_new = max(self.data.shape[1], other.data.shape[1])
                result = torch.zeros((r_new, c_new), dtype=self.data.dtype, device=self.device)
                result[:self.data.shape[0], :self.data.shape[1]] += self.data
                result[:other.data.shape[0], :other.data.shape[1]] += other.data
                return Matrix(result, device=self.device,
                              activation=self.activation, activation_deriv=self.activation_deriv)
        elif isinstance(other, (int, float)):
            return Matrix(self.data + other, device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        else:
            raise TypeError("Unsupported type for add")
    
    __add__ = add
    __radd__ = add

    def __sub__(self, other):
        if isinstance(other, Matrix):
            return Matrix(self.data - other.data, device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        elif isinstance(other, (int, float)):
            return Matrix(self.data - other, device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        else:
            raise TypeError("Unsupported type for sub")

    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            return Matrix(other - self.data, device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        else:
            raise TypeError("Unsupported type for rsub")

    def __mul__(self, other):
        if isinstance(other, Matrix):
            return Matrix(self.data * other.data, device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        elif isinstance(other, (int, float)):
            return Matrix(self.data * other, device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        else:
            raise TypeError("Unsupported type for mul")
    __rmul__ = __mul__

    def matmul(self, other):
        if isinstance(other, Matrix):
            return Matrix(torch.matmul(self.data, other.data), device=self.device,
                          activation=self.activation, activation_deriv=self.activation_deriv)
        else:
            raise TypeError("Matrix can only matmul with Matrix")
    __matmul__ = matmul

    def reshape(self, *shape):
        return Matrix(self.data.reshape(*shape), device=self.device,
                      activation=self.activation, activation_deriv=self.activation_deriv)

    def pad(self, pad_width, mode='constant', constant_values=0):
        import torch.nn.functional as F
        (b0,a0),(b1,a1) = pad_width
        pad_arg = (b1, a1, b0, a0)
        padded = F.pad(self.data, pad_arg, mode=mode, value=constant_values)
        return Matrix(padded, device=self.device,
                      activation=self.activation, activation_deriv=self.activation_deriv)

    @staticmethod
    def concat(mats, dim=0):
        datas = [m.data if isinstance(m, Matrix) else m for m in mats]
        out = torch.cat(datas, dim=dim)
        return Matrix(out, device=datas[0].device)

    def transpose(self):
        return Matrix(self.data.t(), device=self.device,
                      activation=self.activation, activation_deriv=self.activation_deriv)

    def determinant(self):
        if self.data.shape[0] != self.data.shape[1]:
            raise ValueError("Determinant only defined for square matrices")
        return torch.det(self.data)

    def inverse(self):
        if self.data.shape[0] != self.data.shape[1]:
            raise ValueError("Inverse only defined for square matrices")
        return Matrix(torch.inverse(self.data), device=self.device,
                      activation=self.activation, activation_deriv=self.activation_deriv)

    def activate(self, activation_func=None):
        if activation_func is None:
            return self
        activated = activation_func(self.data)
        return Matrix(activated, device=self.device,
                      activation=activation_func, activation_deriv=self.activation_deriv)

