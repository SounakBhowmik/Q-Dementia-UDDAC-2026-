import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml




class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class SmallResNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)

        self.layer1 = self._make_layer(32, 32, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(32, 64, num_blocks=2, stride=2)
        # self.layer3 = self._make_layer(64, 128, num_blocks=2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = []
        layers.append(BasicBlock(in_ch, out_ch, stride))
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        # x = self.layer3(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        return x  # shape: [B, 64] : with layer3 --> [B, 128]


class ClassicalHead(nn.Module):
    def __init__(self, in_features=64): # change in_features to 128 while using layer3
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 12),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(12, 1)  # logit
        )

    def forward(self, x):
        return self.fc(x)

# We shall use this head while optimizing the joint loss function
class ClassicalHeadB(nn.Module):
    def __init__(self, in_features=64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 12),
            nn.ReLU(),
            nn.Dropout(0.3),
            # nn.Linear(16, 8),
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(8, 4) ,
            nn.Linear(12, 1) # logit
        )

    def forward(self, x):
        return self.fc(x)

#====================================================#
#**************** Quantum Model *********************#
#====================================================#


def make_quantum_circuit(n_qubits):
    try:
        qdev = qml.device(
            "lightning.gpu" if torch.cuda.is_available() else "default.qubit",
            wires=n_qubits,
        )
    except Exception:
        qdev = qml.device("lightning.qubit", wires=n_qubits)

    @qml.qnode(qdev, interface="torch", diff_method="best")
    def quantum_circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    return quantum_circuit

class QuantumHead(nn.Module):
    def __init__(self, in_features=64, n_qubits=8, n_layers=2):
        super().__init__()

        self.input_layer = nn.Linear(in_features, n_qubits)

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        self.qnn = qml.qnn.TorchLayer(
            make_quantum_circuit(n_qubits),
            weight_shapes
        )

        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        x = self.input_layer(x)
        x = torch.tanh(x) * torch.pi/2
        x = self.qnn(x)
        x = x.view(-1, 1)
        return self.scale * x




class DualHeadModel(nn.Module):
    def __init__(self, n_qubits=8, n_layers=2, feature_dim=64, initialize_quantum=True):
        super().__init__()
        self.backbone = SmallResNetBackbone()   # outputs feature_dim
        self.classical_head = ClassicalHead(feature_dim)  # initially head A for pretraining
        self.quantum_head = (
            QuantumHead(feature_dim, n_qubits=n_qubits, n_layers=n_layers)
            if initialize_quantum
            else None
        )

    def forward(self, x):
        features = self.backbone(x)
        logits_c = self.classical_head(features)
        if self.quantum_head is not None:
            logits_q = self.quantum_head(features)
        else:
            logits_q = torch.zeros_like(logits_c)  # placeholder
        return logits_c, logits_q

# Test
# test_model = SmallResNetBackbone()
# X = torch.randn(1, 1, 64, 64)
# print(test_model(X).shape)
