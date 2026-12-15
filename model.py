"""
Sıfırdan PyTorch ile Yazılım Hata Tahmini (Software Defect Prediction) YSA Mimarisi.
Hazır MLPClassifier veya önceden eğitilmiş (pretrained) model kullanılmamıştır.
"""

from typing import List
import torch
import torch.nn as nn


class DefectMLP(nn.Module):
    """
    Yazılım modüllerinin statik kod metriklerinden hata riski tahmini yapan
    esnek Çok Katmanlı Algılayıcı (MLP) mimarisi.

    Her gizli katmanda sırasıyla:
        Linear -> (Opsiyonel BatchNorm1d) -> ReLU -> (Opsiyonel Dropout)
    Çıkış katmanında tek bir logit üreten Linear(son_gizli, 1) bulunur.
    BCEWithLogitsLoss ile doğrudan kullanıma uygundur.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        dropout_rate: float = 0.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims en az bir gizli katman içermelidir.")

        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.dropout_rate = float(dropout_rate)
        self.use_batchnorm = bool(use_batchnorm)

        layers: List[nn.Module] = []
        prev_dim = input_dim

        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if self.use_batchnorm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if self.dropout_rate > 0.0:
                layers.append(nn.Dropout(p=self.dropout_rate))
            prev_dim = h_dim

        # İkili sınıflandırma için ham logit çıkışı
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """ReLU katmanları için Kaiming (He), çıkış katmanı için Xavier başlatması."""
        linear_layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for idx, module in enumerate(linear_layers):
            if idx < len(linear_layers) - 1:
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """İleri yayılım (forward pass). Çıkış boyutu: (batch_size,)"""
        return self.network(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Modeldeki toplam eğitilebilir parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_architecture_summary(model: DefectMLP) -> str:
    """Model katmanlarını ve toplam parametre sayısını okunabilir metin olarak döndürür."""
    lines = [
        f"DefectMLP Mimarisi (Giriş Boyutu: {model.input_dim})",
        "-" * 55,
    ]
    for idx, layer in enumerate(model.network):
        lines.append(f"  ({idx}) {layer}")
    lines.append("-" * 55)
    lines.append(f"Toplam Eğitilebilir Parametre Sayısı: {count_parameters(model):,}")
    return "\n".join(lines)
