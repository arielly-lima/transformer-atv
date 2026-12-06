"""Um Transformer pequeno, do zero, para o abM.

Você implementa três partes, marcadas com TODO:

  1. codificacao_posicional   (a codificação senoidal de posição)
  2. AtencaoMultiCabeca.forward (atenção com várias cabeças)
  3. BlocoEncoder.forward      (o bloco do encoder, com pré-normalização)

Regras:
  - Não use nn.MultiheadAttention, nn.TransformerEncoder(Layer) nem
    F.scaled_dot_product_attention. Os testes conferem.
  - Não mude nada fora dos TODO: nomes, assinaturas e o __init__ são usados pelos
    testes e pelo notebook.

Rode os testes com:  python -m pytest testes -q
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def codificacao_posicional(comprimento: int, d_modelo: int) -> torch.Tensor:
    """Codificação de posição senoidal (Vaswani et al., 2017).

    Devolve um tensor (comprimento, d_modelo) com

        PE[pos, 2i]     = sin(pos / 10000^(2i / d_modelo))
        PE[pos, 2i + 1] = cos(pos / 10000^(2i / d_modelo))

    para pos = 0, 1, ..., comprimento - 1 e i = 0, 1, ..., d_modelo/2 - 1.
    d_modelo é sempre par.
    """
    posicoes = torch.arange(comprimento, dtype=torch.float32).unsqueeze(1)
    
    # Denominadores: formato (d_modelo / 2,)
    indices_pares = torch.arange(0, d_modelo, 2, dtype=torch.float32)
    denominadores = 10000 ** (indices_pares / d_modelo)

    angulos = posicoes / denominadores

    pe = torch.zeros(comprimento, d_modelo)
    pe[:, 0::2] = torch.sin(angulos)  # Colunas pares
    pe[:, 1::2] = torch.cos(angulos)  # Colunas ímpares

    return pe


class AtencaoMultiCabeca(nn.Module):
    """Autoatenção com várias cabeças, sem máscara.

    Entrada x: (lote, T, d_modelo).
    Saída: (y, pesos), com y (lote, T, d_modelo) e pesos (lote, n_cabecas, T, T).
    pesos[b, h, i, j] é quanto a posição i (consulta) olha para a posição j (chave)
    na cabeça h; cada linha soma 1.
    """

    def __init__(self, d_modelo: int, n_cabecas: int):
        super().__init__()
        assert d_modelo % n_cabecas == 0, "d_modelo precisa ser múltiplo de n_cabecas"
        self.d_modelo = d_modelo
        self.n_cabecas = n_cabecas
        self.d_cabeca = d_modelo // n_cabecas
        self.Wq = nn.Linear(d_modelo, d_modelo)
        self.Wk = nn.Linear(d_modelo, d_modelo)
        self.Wv = nn.Linear(d_modelo, d_modelo)
        self.Wo = nn.Linear(d_modelo, d_modelo)

    def forward(self, x: torch.Tensor):

        lote, T, _ = x.shape

    # 1. Projeta a entrada em consultas, chaves e valores.
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

    # 2. Divide as dimensões entre as cabeças.
    # (lote, T, d_modelo) → (lote, n_cabecas, T, d_cabeca)
        Q = Q.reshape(lote, T, self.n_cabecas, self.d_cabeca).transpose(1, 2)
        K = K.reshape(lote, T, self.n_cabecas, self.d_cabeca).transpose(1, 2)
        V = V.reshape(lote, T, self.n_cabecas, self.d_cabeca).transpose(1, 2)

    # 3. Calcula uma nota para cada par de posições.
    # Transpõe apenas as duas últimas dimensões de K.
        notas = (Q @ K.transpose(-2, -1)) / (self.d_cabeca ** 0.5)

    # 4. Converte notas em pesos; cada linha soma 1.
        pesos = torch.softmax(notas, dim=-1)

    # 5. Cada posição recebe uma média ponderada dos valores.
        contexto = pesos @ V
    # contexto: (lote, n_cabecas, T, d_cabeca)

    # Reúne as cabeças, mantendo juntas as dimensões de cada posição.
        contexto = contexto.transpose(1, 2).reshape(lote, T, self.d_modelo)

        y = self.Wo(contexto)

        return y, pesos


class BlocoEncoder(nn.Module):
    """Um bloco do encoder com pré-normalização:

        x = x + atencao(norm1(x))
        x = x + ff(norm2(x))

    Devolve (x, pesos_da_atencao).
    """

    def __init__(self, d_modelo: int, n_cabecas: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_modelo)
        self.atencao = AtencaoMultiCabeca(d_modelo, n_cabecas)
        self.norm2 = nn.LayerNorm(d_modelo)
        self.ff = nn.Sequential(
            nn.Linear(d_modelo, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_modelo),
        )

    def forward(self, x: torch.Tensor):
        # Normaliza antes da atenção e soma sua saída à entrada.
        saida_atencao, pesos = self.atencao(self.norm1(x))
        x = x + saida_atencao

        # Normaliza antes da rede feed-forward e soma sua saída.
        x = x + self.ff(self.norm2(x))

        return x, pesos


class TransformerAbM(nn.Module):
    """O modelo completo (já pronto).

    embedding + escala_posicao * codificação de posição -> n_camadas blocos ->
    LayerNorm -> lê o vetor na posição do M -> camada linear com n_classes saídas.

    Com escala_posicao = 0 o modelo não recebe nenhuma informação de posição.
    """

    def __init__(self, vocab: int, n_classes: int, id_m: int, d_modelo: int = 32,
                 n_cabecas: int = 2, n_camadas: int = 2, d_ff: int = 64,
                 escala_posicao: float = 1.0, comprimento_max: int = 64):
        super().__init__()
        self.id_m = id_m
        self.escala_posicao = escala_posicao
        self.embedding = nn.Embedding(vocab, d_modelo)
        self.register_buffer("pe", codificacao_posicional(comprimento_max, d_modelo))
        self.blocos = nn.ModuleList(
            [BlocoEncoder(d_modelo, n_cabecas, d_ff) for _ in range(n_camadas)]
        )
        self.norm = nn.LayerNorm(d_modelo)
        self.saida = nn.Linear(d_modelo, n_classes)

    def forward(self, x: torch.Tensor, devolver_atencao: bool = False):
        T = x.shape[1]
        h = self.embedding(x) + self.escala_posicao * self.pe[:T]
        mapas = []
        for bloco in self.blocos:
            h, pesos = bloco(h)
            mapas.append(pesos)
        h = self.norm(h)
        pos_m = (x == self.id_m).float().argmax(dim=1)
        logits = self.saida(h[torch.arange(len(x)), pos_m])
        if devolver_atencao:
            return logits, mapas
        return logits
