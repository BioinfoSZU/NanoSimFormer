import torch.nn as nn
import torchtune
import torchtune.models.llama3_1
from typing import Optional


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        padding_idx: Optional[int] = 0,
        decoder_dim=512,
        output_dim=None,
        decoder_max_seq_len=500,
        num_layers=12,
        norm_eps=1e-05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_embeddings = nn.Embedding(num_embeddings=vocab_size, embedding_dim=decoder_dim, padding_idx=padding_idx)

        self.decoder_max_seq_len = decoder_max_seq_len
        self.num_layers = num_layers
        self.decoder_layers = nn.ModuleList([
            torchtune.modules.TransformerSelfAttentionLayer(
                attn=torchtune.modules.MultiHeadAttention(
                    embed_dim=decoder_dim,
                    num_heads=8,
                    num_kv_heads=8,
                    head_dim=64,
                    q_proj=nn.Linear(decoder_dim, decoder_dim, bias=False),
                    k_proj=nn.Linear(decoder_dim, decoder_dim, bias=False),
                    v_proj=nn.Linear(decoder_dim, decoder_dim, bias=False),
                    output_proj=nn.Linear(decoder_dim, decoder_dim, bias=False),
                    pos_embeddings=torchtune.models.llama3_1._position_embeddings.Llama3ScaledRoPE(
                        64, max_seq_len=decoder_max_seq_len, base=10000, scale_factor=8,
                    ),
                    q_norm=None,
                    k_norm=None,
                    max_seq_len=decoder_max_seq_len,
                    is_causal=False,
                    attn_dropout=0.0,
                ),
                mlp=torchtune.modules.FeedForward(
                    gate_proj=nn.Linear(decoder_dim, 2048),
                    down_proj=nn.Linear(2048, decoder_dim),
                    up_proj=nn.Linear(decoder_dim, 2048),
                ),
                sa_norm=torchtune.modules.RMSNorm(decoder_dim, eps=norm_eps),
                mlp_norm=torchtune.modules.RMSNorm(decoder_dim, eps=norm_eps),
            )
            for _ in range(num_layers)
        ])
        self.final_norm = torchtune.modules.RMSNorm(decoder_dim, eps=norm_eps)
        self.output_layer = nn.Linear(decoder_dim, output_dim if output_dim is not None else decoder_dim)

    def forward(self, targets, mask):
        h = self.tok_embeddings(targets)
        for i, layer in enumerate(self.decoder_layers):
            h = layer(
                h,
                mask=mask,
            )
        h = self.output_layer(self.final_norm(h)).contiguous()
        return h


class Model(nn.Module):
    def __init__(
        self,
        dim,
        m_type="",
        enc_layers=12,
    ):
        super().__init__()
        self.seq_encoder = SequenceEncoder(
            vocab_size=5,
            padding_idx=0,
            decoder_dim=dim,
            output_dim=None,
            decoder_max_seq_len=1024,
            num_layers=enc_layers,
        )
        self.mean_predictor = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )
        self.noise_predictor = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
            nn.Softplus(),  # ensures positive output
        )
