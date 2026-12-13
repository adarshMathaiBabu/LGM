"""Autoregressive model implementation on VQ code space."""
from __future__ import annotations

import torch
from torch import nn

from lgm.models.vqgan import VQGANTrainingModule
from lgm.ops import channels_last_to_first
from lgm.types import DataBatchFloat, SequenceBatchFloatChannelsLast, SequenceBatchIndex


class RLARP(nn.Module):
    """Like LARP but with more R."""
    def __init__(self,
                 autoregressor: RARTransformer,
                 vqvae_path: str,
                 latent_image_shape: tuple[int, ...]):
        """Configure the module.
        
        Parameters:
            vqvae_path: Must be a VQGAN with `ResidualVQ`!
            Remaining: See `LARP`.
        """
        super().__init__()
        self.autoregressor = autoregressor
        vqgan = VQGANTrainingModule.load_from_checkpoint(vqvae_path)
        self.vqvae = vqgan.model.vqvae.eval()
        for param in self.vqvae.parameters():
            param.requires_grad = False
        self.latent_image_shape = latent_image_shape

    def generate(self,
                 n_samples: int,
                 prompt: SequenceBatchIndex | None = None,
                 temperature: float = 1.,
                 top_k: int | None = None) -> DataBatchFloat:
        """Generates codebook indices autoregressively and then decodes to data space.
        
        Parameters: As in `RARTransformer.generate()`.
        """
        code_indices = self.autoregressor.generate(n_samples,
                                                   prompt=prompt,
                                                   temperature=temperature,
                                                   top_k=top_k)
        code_indices = code_indices.view(-1,
                                         self.autoregressor.n_codebooks,
                                         *self.latent_image_shape)
        codes = self.vqvae.quantizer.codebook_lookup(code_indices)
        codes = channels_last_to_first(codes)
        return self.vqvae.expected_value(self.vqvae.decoder(codes))


class RARTransformer(nn.Module):
    """Like LARP but with more R."""
    def __init__(self,
                 n_codebooks: int,
                 n_outputs: int,
                 d_model: int,
                 d_feedforward: int,
                 n_heads: int,
                 n_layers: int,
                 sequence_length: int,
                 norm_first: bool = False):
        """See LARP."""
        # changes:
        # need one "head" per n_codebooks, and one output per.
        # pad n-1 to end of first codebook sequence, n-2 at end for second and 1 at start, etc. 
        # up to pad n-1 to start of last codebook sequence, and nothing at the end.
        # also need one embedding per codebook. embeddings are summed.
        # use special PAD token.
        # mask dummy predictions from cross-entropy (in training module).
        
        super().__init__()
        # + 2 vocab size for start token and PAD
        self.embeddings = nn.ModuleList(nn.Embedding(n_outputs + 2, d_model)
                                        for _ in range(n_codebooks))
        self.positional_encoding = PositionalEncoding(d_model, max_wavelen=sequence_length + n_codebooks - 1)
        transformer_layer = nn.TransformerEncoderLayer(d_model,
                                                       n_heads,
                                                       d_feedforward, 
                                                       activation=nn.functional.gelu,
                                                       batch_first=True,
                                                       norm_first=norm_first)
        self.body = nn.TransformerEncoder(transformer_layer, n_layers)
        # +1 output so it can output PAD (doesn't really matter though)
        self.output_layer = nn.Linear(d_model, (n_outputs + 1) * n_codebooks)
        self.body.apply(init_transformer)
        self.sequence_length = sequence_length
        self.n_codebooks = n_codebooks
        self.n_outputs = n_outputs  # NOT ACTUAL N_OUTPUTS LMAO!!! JUST CODEBOOK SIZE!!!

    def forward(self,
                inputs: SequenceBatchIndex,
                attention_dropout: float = 0.) -> tuple[SequenceBatchFloatChannelsLast, ...]:
        mask = nn.Transformer.generate_square_subsequent_mask(inputs.shape[2], device=inputs.device)
        if attention_dropout > 0. and self.training:
            random_values = torch.rand_like(mask)
            mask[random_values < attention_dropout] = -torch.inf

        if self.n_codebooks != inputs.shape[1]:
            raise ValueError(f"Input # of codebooks is {inputs.shape[1]} but expected is {self.n_codebooks}!")
        # shift all indices by 1 to account for start token
        embedded = self.embeddings[0](inputs[:, 0] + 1)
        for ind in range(1, self.n_codebooks):
            embedded = embedded + self.embeddings[ind](inputs[:, ind] + 1)
        pos_enc = self.positional_encoding(embedded)
        state = self.body(pos_enc, mask=mask)
        cat_outputs =  self.output_layer(state)
        # split into per-codebook outputs
        return torch.chunk(cat_outputs, chunks=self.n_codebooks, dim=-1)
    
    @torch.inference_mode
    def generate(self,
                 n_samples: int | None,
                 prompt: SequenceBatchIndex | None = None,
                 temperature: float = 1.,
                 top_k: int | None = None) -> SequenceBatchIndex:
        """See LARP.
        
        Parameters:
            prompt: NOT SUPPORTED
            Rest: LARP.
        """
        if n_samples is None and prompt is None:
            raise ValueError("One of n_samples or prompt must not be None!")

        device = next(self.parameters()).device
        if prompt is not None:
            raise ValueError("PROMPT NOT IMPLEMENTED")
            #n_samples = prompt.shape[0]
            #steps_to_generate = self.sequence_length - prompt.shape[1]
        else:
            steps_to_generate = self.sequence_length
        steps_to_generate += self.n_codebooks - 1
        # -1 because we add 1 in the forward. so 0 is reserved for start token
        previous_token = torch.stack([-1*torch.ones(n_samples, 1, dtype=torch.int64, device=device)
                                      for _ in range(self.n_codebooks)],
                                     dim=1)
        if prompt is not None:
            raise ValueError("PROMPT NOT IMPLEMENTED")
            #previous_token = torch.cat((previous_token, prompt), axis=1)
        
        for ind in range(steps_to_generate):
            next_logits = self(previous_token)#[:, -1:]
            all_new = []
            for chunk_ind, chunk in enumerate(next_logits):
                # force pad index at appropriate positions
                if ind < chunk_ind or ind >= self.sequence_length + chunk_ind:
                    random_draw = self.n_outputs * torch.ones(n_samples, 1, dtype=torch.int64, device=device)
                else:
                    # [-1:] indexing preserves the time axis, so we don't have to re-add it later (dim 1)
                    # DO NOT SAMPLE dummy pad index!! (dim 2)
                    chunk = chunk[:, -1:, :-1]
                    if temperature == 0:
                        random_draw = torch.argmax(chunk, dim=-1)
                    else:
                        chunk /= temperature
                        if top_k is not None:
                            top_k_logits, top_k_indices = torch.topk(chunk, k=top_k, sorted=False)
                            top_k_choice = torch.distributions.Categorical(logits=top_k_logits).sample()
                            random_draw = torch.gather(top_k_indices[:, 0], 1, top_k_choice)
                        else:
                            random_draw = torch.distributions.Categorical(logits=chunk).sample()

                all_new.append(random_draw)

            all_new = torch.stack(all_new, dim=1)
            previous_token = torch.cat((previous_token, all_new), axis=2)

        previous_token = previous_token[:, :, 1:]  # remove start
        # remove PAD
        previous_token = torch.stack([previous_token[:, ind, ind:ind+self.sequence_length]
                                      for ind in range(self.n_codebooks)],
                                     dim=1)
        return previous_token


class PositionalEncoding(nn.Module):
    def __init__(self,
                 d_model: int,
                 dropout: float = 0.1,
                 max_len: int = 1000,
                 max_wavelen=10000.0):
        """Classic Transformer sinusoidal positional encodings."""
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) 
                             * (-torch.log(torch.tensor(max_wavelen)) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0 ,:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self,
                x: SequenceBatchFloatChannelsLast) -> SequenceBatchFloatChannelsLast:
        x = x + self.pe[:, :x.shape[1]]
        return self.dropout(x)
    

def init_transformer(module: nn.Module):
    """Re-initialize Transfomer layers with random weights.
    
    The torch Transformer actually creates just one Transformer layer and then *copies* this
    multiple times, including weights. This means all layers start with the same initialization,
    which is a little bit weird. Thus, we manually set separate random weights for each layer.
    """
    if isinstance(module, nn.TransformerEncoderLayer):
        torch.nn.init.xavier_uniform_(module.self_attn.in_proj_weight)
        torch.nn.init.xavier_uniform_(module.self_attn.out_proj.weight)
        torch.nn.init.xavier_uniform_(module.linear1.weight)
        torch.nn.init.xavier_uniform_(module.linear2.weight)
        torch.nn.init.zeros_(module.linear1.bias)
        torch.nn.init.zeros_(module.linear2.bias)
