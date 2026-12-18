"""Caption decoders for the frozen shared visual encoder.

Two LSTM decoders with the same interface:

* :class:`ShowTellDecoder` (Show and Tell): the global feature ``pooled``
  ``[B, 512]`` initialises the LSTM state; the caption is generated from it.
* :class:`AttentionLSTMDecoder` (Show, Attend and Tell): the spatial feature
  ``layer4`` as 49 vectors ``[B, 49, 512]``; at each step additive (Bahdanau)
  attention picks a gated context vector that is fed to an ``LSTMCell``.

Interface (both decoders):

* ``forward(features, captions_in)`` with teacher forcing. ``captions_in`` is
  ``captions[:, :-1]`` (starts with ``<START>``). Returns logits
  ``[B, T, V]``; the attention decoder returns ``(logits, alphas)`` with
  ``alphas`` ``[B, T, 49]``.
* ``generate(features, max_len, start_id, end_id, beam_size)`` returns one
  list of token IDs per image: it starts with ``<START>``, ends with ``<END>``
  if one was produced, and has at most ``max_len`` IDs (the vocabulary's
  ``max_len`` also counts ``<START>`` and ``<END>``). ``beam_size=1`` is
  greedy decoding, larger values use beam search. ``length_penalty`` (alpha,
  default 0) only affects beam search: the finished beam with the best
  ``sum log p / n**alpha`` is returned, ``n`` = generated tokens after ``<START>``.

Both decoders implement ``init_state(features)`` and ``step(tokens, state)``,
and generation is shared. A state is a tuple of tensors whose first dimension
is the batch, so beams are reordered with one ``index_select`` per tensor.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .vocabulary import END_ID, PAD_ID, START_ID

State = tuple[torch.Tensor, ...]


class _CaptionDecoder(nn.Module):
    """Shared greedy and beam-search generation."""

    returns_alphas = False

    def init_state(self, features: torch.Tensor) -> State:
        raise NotImplementedError

    def step(self, tokens: torch.Tensor, state: State) -> tuple[torch.Tensor, State, torch.Tensor | None]:
        """One decoding step: ``tokens`` ``[N]`` -> ``(logits [N, V], new_state, alpha [N, P] or None)``."""
        raise NotImplementedError

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        max_len: int = 40,
        start_id: int = START_ID,
        end_id: int = END_ID,
        beam_size: int = 1,
        length_penalty: float = 0.0,
    ) -> list[list[int]]:
        if max_len < 2:
            raise ValueError("max_len must be at least 2 (<START> plus one token).")
        if beam_size < 1:
            raise ValueError("beam_size must be at least 1.")
        if length_penalty < 0:
            raise ValueError("length_penalty must be >= 0.")
        if beam_size == 1:
            return self._greedy(features, max_len, start_id, end_id)
        return [
            self._beam_search(features[i : i + 1], max_len, start_id, end_id, beam_size, length_penalty)
            for i in range(features.size(0))
        ]

    def _greedy(self, features: torch.Tensor, max_len: int, start_id: int, end_id: int) -> list[list[int]]:
        batch_size = features.size(0)
        state = self.init_state(features)
        tokens = torch.full((batch_size,), start_id, dtype=torch.long, device=features.device)
        sequences = [[start_id] for _ in range(batch_size)]
        finished = [False] * batch_size
        for _ in range(max_len - 1):
            logits, state, _ = self.step(tokens, state)
            tokens = logits.argmax(dim=-1)
            for i, token in enumerate(tokens.tolist()):
                if not finished[i]:
                    sequences[i].append(token)
                    finished[i] = token == end_id
            if all(finished):
                break
        return sequences

    def _beam_search(
        self,
        features: torch.Tensor,
        max_len: int,
        start_id: int,
        end_id: int,
        beam_size: int,
        length_penalty: float = 0.0,
    ) -> list[int]:
        """Beam search for one image (``features`` has batch size 1).

        Beams are ranked by summed log-probabilities. A beam that emits
        ``<END>`` or reaches ``max_len`` is complete; the complete beam with
        the best ``score / n**length_penalty`` is returned (``n`` = tokens
        after ``<START>``; ``length_penalty=0`` keeps the raw score).
        """
        state = self.init_state(features)
        sequences = [[start_id]]
        scores = torch.zeros(1, device=features.device)
        completed: list[tuple[float, list[int]]] = []

        for _ in range(max_len - 1):
            tokens = torch.tensor([seq[-1] for seq in sequences], device=features.device)
            logits, state, _ = self.step(tokens, state)
            total = scores.unsqueeze(1) + torch.log_softmax(logits.float(), dim=-1)  # [n, V]
            vocab_size = total.size(1)
            top_scores, top_index = total.view(-1).topk(beam_size - len(completed))

            alive_rows, alive_sequences, alive_scores = [], [], []
            for score, index in zip(top_scores.tolist(), top_index.tolist()):
                row, token = divmod(index, vocab_size)
                sequence = sequences[row] + [token]
                if token == end_id or len(sequence) == max_len:
                    completed.append((score, sequence))
                else:
                    alive_rows.append(row)
                    alive_sequences.append(sequence)
                    alive_scores.append(score)
            if not alive_sequences:
                break
            index = torch.tensor(alive_rows, device=features.device)
            state = tuple(tensor.index_select(0, index) for tensor in state)
            sequences = alive_sequences
            scores = torch.tensor(alive_scores, device=features.device)

        return max(completed, key=lambda item: item[0] / (len(item[1]) - 1) ** length_penalty)[1]


class ShowTellDecoder(_CaptionDecoder):
    """Show and Tell: ``pooled`` ``[B, 512]`` -> linear -> initial ``(h, c)`` -> LSTM."""

    def __init__(
        self,
        vocab_size: int,
        feature_dim: int = 512,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.5,
        pad_id: int = PAD_ID,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, features: torch.Tensor) -> State:
        if features.dim() != 2:
            raise ValueError(f"ShowTellDecoder expects pooled features [B, D], got {tuple(features.shape)}")
        return self.init_h(features), self.init_c(features)

    def forward(self, features: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        h, c = self.init_state(features)
        outputs, _ = self.lstm(self.embedding(captions_in), (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous()))
        return self.fc(self.dropout(outputs))

    def step(self, tokens: torch.Tensor, state: State) -> tuple[torch.Tensor, State, None]:
        h, c = state
        output, (h, c) = self.lstm(self.embedding(tokens).unsqueeze(1), (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous()))
        return self.fc(self.dropout(output.squeeze(1))), (h.squeeze(0), c.squeeze(0)), None


class AttentionLSTMDecoder(_CaptionDecoder):
    """Show, Attend and Tell with additive attention over ``[B, 49, 512]`` features."""

    returns_alphas = True

    def __init__(
        self,
        vocab_size: int,
        feature_dim: int = 512,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        attention_dim: int = 256,
        dropout: float = 0.5,
        pad_id: int = PAD_ID,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        # Additive attention: score = w^T tanh(W_f f_i + W_h h).
        self.feature_att = nn.Linear(feature_dim, attention_dim)
        self.hidden_att = nn.Linear(hidden_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        # Gate on the context vector (f_beta in the paper).
        self.f_beta = nn.Linear(hidden_dim, feature_dim)
        self.lstm_cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, features: torch.Tensor) -> State:
        if features.dim() != 3:
            raise ValueError(f"AttentionLSTMDecoder expects spatial features [B, P, D], got {tuple(features.shape)}")
        mean = features.mean(dim=1)
        # The feature projection for attention is the same at every step, so it is computed once.
        return self.init_h(mean), self.init_c(mean), features, self.feature_att(features)

    def step(self, tokens: torch.Tensor, state: State) -> tuple[torch.Tensor, State, torch.Tensor]:
        h, c, features, projected = state
        scores = self.full_att(torch.tanh(projected + self.hidden_att(h).unsqueeze(1))).squeeze(2)  # [N, P]
        alpha = torch.softmax(scores, dim=1)
        context = (features * alpha.unsqueeze(2)).sum(dim=1)  # [N, D]
        context = torch.sigmoid(self.f_beta(h)) * context
        h, c = self.lstm_cell(torch.cat([self.embedding(tokens), context], dim=1), (h, c))
        return self.fc(self.dropout(h)), (h, c, features, projected), alpha

    def forward(self, features: torch.Tensor, captions_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.init_state(features)
        logits, alphas = [], []
        for t in range(captions_in.size(1)):
            step_logits, state, alpha = self.step(captions_in[:, t], state)
            logits.append(step_logits)
            alphas.append(alpha)
        return torch.stack(logits, dim=1), torch.stack(alphas, dim=1)


class TransformerDecoder(_CaptionDecoder):
    """Transformer decoder with cross-attention over spatial visual features."""

    def __init__(
        self,
        vocab_size: int,
        feature_dim: int = 512,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 40,
        pad_id: int = PAD_ID,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.d_model = d_model
        self.max_len = max_len

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id,
        )

        self.position_embedding = nn.Embedding(max_len, d_model)

        self.visual_projection = nn.Linear(feature_dim, d_model)

        # Positional embeddings for the 7x7 visual feature grid.
        self.visual_position_embedding = nn.Embedding(49, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.transformer = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, vocab_size)

    def _causal_mask(
        self,
        sequence_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Prevent each position from attending to future positions."""
        return torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    def _embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Token embeddings + positional embeddings."""
        batch_size, sequence_length = tokens.shape

        if sequence_length > self.max_len:
            raise ValueError(
                f"Caption length {sequence_length} exceeds max_len={self.max_len}"
            )

        positions = torch.arange(
            sequence_length,
            device=tokens.device,
        ).unsqueeze(0).expand(batch_size, -1)

        embeddings = self.embedding(tokens) * (self.d_model ** 0.5)
        embeddings = embeddings + self.position_embedding(positions)

        return self.dropout(embeddings)

    def init_state(self, features: torch.Tensor) -> State:
        """Prepare visual memory and an empty generated-token prefix."""
        if features.dim() != 3:
            raise ValueError(
                "TransformerDecoder expects spatial features [B, P, D], "
                f"got {tuple(features.shape)}"
            )

        if features.size(1) != 49:
            raise ValueError(
                f"Expected 49 visual patches, got {features.size(1)}"
            )

        batch_size = features.size(0)
        device = features.device

        visual_positions = torch.arange(49, device=device).unsqueeze(0)

        memory = self.visual_projection(features)
        memory = memory + self.visual_position_embedding(visual_positions)

        prefix = torch.empty(
            batch_size,
            0,
            dtype=torch.long,
            device=device,
        )

        return memory, prefix

    def forward(
        self,
        features: torch.Tensor,
        captions_in: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced decoding. Returns logits [B, T, V]."""
        memory, _ = self.init_state(features)

        target_embeddings = self._embed_tokens(captions_in)

        causal_mask = self._causal_mask(
            captions_in.size(1),
            captions_in.device,
        )

        padding_mask = captions_in.eq(self.pad_id)

        output = self.transformer(
            tgt=target_embeddings,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )

        return self.fc(self.dropout(output))

    def step(
        self,
        tokens: torch.Tensor,
        state: State,
    ) -> tuple[torch.Tensor, State, None]:
        """Generate the next token using the complete generated prefix."""
        memory, prefix = state

        prefix = torch.cat(
            [prefix, tokens.unsqueeze(1)],
            dim=1,
        )

        target_embeddings = self._embed_tokens(prefix)

        causal_mask = self._causal_mask(
            prefix.size(1),
            prefix.device,
        )

        padding_mask = prefix.eq(self.pad_id)

        output = self.transformer(
            tgt=target_embeddings,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )

        logits = self.fc(self.dropout(output[:, -1, :]))

        return logits, (memory, prefix), None

DECODERS = {
    "show_tell": ShowTellDecoder,
    "attention": AttentionLSTMDecoder,
    "transformer": TransformerDecoder,
    }
