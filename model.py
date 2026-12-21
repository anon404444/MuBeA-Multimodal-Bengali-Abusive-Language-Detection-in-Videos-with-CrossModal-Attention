import torch
import torch.nn as nn
from transformers import TimesformerModel, WhisperModel

from additional_modules import Conv1d_fc, FC_head, LSTM_fc


class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(CrossModalAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attn_mask=None):
        attn_output, _ = self.multihead_attn(query, key, value, attn_mask=attn_mask)
        output = self.layer_norm(query + self.dropout(attn_output))
        return output


class Multimodal_LLM(nn.Module):
    def __init__(self, batch_size, config, tokenizer, adapter_llm):
        super(Multimodal_LLM, self).__init__()

        self.config = config
        self.batch_size = batch_size
        self.tokenizer = tokenizer

        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "right"

        self.output_seq_len = min(
            self.config.image_seq_len,
            self.config.audio_seq_len,
            self.config.video_seq_len,
            self.config.min_mm_seq_len,
        )

        # Modality encoders
        self.video_encoder = TimesformerModel.from_pretrained(config.video_encoder)
        self.audio_encoder = WhisperModel.from_pretrained(config.audio_encoder).encoder
        self.adapter_llm = adapter_llm

        if self.config.lstm_or_conv:
            self.transform_audio_to_hidden = LSTM_fc(
                input_size=self.config.audio_dim,
                hidden_size=self.config.audio_dim,
                num_layers=self.config.lstm_num_layers,
                output_seq_len=self.output_seq_len,
                output_size=self.config.llm_embed_dim,
            )
            self.transform_video_to_hidden = LSTM_fc(
                input_size=self.config.video_dim,
                hidden_size=self.config.video_dim,
                num_layers=self.config.lstm_num_layers,
                output_seq_len=self.output_seq_len,
                output_size=self.config.llm_embed_dim,
            )
        else:
            self.transform_audio_to_hidden = Conv1d_fc(
                encoder_embed_dim=self.config.audio_dim,
                llm_embed_dim=self.config.llm_embed_dim,
                kernel_size=self.config.audio_conv_kernel,
                stride=self.config.audio_conv_stride,
                padding=self.config.audio_conv_padding,
            )
            self.transform_video_to_hidden = Conv1d_fc(
                encoder_embed_dim=self.config.video_dim,
                llm_embed_dim=self.config.llm_embed_dim,
                kernel_size=self.config.video_conv_kernel,
                stride=self.config.video_conv_stride,
                padding=self.config.video_conv_padding,
            )

        # Cross-modal attention
        self.video_to_audio_attention = CrossModalAttention(
            embed_dim=self.config.llm_embed_dim,
            num_heads=self.config.attention_heads,
            dropout=self.config.attn_dropout,
        )
        self.audio_to_video_attention = CrossModalAttention(
            embed_dim=self.config.llm_embed_dim,
            num_heads=self.config.attention_heads,
            dropout=self.config.attn_dropout,
        )

        # Self-attention for each modality
        self.video_self_attention = CrossModalAttention(
            embed_dim=self.config.llm_embed_dim,
            num_heads=self.config.attention_heads,
            dropout=self.config.attn_dropout,
        )
        self.audio_self_attention = CrossModalAttention(
            embed_dim=self.config.llm_embed_dim,
            num_heads=self.config.attention_heads,
            dropout=self.config.attn_dropout,
        )

        # Fusion layer to combine cross-modal representations
        self.fusion_layer = nn.Linear(
            self.config.llm_embed_dim * 2, self.config.llm_embed_dim
        )
        self.fusion_activation = nn.ReLU()

        self.abusive_head = FC_head(
            num_classes=2,
            hidden_dim=64,
            llm_embed_dim=self.config.llm_output_dim,
            add_pooling=self.config.add_pooling,
        )

        self.criterion_abusive = nn.CrossEntropyLoss()

    def forward(self, inputs):
        batch_size = inputs["abusive"].shape[0]
        device = self.config.device

        # Special token IDs
        bos = torch.ones([batch_size, 1], dtype=torch.int64, device=device) * self.tokenizer.bos_token_id
        sep = torch.ones([batch_size, 1], dtype=torch.int64, device=device) * self.tokenizer.eos_token_id
        eos = torch.ones([batch_size, 1], dtype=torch.int64, device=device) * self.tokenizer.eos_token_id

        # Attention masks
        attention_mask_bos = torch.ones([batch_size, 1], dtype=torch.int64, device=device)
        attention_mask_multimodal = torch.ones(
            [batch_size, self.output_seq_len + 1], dtype=torch.int64, device=device
        )
        attention_mask_eos = torch.zeros([batch_size, 1], dtype=torch.int64, device=device)

        # Token type IDs
        token_type_ids_bos = torch.zeros([batch_size, 1], dtype=torch.int64, device=device)
        token_type_ids_multimodal = torch.zeros(
            [batch_size, self.output_seq_len + 1], dtype=torch.int64, device=device
        )
        token_type_ids_eos = torch.ones([batch_size, 1], dtype=torch.int64, device=device)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        token_type_ids = inputs["token_type_ids"]

        embed_tokens = self.adapter_llm.get_input_embeddings()
        text_embeds = embed_tokens(input_ids)

        # Multimodal feature extraction
        video_encoder_out = self.video_encoder(inputs["video"])
        audio_encoder_out = self.audio_encoder(inputs["audio"])

        video_features = self.transform_video_to_hidden(video_encoder_out.last_hidden_state)
        audio_features = self.transform_audio_to_hidden(audio_encoder_out.last_hidden_state)

        # Self-attention per modality
        video_self_attended = self.video_self_attention(
            video_features, video_features, video_features
        )
        audio_self_attended = self.audio_self_attention(
            audio_features, audio_features, audio_features
        )

        # Cross-modal attention
        video_cross_attended = self.video_to_audio_attention(
            query=video_self_attended,
            key=audio_self_attended,
            value=audio_self_attended,
        )
        audio_cross_attended = self.audio_to_video_attention(
            query=audio_self_attended,
            key=video_self_attended,
            value=video_self_attended,
        )

        # Concatenate and fuse cross-modal representations
        crossmodal_features = torch.cat(
            [video_cross_attended, audio_cross_attended], dim=-1
        )
        fused_features = self.fusion_activation(self.fusion_layer(crossmodal_features))

        bos_embeds = embed_tokens(bos)
        sep_embeds = embed_tokens(sep)
        eos_embeds = embed_tokens(eos)

        text_embeds = torch.cat(
            [bos_embeds, fused_features, sep_embeds, text_embeds, eos_embeds], dim=1
        )
        attention_mask = torch.cat(
            [attention_mask_bos, attention_mask_multimodal, attention_mask, attention_mask_eos],
            dim=1,
        )
        token_type_ids = torch.cat(
            [token_type_ids_bos, token_type_ids_multimodal, token_type_ids, token_type_ids_eos],
            dim=1,
        )

        llm_outputs = self.adapter_llm(
            inputs_embeds=text_embeds, attention_mask=attention_mask
        ).last_hidden_state

        outputs = {}
        flag = False

        if self.config.abusive_bool:
            abusive_logits = self.abusive_head(llm_outputs)
            outputs["abusive"] = abusive_logits
            if not flag:
                outputs["loss"] = self.criterion_abusive(abusive_logits, inputs["abusive"])
                flag = True

        return outputs
