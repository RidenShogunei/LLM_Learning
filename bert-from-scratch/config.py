"""
BERT模型配置文件

定义不同规模的BERT模型配置
"""

from bert.model import BertConfig


# BERT-Base配置
BERT_BASE_CONFIG = BertConfig(
    vocab_size=30522,
    d_model=768,
    num_layers=12,
    num_heads=12,
    d_ff=3072,
    max_position_embeddings=512,
    type_vocab_size=2,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    initializer_range=0.02,
    layer_norm_eps=1e-12,
)

# BERT-Large配置
BERT_LARGE_CONFIG = BertConfig(
    vocab_size=30522,
    d_model=1024,
    num_layers=24,
    num_heads=16,
    d_ff=4096,
    max_position_embeddings=512,
    type_vocab_size=2,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    initializer_range=0.02,
    layer_norm_eps=1e-12,
)

# BERT-Small配置（用于快速实验）
BERT_SMALL_CONFIG = BertConfig(
    vocab_size=10000,
    d_model=256,
    num_layers=6,
    num_heads=8,
    d_ff=1024,
    max_position_embeddings=512,
    type_vocab_size=2,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    initializer_range=0.02,
    layer_norm_eps=1e-12,
)

# BERT-Tiny配置（用于演示和测试）
BERT_TINY_CONFIG = BertConfig(
    vocab_size=1005,  # 1000个普通词 + 5个特殊token
    d_model=128,
    num_layers=2,
    num_heads=8,
    d_ff=512,
    max_position_embeddings=512,
    type_vocab_size=2,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    initializer_range=0.02,
    layer_norm_eps=1e-12,
)

# 训练配置
TRAINING_CONFIG = {
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "warmup_steps": 10000,
    "max_grad_norm": 1.0,
    "batch_size": 32,
    "accumulation_steps": 1,
    "num_epochs": 3,
    "eval_steps": 1000,
    "save_steps": 5000,
    "mlm_probability": 0.15,
}

# 数据配置
DATA_CONFIG = {
    "max_length": 512,
    "pad_token_id": 0,
    "unk_token_id": 1,
    "cls_token_id": 2,
    "sep_token_id": 3,
    "mask_token_id": 4,
}

# 模型配置映射
MODEL_CONFIGS = {
    "bert-tiny": BERT_TINY_CONFIG,
    "bert-small": BERT_SMALL_CONFIG,
    "bert-base": BERT_BASE_CONFIG,
    "bert-large": BERT_LARGE_CONFIG,
}


def get_config(model_name: str = "bert-tiny") -> BertConfig:
    """获取指定模型的配置
    
    Args:
        model_name: 模型名称
        
    Returns:
        BERT配置对象
    """
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"不支持的模型: {model_name}. 支持的模型: {list(MODEL_CONFIGS.keys())}")
    
    return MODEL_CONFIGS[model_name]


def print_config(config: BertConfig, model_name: str = ""):
    """打印配置信息
    
    Args:
        config: BERT配置对象
        model_name: 模型名称
    """
    print(f"\n{model_name} 模型配置:")
    print(f"  词汇表大小: {config.vocab_size:,}")
    print(f"  模型维度: {config.d_model}")
    print(f"  编码器层数: {config.num_layers}")
    print(f"  注意力头数: {config.num_heads}")
    print(f"  前馈网络维度: {config.d_ff:,}")
    print(f"  最大位置编码: {config.max_position_embeddings}")
    print(f"  隐藏层dropout: {config.hidden_dropout_prob}")
    print(f"  注意力dropout: {config.attention_probs_dropout_prob}")
    
    # 计算参数量
    total_params = (
        config.vocab_size * config.d_model +  # token embedding
        config.max_position_embeddings * config.d_model +  # position embedding
        config.type_vocab_size * config.d_model +  # segment embedding
        config.num_layers * (
            4 * config.d_model * config.d_model +  # Q, K, V, O projections
            config.d_model * config.d_ff +  # FFN input projection
            config.d_ff * config.d_model +  # FFN output projection
            2 * config.d_model  # LayerNorm parameters
        ) +
        config.d_model * config.d_model  # pooler
    )
    print(f"  估算参数量: {total_params:,}")


if __name__ == "__main__":
    # 打印所有配置
    for name, config in MODEL_CONFIGS.items():
        print_config(config, name)
