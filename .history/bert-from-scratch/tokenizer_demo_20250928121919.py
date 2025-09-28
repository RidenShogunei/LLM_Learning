"""
分词器详细演示

展示分词器如何将文本转换为模型可以处理的数字ID
"""

from bert.utils import BertTokenizer
import torch


def demo_tokenizer_workflow():
    """演示分词器的完整工作流程"""
    
    print("🔤 分词器工作流程演示")
    print("="*50)
    
    # 1. 创建词汇表
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",  # 特殊token
        "hello", "world", "i", "am", "learning", "bert",  # 英文单词
        "你好", "世界", "我", "在", "学习"  # 中文词汇
    ]
    
    print(f"📚 词汇表大小: {len(vocab)}")
    print(f"词汇表: {vocab}")
    
    # 2. 创建分词器
    tokenizer = BertTokenizer(vocab)
    
    print(f"\n🔍 特殊Token ID:")
    print(f"  [CLS]: {tokenizer.cls_token_id}")
    print(f"  [SEP]: {tokenizer.sep_token_id}")
    print(f"  [PAD]: {tokenizer.pad_token_id}")
    print(f"  [UNK]: {tokenizer.unk_token_id}")
    print(f"  [MASK]: {tokenizer.mask_token_id}")
    
    # 3. 演示单个句子处理
    print("\n📝 单个句子处理:")
    text = "Hello world I am learning BERT"
    
    print(f"原始文本: '{text}'")
    
    # 步骤1: 分词
    tokens = tokenizer.tokenize(text)
    print(f"分词结果: {tokens}")
    
    # 步骤2: 转换为ID
    token_ids = []
    for token in tokens:
        token_id = tokenizer.token_to_id.get(token, tokenizer.unk_token_id)
        token_ids.append(token_id)
        print(f"  '{token}' -> {token_id}")
    
    print(f"Token IDs: {token_ids}")
    
    # 步骤3: 添加特殊token
    final_ids = [tokenizer.cls_token_id] + token_ids + [tokenizer.sep_token_id]
    print(f"添加特殊token后: {final_ids}")
    
    # 步骤4: 填充到固定长度
    max_length = 20
    if len(final_ids) < max_length:
        final_ids.extend([tokenizer.pad_token_id] * (max_length - len(final_ids)))
    else:
        final_ids = final_ids[:max_length]
    
    print(f"填充后 (长度{max_length}): {final_ids}")
    
    # 步骤5: 创建attention mask
    attention_mask = [1 if token_id != tokenizer.pad_token_id else 0 for token_id in final_ids]
    print(f"Attention Mask: {attention_mask}")
    
    return tokenizer


def demo_encoding_methods():
    """演示不同的编码方法"""
    
    print("\n\n🔧 编码方法演示")
    print("="*50)
    
    # 创建分词器
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "i", "am", "learning"]
    tokenizer = BertTokenizer(vocab)
    
    # 1. 单个句子编码
    print("1️⃣ 单个句子编码:")
    text = "Hello world"
    result = tokenizer.encode(text, max_length=10)
    
    print(f"输入: '{text}'")
    print(f"input_ids: {result['input_ids']}")
    print(f"attention_mask: {result['attention_mask']}")
    print(f"token_type_ids: {result['token_type_ids']}")
    
    # 2. 句子对编码
    print("\n2️⃣ 句子对编码 (用于NSP任务):")
    text_a = "Hello world"
    text_b = "I am learning"
    result = tokenizer.encode_pair(text_a, text_b, max_length=15)
    
    print(f"句子A: '{text_a}'")
    print(f"句子B: '{text_b}'")
    print(f"input_ids: {result['input_ids']}")
    print(f"token_type_ids: {result['token_type_ids']}")  # 0表示句子A，1表示句子B
    
    # 解码演示
    print("\n3️⃣ 解码演示:")
    print("从Token ID解码回文本:")
    for i, token_id in enumerate(result['input_ids']):
        if token_id in tokenizer.id_to_token:
            token = tokenizer.id_to_token[token_id]
            print(f"  位置{i}: {token_id} -> '{token}'")


def demo_mlm_masking():
    """演示MLM掩码机制"""
    
    print("\n\n🎭 MLM掩码演示")
    print("="*50)
    
    from bert.utils import mask_tokens_for_mlm
    
    # 创建分词器
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "i", "am", "learning", "bert"]
    tokenizer = BertTokenizer(vocab)
    
    # 创建输入
    text = "Hello world I am learning BERT"
    encoded = tokenizer.encode(text, max_length=15)
    input_ids = torch.tensor(encoded['input_ids']).unsqueeze(0)  # 添加batch维度
    
    print(f"原始输入: '{text}'")
    print(f"原始IDs: {input_ids[0].tolist()}")
    
    # 应用MLM掩码
    masked_ids, mask_indices = mask_tokens_for_mlm(input_ids, tokenizer, mlm_probability=0.3)
    
    print(f"\n掩码后IDs: {masked_ids[0].tolist()}")
    print(f"掩码位置: {mask_indices[0].tolist()}")
    
    # 显示哪些token被掩码了
    print(f"\n被掩码的token:")
    for i, (original_id, masked_id, is_masked) in enumerate(zip(
        input_ids[0].tolist(), 
        masked_ids[0].tolist(), 
        mask_indices[0].tolist()
    )):
        if is_masked:
            original_token = tokenizer.id_to_token.get(original_id, f"ID_{original_id}")
            masked_token = tokenizer.id_to_token.get(masked_id, f"ID_{masked_id}")
            print(f"  位置{i}: '{original_token}' -> '{masked_token}'")


def demo_tokenizer_importance():
    """演示分词器的重要性"""
    
    print("\n\n💡 分词器的重要性")
    print("="*50)
    
    print("🎯 分词器的作用:")
    print("1. 文本预处理: 将自然语言转换为数字")
    print("2. 词汇表管理: 统一处理已知和未知词汇")
    print("3. 特殊Token: 处理模型需要的特殊标记")
    print("4. 序列标准化: 统一长度，便于批处理")
    
    print("\n🔍 实际BERT vs 我们的简化版本:")
    print("实际BERT分词器:")
    print("  - 使用WordPiece分词")
    print("  - 处理子词单元 (subword units)")
    print("  - 支持多语言")
    print("  - 处理未知词")
    
    print("\n我们的简化版本:")
    print("  - 按空格分词")
    print("  - 处理完整单词")
    print("  - 适合演示和学习")
    
    print("\n📊 分词质量对比:")
    print("文本: 'unhappiness'")
    print("简化版: ['unhappiness'] (1个token)")
    print("WordPiece: ['un', '##happy', '##ness'] (3个子词)")
    print("优势: WordPiece能更好地处理未知词和词形变化")


def demo_practical_usage():
    """演示实际使用场景"""
    
    print("\n\n🚀 实际使用场景")
    print("="*50)
    
    # 创建分词器
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "i", "am", "learning", "bert", "today"]
    tokenizer = BertTokenizer(vocab)
    
    # 场景1: 批量处理
    print("1️⃣ 批量处理:")
    texts = ["Hello world", "I am learning", "BERT is great"]
    
    batch_input_ids = []
    batch_attention_masks = []
    
    for text in texts:
        encoded = tokenizer.encode(text, max_length=10)
        batch_input_ids.append(encoded['input_ids'])
        batch_attention_masks.append(encoded['attention_mask'])
    
    batch_input_ids = torch.tensor(batch_input_ids)
    batch_attention_masks = torch.tensor(batch_attention_masks)
    
    print(f"批量input_ids形状: {batch_input_ids.shape}")
    print(f"批量attention_mask形状: {batch_attention_masks.shape}")
    
    # 场景2: 处理未知词
    print("\n2️⃣ 处理未知词:")
    unknown_text = "This is an unknown word: xyzabc"
    encoded = tokenizer.encode(unknown_text, max_length=15)
    
    print(f"包含未知词的文本: '{unknown_text}'")
    print(f"编码结果: {encoded['input_ids']}")
    
    # 显示哪些是未知词
    for i, token_id in enumerate(encoded['input_ids']):
        if token_id == tokenizer.unk_token_id:
            print(f"  位置{i}: 未知词被替换为[UNK]")
    
    # 场景3: 不同长度的处理
    print("\n3️⃣ 不同长度处理:")
    short_text = "Hi"
    long_text = "This is a very long sentence that will be truncated"
    
    short_encoded = tokenizer.encode(short_text, max_length=10)
    long_encoded = tokenizer.encode(long_text, max_length=10)
    
    print(f"短文本: '{short_text}'")
    print(f"编码: {short_encoded['input_ids']}")
    print(f"注意: 被填充到长度10")
    
    print(f"\n长文本: '{long_text}'")
    print(f"编码: {long_encoded['input_ids']}")
    print(f"注意: 被截断到长度10")


def main():
    """主函数"""
    print("🎓 BERT分词器深度解析")
    
    # 演示各个功能
    tokenizer = demo_tokenizer_workflow()
    demo_encoding_methods()
    demo_mlm_masking()
    demo_tokenizer_importance()
    demo_practical_usage()
    
    print("\n\n🎉 总结:")
    print("分词器的核心作用:")
    print("✅ 文本 -> Token列表")
    print("✅ Token -> Token ID")
    print("✅ 添加特殊Token ([CLS], [SEP], [PAD])")
    print("✅ 统一序列长度")
    print("✅ 处理未知词")
    print("✅ 支持批量处理")
    
    print("\n💡 关键理解:")
    print("- 分词器是文本和模型之间的桥梁")
    print("- 它将人类可读的文本转换为模型可处理的数字")
    print("- 特殊Token帮助模型理解文本结构")
    print("- 填充和截断确保批处理的效率")


if __name__ == "__main__":
    main()
