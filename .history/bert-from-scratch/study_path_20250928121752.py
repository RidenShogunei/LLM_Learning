"""
BERT学习路径指导脚本

按照推荐顺序引导学习，提供学习提示和练习
"""

import os
import sys

def print_header(title):
    print("\n" + "="*60)
    print(f"🎯 {title}")
    print("="*60)

def print_step(step_num, title, file_path, description):
    print(f"\n📚 第{step_num}步: {title}")
    print(f"📁 文件: {file_path}")
    print(f"💡 重点: {description}")
    
    if os.path.exists(file_path):
        print("✅ 文件存在")
    else:
        print("❌ 文件不存在")

def show_learning_path():
    """显示完整的学习路径"""
    
    print_header("BERT代码学习路径指南")
    
    print("🎯 学习目标：深入理解BERT的每个组件和整体架构")
    print("⏱️  预计时间：4-6小时")
    print("📖 建议：每个阶段完成后做一个小测试")
    
    # 第一阶段：基础概念
    print_header("第一阶段：基础概念（30分钟）")
    
    print_step(1, "理解模型配置", "config.py", 
               "学习不同规模BERT的配置，理解超参数含义")
    
    print_step(2, "掌握工具函数", "bert/utils.py",
               "了解分词器、掩码机制、数据预处理")
    
    # 第二阶段：核心组件
    print_header("第二阶段：核心组件（60分钟）")
    
    print_step(3, "注意力机制", "bert/attention.py",
               "⭐⭐⭐ 重点！理解多头自注意力的实现原理")
    
    print_step(4, "嵌入层", "bert/embedding.py",
               "学习词嵌入、位置嵌入、段嵌入的作用")
    
    print_step(5, "编码器层", "bert/encoder.py",
               "理解残差连接、前馈网络、子层结构")
    
    # 第三阶段：完整模型
    print_header("第三阶段：完整模型（45分钟）")
    
    print_step(6, "BERT模型", "bert/model.py",
               "⭐⭐⭐ 重点！理解模型组装和预训练任务")
    
    print_step(7, "包接口", "bert/__init__.py",
               "了解模块化设计和API接口")
    
    # 第四阶段：训练和应用
    print_header("第四阶段：训练和应用（30分钟）")
    
    print_step(8, "训练器", "bert/trainer.py",
               "学习训练循环、损失计算、学习率调度")
    
    print_step(9, "演示脚本", "demo.py",
               "运行演示，验证理解")
    
    # 第五阶段：对比学习
    print_header("第五阶段：对比学习（30分钟）")
    
    print_step(10, "简化版本", "bert_simple.py",
               "⭐⭐ 对比手写版本和PyTorch内置版本")
    
    # 第六阶段：翻译任务
    print_header("第六阶段：翻译任务（45分钟）")
    
    print_step(11, "翻译数据", "data/translation_data.py",
               "学习多语言数据处理和词汇表构建")
    
    print_step(12, "翻译模型", "simple_translation_demo.py",
               "理解序列到序列学习和翻译任务")
    
    # 第七阶段：测试验证
    print_header("第七阶段：测试验证（15分钟）")
    
    print_step(13, "测试代码", "tests/test_bert_model.py",
               "学习单元测试和模型验证方法")

def show_current_step():
    """显示当前应该学习的内容"""
    
    print_header("当前学习建议")
    
    print("🔍 请选择您当前的学习阶段：")
    print("1. 完全新手 - 从配置文件开始")
    print("2. 有基础 - 从注意力机制开始") 
    print("3. 有经验 - 从完整模型开始")
    print("4. 想对比 - 直接看简化版本")
    print("5. 做翻译 - 从数据处理开始")
    
    try:
        choice = input("\n请输入选择 (1-5): ").strip()
        
        if choice == "1":
            show_beginner_path()
        elif choice == "2":
            show_intermediate_path()
        elif choice == "3":
            show_advanced_path()
        elif choice == "4":
            show_comparison_path()
        elif choice == "5":
            show_translation_path()
        else:
            print("无效选择，显示完整路径")
            show_learning_path()
            
    except KeyboardInterrupt:
        print("\n\n👋 学习愉快！")

def show_beginner_path():
    """新手学习路径"""
    print_header("新手学习路径")
    
    print("🎯 建议从这些文件开始：")
    print("\n1. config.py - 理解模型配置")
    print("   💡 重点：什么是d_model, num_heads, num_layers")
    print("   🔍 练习：修改配置，观察参数量变化")
    
    print("\n2. bert/utils.py - 学习工具函数")
    print("   💡 重点：分词器如何工作，掩码的作用")
    print("   🔍 练习：尝试编码一些中英文句子")
    
    print("\n3. bert/attention.py - 理解注意力机制")
    print("   💡 重点：缩放点积注意力的数学原理")
    print("   🔍 练习：画图理解维度变换")

def show_intermediate_path():
    """中级学习路径"""
    print_header("中级学习路径")
    
    print("🎯 建议重点关注：")
    print("\n1. bert/attention.py - 多头注意力机制")
    print("   💡 重点：_split_heads和_combine_heads的实现")
    print("   🔍 练习：手动计算一次注意力")
    
    print("\n2. bert/encoder.py - 编码器层")
    print("   💡 重点：残差连接和前馈网络")
    print("   🔍 练习：理解数据流")
    
    print("\n3. bert/model.py - 完整BERT模型")
    print("   💡 重点：MLM和NSP任务的实现")
    print("   🔍 练习：跟踪一次完整的前向传播")

def show_advanced_path():
    """高级学习路径"""
    print_header("高级学习路径")
    
    print("🎯 建议深入理解：")
    print("\n1. bert/model.py - 模型架构设计")
    print("   💡 重点：如何组装各个组件")
    print("   🔍 练习：尝试修改模型架构")
    
    print("\n2. bert/trainer.py - 训练过程")
    print("   💡 重点：训练循环和优化策略")
    print("   🔍 练习：实现自己的训练器")
    
    print("\n3. 对比学习 - bert_simple.py")
    print("   💡 重点：手写vs内置组件的差异")
    print("   🔍 练习：性能对比测试")

def show_comparison_path():
    """对比学习路径"""
    print_header("对比学习路径")
    
    print("🎯 对比手写版本和内置版本：")
    print("\n1. 注意力机制对比")
    print("   📁 手写：bert/attention.py")
    print("   📁 内置：bert_simple.py中的nn.TransformerEncoderLayer")
    print("   💡 重点：代码复杂度和性能差异")
    
    print("\n2. 模型组装对比")
    print("   📁 手写：bert/model.py")
    print("   📁 内置：bert_simple.py")
    print("   💡 重点：API设计和使用便利性")
    
    print("\n3. 运行性能对比")
    print("   🔍 练习：测试两个版本的训练速度")

def show_translation_path():
    """翻译任务学习路径"""
    print_header("翻译任务学习路径")
    
    print("🎯 学习序列到序列翻译：")
    print("\n1. data/translation_data.py - 数据处理")
    print("   💡 重点：多语言词汇表构建")
    print("   🔍 练习：添加更多翻译数据")
    
    print("\n2. simple_translation_demo.py - 简化翻译")
    print("   💡 重点：LSTM+注意力的翻译模型")
    print("   🔍 练习：改进翻译质量")
    
    print("\n3. translation_bert.py - 完整翻译BERT")
    print("   💡 重点：编码器-解码器架构")
    print("   🔍 练习：实现beam search")

def show_practice_exercises():
    """显示实践练习"""
    print_header("实践练习建议")
    
    print("🧪 推荐练习：")
    print("\n1. 基础练习")
    print("   - 修改config.py中的参数，观察模型大小变化")
    print("   - 在attention.py中添加打印语句，观察维度变化")
    print("   - 运行quick_test.py验证模型工作正常")
    
    print("\n2. 进阶练习")
    print("   - 实现一个简单的注意力机制")
    print("   - 修改embedding.py使用正弦位置编码")
    print("   - 在model.py中添加新的预训练任务")
    
    print("\n3. 高级练习")
    print("   - 实现模型压缩（知识蒸馏）")
    print("   - 添加注意力权重可视化")
    print("   - 实现不同的优化器")

def show_debugging_tips():
    """显示调试技巧"""
    print_header("调试技巧")
    
    print("🐛 常用调试方法：")
    print("\n1. 形状检查")
    print("   print(f'张量形状: {tensor.shape}')")
    
    print("\n2. 梯度检查")
    print("   for name, param in model.named_parameters():")
    print("       if param.grad is not None:")
    print("           print(f'{name}: {param.grad.norm()}')")
    
    print("\n3. 中间结果检查")
    print("   torch.save(intermediate_result, 'debug.pt')")
    
    print("\n4. 可视化工具")
    print("   - 使用torchviz可视化计算图")
    print("   - 使用tensorboard记录训练过程")

def main():
    """主函数"""
    print("🚀 BERT学习路径指导")
    print("选择您想要的内容：")
    print("1. 完整学习路径")
    print("2. 当前学习建议")
    print("3. 实践练习")
    print("4. 调试技巧")
    
    try:
        choice = input("\n请输入选择 (1-4): ").strip()
        
        if choice == "1":
            show_learning_path()
        elif choice == "2":
            show_current_step()
        elif choice == "3":
            show_practice_exercises()
        elif choice == "4":
            show_debugging_tips()
        else:
            print("显示完整学习路径")
            show_learning_path()
            
    except KeyboardInterrupt:
        print("\n\n👋 学习愉快！")

if __name__ == "__main__":
    main()
