# src/generate.py
import torch
import torch.nn.functional as F
from src.data import ShakespeareDataset
from src.model import TransformerLM


def generate_text(
        model_path='../results/model_full.pth',
        prompt="First Citizen:",
        max_new_tokens=200,
        temperature=0.8,
        seed=42
):
    """
    使用训练好的模型生成文本
    """
    # 设置随机种子
    torch.manual_seed(seed)

    # 加载数据集（用于 vocab 映射）
    dataset = ShakespeareDataset('../data/tiny_shakespeare.txt', block_size=64)

    # 初始化模型
    model = TransformerLM(
        vocab_size=dataset.vocab_size,
        d_model=64,
        num_heads=2,
        d_ff=512,
        num_layers=2,
        max_len=512
    )

    # 加载训练好的权重
    # model.load_state_dict(torch.load(model_path, map_location='cpu'))
    # 替换原来的 torch.load(...) 行
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint)

    model.eval()


    # 将 prompt 转为 token IDs
    if isinstance(prompt, str):
        prompt_ids = [dataset.stoi[ch] for ch in prompt]
    else:
        prompt_ids = prompt

    print(f"Prompt: {prompt}")
    print("Generating...")

    # 生成文本
    generated_ids = model.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature
    )

    # 转回字符串
    generated_text = dataset.decode(generated_ids)
    print("\nGenerated text:")
    print(generated_text)

    return generated_text


if __name__ == "__main__":
    # 示例：生成以 "First Citizen:" 开头的文本
    generate_text(
        model_path='../results/model_full.pth',
        prompt="First Citizen:",
        max_new_tokens=300,
        temperature=0.7
    )
    generate_text(
        model_path='../results/model_full.pth',
        prompt="First Citizen:",
        max_new_tokens=300,
        temperature=0.3
    )