#!/usr/bin/env python3
"""
VQA-SA 数据集推理脚本 - 使用 VLLM 0.9.1 版本和 Qwen2.5-VL-Instruct 模型

这个脚本用于处理 VQA-SA-question.json 数据集，进行多模态视觉问答推理。

使用方法:
    python vqa_sa_inference.py --num_samples 10 --output_file results.json
"""

import json
import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import time
import math
from transformers import AutoProcessor
try:
    from PIL import Image
    import torch
    from vllm import LLM, SamplingParams
    # from vllm.inputs import TextPrompt
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保已安装所需的依赖包: pip install pillow torch vllm")
    exit(1)


def load_vqa_data(json_path: str, num_samples: Optional[int] = None, start_idx: int = 0) -> List[Dict[str, Any]]:
    """加载 VQA-SA 数据集"""
    if json_path.endswith('.jsonl'):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = [json.loads(line.strip()) for line in f if line.strip()]
    else:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    # 应用数据分片
    if start_idx > 0:
        data = data[start_idx:]
    
    if num_samples is not None:
        data = data[:num_samples]
    
    print(f"从索引 {start_idx} 开始，加载了 {len(data)} 个样本")
    return data


def preprocess_image_path(image_path: str, base_dir: str) -> str:
    """预处理图像路径，将Windows路径转换为Unix路径"""
    # 将反斜杠替换为正斜杠
    image_path = image_path.replace('\\', '/')
    # 移除 'images/' 前缀，因为我们已经在基础目录中
    if image_path.startswith('images/'):
        image_path = image_path[7:]
    
    full_path = os.path.join(base_dir, image_path)
    return full_path


def preprocess_image(image: Image.Image, image_max_pixels: int, image_min_pixels: int) -> Image.Image:
    """
    预处理图像，根据 image_max_pixels 和 image_min_pixels 进行等比例缩放
    与 LLaMA-Factory 的实现保持一致
    
    Args:
        image: PIL Image 对象
        image_max_pixels: 图像最大像素数
        image_min_pixels: 图像最小像素数
    
    Returns:
        处理后的 PIL Image 对象
    """
    # 计算当前图像的总像素数
    current_pixels = image.width * image.height
    
    # 如果图像太大，按比例缩小
    if current_pixels > image_max_pixels:
        resize_factor = math.sqrt(image_max_pixels / current_pixels)
        new_width = int(image.width * resize_factor)
        new_height = int(image.height * resize_factor)
        original_size = (image.width, image.height)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        print(f"图像缩小: {original_size[0]}x{original_size[1]} -> {new_width}x{new_height} (像素数: {current_pixels} -> {new_width*new_height})")
    
    # 如果图像太小，按比例放大
    elif current_pixels < image_min_pixels:
        resize_factor = math.sqrt(image_min_pixels / current_pixels)
        new_width = int(image.width * resize_factor)
        new_height = int(image.height * resize_factor)
        original_size = (image.width, image.height)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        print(f"图像放大: {original_size[0]}x{original_size[1]} -> {new_width}x{new_height} (像素数: {current_pixels} -> {new_width*new_height})")
    
    # 确保图像为 RGB 格式
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    return image


def build_prompt_and_images(item: str, pil_image, processor):
    """创建多模态提示词"""

    image_token = getattr(processor, "image_token", "<image>")

    # 2. 把 content 写成 **单一字符串**
    # question_conetent = "请根据下面的图片，构造一个视觉问题，要求描述图中一个人物或物体相对于另一个人物或物体的位置关系。问题应包括具体方位选项（如左前方、右前方、左后方、右后方），但不要包含答案。只输出问题部分，并用<question></question>包裹。你可以先进行一步一步的思考，再给出最终问题。"
    # question_conetent=f"""
    # 你将看到一张图片。请基于图中人物或物体之间的空间位置关系，构造一个具有具体参考对象的视觉问答问题。  
    # 目标：描述某一个物体/人物**相对于**另一个物体/人物的空间方位，例如：左前方、右后方、正后方等。  
    # 要求：

    # 1. **先思考图中有哪些人物/物体具有明显的相对位置关系**（例如谁靠近镜头、谁坐着、谁穿蓝衣服、谁在左上角等）；
    # 2. **选定两个可清晰描述的对象**（如“图中穿黑衣、坐在最前排的女生”和“图中央戴眼镜、在使用电脑的男生”）；
    # 3. 问题中必须使用**唯一性特征或相对位置**（例如颜色、动作、相对方向）来**唯一标识两个对象**，避免使用“某个”、“一个”等模糊词；
    # 4. 问题中需包含可供选择的方位方向选项（如“左前方、右前方、左后方、右后方”），但不要给出答案；
    # 5. 仅输出问题部分，并用 `<question>...</question>` 包裹。你可以先一步一步进行思考（CoT）再给出最终问题。

    # 示例输出格式：  
    # <question>图中穿黑衣、坐在最前排低头看手机的女生相对于画面中间穿灰色上衣、正在使用笔记本电脑的男生处于哪个方位？请从左前方、右前方、左后方和右后方中选择。</question>
    # """
    # messages = [{
    #     "role": "user",
    #     "content": f"{image_token}\n{item['question']}\n请你先仔细分析图像中的相关物体与它们的空间关系，再一步步推理，最后明确给出你的答案。"
    # }]
    messages = [{
        "role": "user",
        "content": f"{image_token}\n{item['question']}"
    }]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 某些实现会返回 list[str]，兜底拼回字符串
    if isinstance(prompt, list):
        prompt = "".join(prompt)

    return prompt, [pil_image]        # 注意 images 必须是 list


def initialize_model(model_path: str) -> LLM:
    """初始化 VLLM 模型"""
    print(f"正在加载模型: {model_path}")
    
    # 配置采样参数
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        max_tokens=512,
        stop=["</s>", "<|endoftext|>", "<|im_end|>"]
    )
    
    # 初始化 LLM
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        max_model_len=8192,  # 适中的最大长度，配合图像压缩使用
        gpu_memory_utilization=0.9,  # 适中的 GPU 内存使用率
        dtype="auto",
        enforce_eager=True,  # 避免编译问题
    )
    
    print("模型加载完成")
    return llm, sampling_params
def extract_text(out):
    # vLLM ≥ 0.9.x 单条情况 → CompletionOutput
    if hasattr(out, "text"):
        return out.text.strip()
    # vLLM 批量 / 旧版 → RequestOutput
    return out.outputs[0].text.strip()


def process_batch(llm: LLM, sampling_params: SamplingParams, 
                 batch_data: List[Dict[str, Any]], 
                 image_base_dir: str,
                 model_path: str,
                 processor: AutoProcessor,
                 image_max_pixels: int,
                 image_min_pixels: int) -> List[Dict[str, Any]]:
    """批量处理数据"""
    results = []

    for item in batch_data:
        # try:
            # 预处理图像路径
            image_path = preprocess_image_path(item['image_path'], image_base_dir)
            
            # 检查图像文件是否存在
            if not os.path.exists(image_path):
                print(f"警告: 图像文件不存在: {image_path}")
                results.append({
                    'image_path': item['image_path'],
                    # 'question': item['rewrite_question'],
                    'question': item['question'],
                    'result': 'ERROR: 图像文件不存在',
                    # 'error': True
                })
                continue
            
            # 加载图像
            image = Image.open(image_path)
            
            # 使用与 LLaMA-Factory 相同的图像预处理
            image = preprocess_image(image, image_max_pixels, image_min_pixels)
            
            # 创建提示词
            # text_prompt = create_multimodal_prompt(item['question'], model_path)
            # item['question_str'] = item['question'] + '\n' + '参考答案：' +item['result'] + '\n' + '请依据参考答案逐步推理：'
            # 创建 TextPrompt 对象
            prompt_str, images = build_prompt_and_images(item, image, processor)
            
            outputs = llm.generate(
                {
                    "prompt": prompt_str,
                    "multi_modal_data": {"image": images},  # 必须是 list
                },
                sampling_params=sampling_params
            )
            # 提取答案
            answer = extract_text(outputs[0])
            print(answer)
            results.append({
                'image_path': item['image_path'],
                # 'question': item['rewrite_question'],
                'question': item['question'],
                'result': answer,
                # 'error': False
            })
            
            print(f"处理完成: {os.path.basename(image_path)}")
            
        # except Exception as e:
        #     error_msg = str(e)
        #     print(f"处理错误: {item['image_path']}, 错误: {error_msg}")
            
        #     # 如果是长度超限错误，提供更详细的信息
        #     if "longer than the maximum model length" in error_msg:
        #         print(f"  -> 提示词过长，建议使用更小的图像或增加 max_model_len")
            
        #     results.append({
        #         'image_path': item['image_path'],
        #         # 'question': item['rewrite_question'],
        #         'question': item['question'],
        #         'result': f'ERROR: {error_msg}',
        #         'error': True
        #     })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='VQA-SA 数据集推理脚本')
    parser.add_argument('--model_path', type=str, 
                       default='/mnt/cfs/shanhai/qiuchenhao/model/qwen2_5_vl_7b/Qwen/Qwen2___5-VL-7B-Instruct',
                       help='模型路径')
    parser.add_argument('--data_path', type=str,
                       default='/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-question.json',
                       help='VQA-SA 数据文件路径')
    parser.add_argument('--image_dir', type=str,
                       default='/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-images',
                       help='图像文件目录')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='处理的样本数量 (默认: 10)')
    parser.add_argument('--start_idx', type=int, default=0,
                       help='开始索引，用于数据分片 (默认: 0)')
    parser.add_argument('--output_file', type=str, default='vqa_sa_results.json',
                       help='输出结果文件名')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='批处理大小 (默认: 1)')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID，用于日志标识 (默认: 0)')
    parser.add_argument('--image_max_pixels', type=int, default=768*768,
                       help='图像最大像素数，与 LLaMA-Factory 保持一致 (默认: 768x768=589824)')
    parser.add_argument('--image_min_pixels', type=int, default=32*32,
                       help='图像最小像素数，与 LLaMA-Factory 保持一致 (默认: 32x32=1024)')
    
    args = parser.parse_args()
    
    # 检查路径
    if not os.path.exists(args.data_path):
        print(f"错误: 数据文件不存在: {args.data_path}")
        return
    
    if not os.path.exists(args.image_dir):
        print(f"错误: 图像目录不存在: {args.image_dir}")
        return
    
    if not os.path.exists(args.model_path):
        print(f"错误: 模型路径不存在: {args.model_path}")
        return
    
    print(f"=== VQA-SA 数据集推理开始 (GPU {args.gpu_id}) ===")
    print(f"模型路径: {args.model_path}")
    print(f"数据文件: {args.data_path}")
    print(f"图像目录: {args.image_dir}")
    print(f"开始索引: {args.start_idx}")
    print(f"样本数量: {args.num_samples}")
    print(f"输出文件: {args.output_file}")
    print(f"GPU ID: {args.gpu_id}")
    print(f"图像最大像素: {args.image_max_pixels} ({int(math.sqrt(args.image_max_pixels))}x{int(math.sqrt(args.image_max_pixels))} 约)")
    print(f"图像最小像素: {args.image_min_pixels} ({int(math.sqrt(args.image_min_pixels))}x{int(math.sqrt(args.image_min_pixels))} 约)")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    print("image_token =", getattr(processor, "image_token", "<image>"))
    # 加载数据
    vqa_data = load_vqa_data(args.data_path, args.num_samples, args.start_idx)

    # 初始化模型
    llm, sampling_params = initialize_model(args.model_path)
    
    # 处理数据
    start_time = time.time()
    all_results = []
    
    # 批处理
    for i in range(0, len(vqa_data), args.batch_size):
        batch_data = vqa_data[i:i + args.batch_size]
        print(f"\n处理批次 {i//args.batch_size + 1}/{(len(vqa_data) + args.batch_size - 1)//args.batch_size}")
        
        batch_results = process_batch(llm, sampling_params, batch_data, args.image_dir, args.model_path, processor, 
                                    args.image_max_pixels, args.image_min_pixels)
        all_results.extend(batch_results)
    
    # 保存结果
    output_path =  args.output_file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # 统计结果
    total_time = time.time() - start_time
    success_count = sum(1 for r in all_results if not r.get('error', False))
    error_count = len(all_results) - success_count
    length_error_count = sum(1 for r in all_results if r.get('error', False) and 'longer than the maximum model length' in r.get('result', ''))
    
    print(f"\n=== 推理完成 ===")
    print(f"总样本数: {len(all_results)}")
    print(f"成功处理: {success_count}")
    print(f"错误数量: {error_count}")
    print(f"  - 其中长度超限错误: {length_error_count}")
    print(f"成功率: {success_count/len(all_results)*100:.1f}%")
    print(f"总用时: {total_time:.2f} 秒")
    print(f"平均每个样本: {total_time/len(all_results):.2f} 秒")
    print(f"结果保存至: {output_path}")
    
    if length_error_count > 0:
        print(f"\n⚠️  注意: 有 {length_error_count} 个样本因提示词过长而失败")
        print("建议:")
        print("1. 增加 max_model_len 参数（当前: 32768）")
        print("2. 或者在脚本中进一步压缩图像尺寸")
    
    # 显示一些示例结果
    print(f"\n=== 示例结果 ===")
    for i, result in enumerate(all_results[:3]):
        print(f"\n示例 {i+1}:")
        print(f"图像: {result['image_path']}")
        print(f"问题: {result['question']}")
        print(f"答案: {result['result']}")
        # if result.get('error', False):
            # print("状态: 错误")
        # else:
            # print("状态: 成功")


if __name__ == "__main__":
    main() 
