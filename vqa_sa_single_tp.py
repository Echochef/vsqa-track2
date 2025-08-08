#!/usr/bin/env python3
"""
VQA-SA 数据集推理脚本 - 单进程Tensor Parallel版本

基于搜索结果的最佳实践：
1. 使用单个进程避免多进程Ray冲突
2. 使用multiprocessing backend而不是ray
3. 利用所有GPU进行tensor parallel

使用方法:
    python vqa_sa_single_tp.py --tp_size 8 --total_samples 100
"""

import json
import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import time
import logging
import math

# 设置环境变量
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("RAY_DEDUP_LOGS", "0")

try:
    from PIL import Image
    import torch
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保已安装所需的依赖包: pip install pillow torch vllm transformers")
    exit(1)


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


def load_vqa_data(json_path: str, total_samples: Optional[int] = None, start_idx: int = 0) -> List[Dict[str, Any]]:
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
    
    if total_samples is not None:
        data = data[:total_samples]
    
    print(f"从索引 {start_idx} 开始，加载了 {len(data)} 个样本")
    return data


def preprocess_image_path(image_path: str, base_dir: str) -> str:
    """预处理图像路径"""
    image_path = image_path.replace('\\', '/')
    if image_path.startswith('images/'):
        image_path = image_path[7:]
    
    full_path = os.path.join(base_dir, image_path)
    return full_path


def build_prompt_and_images(item: Dict[str, Any], pil_image: Image.Image, processor: AutoProcessor):
    """创建多模态提示词"""
    image_token = getattr(processor, "image_token", "<image>")

    messages = [{
        "role": "user",
        "content": f"{image_token}\n{item['question']}"
    }]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    if isinstance(prompt, list):
        prompt = "".join(prompt)

    return prompt, [pil_image]


def initialize_model_with_multiprocessing_tp(model_path: str, tp_size: int) -> tuple:
    """使用multiprocessing backend初始化VLLM模型"""
    logger = logging.getLogger(__name__)
    logger.info(f"正在加载模型: {model_path}")
    logger.info(f"Tensor Parallel 大小: {tp_size}")
    logger.info(f"使用multiprocessing backend")
    
    # 验证GPU数量
    available_gpus = torch.cuda.device_count()
    logger.info(f"可见的GPU数量: {available_gpus}")
    
    if tp_size > available_gpus:
        raise ValueError(f"TP大小 ({tp_size}) 超过可见GPU数量 ({available_gpus})")
    
    # 配置采样参数
    sampling_params = SamplingParams(
        temperature=0.1,
        top_p=0.8,
        max_tokens=512,
        stop=["</s>", "<|endoftext|>", "<|im_end|>"]
    )
    
    try:
        logger.info("开始初始化VLLM模型...")
        
        # 使用multiprocessing backend，这是推荐的方式
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            tensor_parallel_size=tp_size,
            distributed_executor_backend="mp",  # 关键：使用multiprocessing
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            dtype="auto",
            enforce_eager=True,
            disable_log_stats=True,
        )
        
        logger.info("模型加载完成")
        return llm, sampling_params
        
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        logger.error(f"错误详情: {type(e).__name__}: {str(e)}")
        
        # 如果multiprocessing失败，尝试ray backend
        logger.info("尝试使用ray backend...")
        try:
            llm = LLM(
                model=model_path,
                trust_remote_code=True,
                tensor_parallel_size=tp_size,
                distributed_executor_backend="ray",  # 备用选项
                max_model_len=8192,
                gpu_memory_utilization=0.85,
                dtype="auto",
                enforce_eager=True,
                disable_log_stats=True,
            )
            logger.info("使用ray backend成功加载模型")
            return llm, sampling_params
        except Exception as e2:
            logger.error(f"ray backend也失败: {e2}")
            raise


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


def extract_text(output):
    """从VLLM输出中提取文本"""
    if hasattr(output, "text"):
        return output.text.strip()
    return output.outputs[0].text.strip()


def process_samples(llm: LLM, sampling_params: SamplingParams, 
                   vqa_data: List[Dict[str, Any]], 
                   image_base_dir: str,
                   processor: AutoProcessor,
                   logger,
                   image_max_pixels: int,
                   image_min_pixels: int) -> List[Dict[str, Any]]:
    """处理VQA样本"""
    results = []
    
    for i, item in enumerate(vqa_data):
        try:
            logger.info(f"处理样本 {i+1}/{len(vqa_data)}: {item['image_path']}")
            
            # 预处理图像路径
            image_path = preprocess_image_path(item['image_path'], image_base_dir)
            
            # 检查图像文件是否存在
            if not os.path.exists(image_path):
                logger.warning(f"图像文件不存在: {image_path}")
                results.append({
                    'image_path': item['image_path'],
                    'question': item['question'],
                    'result': 'ERROR: 图像文件不存在',
                    'error': True
                })
                continue
            
            # 加载图像
            image = Image.open(image_path)
            
            # 使用与 LLaMA-Factory 相同的图像预处理
            image = preprocess_image(image, image_max_pixels, image_min_pixels)
            
            # 创建提示词
            prompt_str, images = build_prompt_and_images(item, image, processor)
            
            # 使用TP进行推理
            outputs = llm.generate(
                {
                    "prompt": prompt_str,
                    "multi_modal_data": {"image": images},
                },
                sampling_params=sampling_params
            )
            
            # 提取答案
            answer = extract_text(outputs[0])
            logger.info(f"答案: {answer}")
            results.append({
                'image_path': item['image_path'],
                'question': item['question'],
                'result': answer,
            })
            
            logger.info(f"样本 {i+1} 处理完成")
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"处理样本 {i+1} 时出错: {error_msg}")
            
            results.append({
                'image_path': item['image_path'],
                'question': item['question'],
                'result': f'ERROR: {error_msg}',
            })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='VQA-SA 单进程Tensor Parallel推理脚本')
    parser.add_argument('--model_path', type=str, 
                       default='/mnt/cfs/shanhai/qiuchenhao/model/full_model/internvl_38b_chat',
                       help='模型路径')
    parser.add_argument('--data_path', type=str,
                       default='/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-question.json',
                       help='VQA-SA 数据文件路径')
    parser.add_argument('--image_dir', type=str,
                       default='/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-images',
                       help='图像文件目录')
    parser.add_argument('--total_samples', type=int, default=None,
                       help='处理的总样本数量 (默认: 全部)')
    parser.add_argument('--start_idx', type=int, default=0,
                       help='开始索引 (默认: 0)')
    parser.add_argument('--output_file', type=str, default='vqa_sa_results.json',
                       help='输出结果文件名')
    parser.add_argument('--tp_size', type=int, default=8,
                       help='Tensor Parallel 大小 (默认: 8)')
    parser.add_argument('--image_max_pixels', type=int, default=768*768,
                       help='图像最大像素数，与 LLaMA-Factory 保持一致 (默认: 768x768=589824)')
    parser.add_argument('--image_min_pixels', type=int, default=32*32,
                       help='图像最小像素数，与 LLaMA-Factory 保持一致 (默认: 32x32=1024)')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging()
    
    
    logger.info(f"=== VQA-SA 单进程Tensor Parallel 推理开始 ===")
    logger.info(f"模型路径: {args.model_path}")
    logger.info(f"数据文件: {args.data_path}")
    logger.info(f"图像目录: {args.image_dir}")
    logger.info(f"开始索引: {args.start_idx}")
    logger.info(f"样本数量: {args.total_samples or '全部'}")
    logger.info(f"输出文件: {args.output_file}")
    logger.info(f"TP大小: {args.tp_size}")
    logger.info(f"图像最大像素: {args.image_max_pixels} ({int(math.sqrt(args.image_max_pixels))}x{int(math.sqrt(args.image_max_pixels))} 约)")
    logger.info(f"图像最小像素: {args.image_min_pixels} ({int(math.sqrt(args.image_min_pixels))}x{int(math.sqrt(args.image_min_pixels))} 约)")
    
    # 加载processor
    try:
        processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        logger.info(f"Processor加载完成")
    except Exception as e:
        logger.error(f"Processor加载失败: {e}")
        return
    
    # 加载数据
    vqa_data = load_vqa_data(args.data_path, args.total_samples, args.start_idx)
    
    # 初始化模型
    try:
        llm, sampling_params = initialize_model_with_multiprocessing_tp(args.model_path, args.tp_size)
    except Exception as e:
        logger.error(f"模型初始化失败: {e}")
        return
    
    # 处理数据
    start_time = time.time()
    
    results = process_samples(llm, sampling_params, vqa_data, args.image_dir, processor, logger,
                            args.image_max_pixels, args.image_min_pixels)
    
    # 保存结果
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 统计结果
    total_time = time.time() - start_time
    success_count = sum(1 for r in results if not r.get('error', False))
    error_count = len(results) - success_count
    
    logger.info(f"=== 推理完成 ===")
    logger.info(f"总样本数: {len(results)}")
    logger.info(f"成功处理: {success_count}")
    logger.info(f"错误数量: {error_count}")
    logger.info(f"成功率: {success_count/len(results)*100:.1f}%")
    logger.info(f"总用时: {total_time:.2f} 秒")
    logger.info(f"平均每个样本: {total_time/len(results):.2f} 秒")
    logger.info(f"结果保存至: {args.output_file}")
    
    # 显示示例结果
    logger.info("=== 示例结果 ===")
    for i, result in enumerate(results[:3]):
        logger.info(f"示例 {i+1}:")
        logger.info(f"  图像: {result['image_path']}")
        logger.info(f"  问题: {result['question']}")
        logger.info(f"  答案: {result['result'][:100]}...")
        logger.info(f"  状态: {'成功' if not result.get('error', False) else '错误'}")


if __name__ == "__main__":
    main()