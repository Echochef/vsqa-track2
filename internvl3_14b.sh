#!/bin/bash

# VQA-SA 数据并行推理脚本
# 支持多GPU并行推理，自动分割数据并汇总结果

set -e

# 默认参数
NUM_GPUS=8
TOTAL_SAMPLES=0  # 0表示处理全部数据，将自动检测数据集大小
OUTPUT_DIR="./internvl3_14b_results"
BATCH_SIZE=1
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/OpenGVLab/InternVL3-14B"
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/InternVL3-14B_train"
MODEL_PATH="Wisdom-math/internvl_14b_spatial_reasoning"
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/full_model/final_model/InternVL3-14B_final_best"
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/OpenGVLab/InternVL2_5-8B"
DATA_PATH="/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-question.json"
# DATA_PATH="/mnt/cfs/shanhai/qiuchenhao/data/VSQA/indomain_rewrite/internvl_14b_rewrite_questions.jsonl"
# DATA_PATH="/mnt/cfs/shanhai/qiuchenhao/code/infer/vsqa/output.json"
IMAGE_DIR="/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-images"
image_max_pixels=1048576
image_min_pixels=1024
# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --num_gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --total_samples)
            TOTAL_SAMPLES="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --data_path)
            DATA_PATH="$2"
            shift 2
            ;;
        --image_dir)
            IMAGE_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "VQA-SA 数据并行推理脚本"
            echo ""
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --num_gpus NUM        使用的GPU数量 (默认: 4)"
            echo "  --total_samples NUM   总样本数量 (默认: 0，表示全部数据)"
            echo "  --output_dir DIR      输出目录 (默认: ./results)"
            echo "  --batch_size SIZE     批处理大小 (默认: 1)"
            echo "  --model_path PATH     模型路径"
            echo "  --data_path PATH      数据文件路径"
            echo "  --image_dir DIR       图像目录路径"
            echo "  -h, --help            显示此帮助信息"
            echo ""
            echo "示例:"
            echo "  $0 --num_gpus 4                          # 处理全部数据，4个GPU"
            echo "  $0 --num_gpus 2 --total_samples 500 --output_dir ./my_results"
            echo "  $0 --num_gpus 8 --total_samples 10000    # 处理10000个样本，8个GPU"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 -h 或 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

# 检查GPU数量
AVAILABLE_GPUS=$(nvidia-smi --list-gpus | wc -l)
if [[ $NUM_GPUS -gt $AVAILABLE_GPUS ]]; then
    echo "错误: 请求的GPU数量 ($NUM_GPUS) 超过可用GPU数量 ($AVAILABLE_GPUS)"
    exit 1
fi

# 检查数据文件并获取实际样本数量
if [[ ! -f "$DATA_PATH" ]]; then
    echo "错误: 数据文件不存在: $DATA_PATH"
    exit 1
fi

# 获取数据集的实际大小
ACTUAL_TOTAL_SAMPLES=$(python3 -c "
import json
if '$DATA_PATH'.endswith('.jsonl'):
    with open('$DATA_PATH', 'r', encoding='utf-8') as f:
        data = [json.loads(line.strip()) for line in f if line.strip()]
else:
    with open('$DATA_PATH', 'r', encoding='utf-8') as f:
        data = json.load(f)
print(len(data))
")

echo "数据集实际包含 $ACTUAL_TOTAL_SAMPLES 个样本"

# 如果用户指定了样本数量且不为0，使用用户指定的数量；否则使用全部数据
if [[ $TOTAL_SAMPLES -eq 0 ]]; then
    TOTAL_SAMPLES=$ACTUAL_TOTAL_SAMPLES
    echo "将处理全部 $TOTAL_SAMPLES 个样本"
else
    if [[ $TOTAL_SAMPLES -gt $ACTUAL_TOTAL_SAMPLES ]]; then
        echo "警告: 指定的样本数量 ($TOTAL_SAMPLES) 超过数据集大小 ($ACTUAL_TOTAL_SAMPLES)"
        echo "将处理全部 $ACTUAL_TOTAL_SAMPLES 个样本"
        TOTAL_SAMPLES=$ACTUAL_TOTAL_SAMPLES
    else
        echo "将处理指定的 $TOTAL_SAMPLES 个样本"
    fi
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

# 计算每个GPU的样本数量
SAMPLES_PER_GPU=$((TOTAL_SAMPLES / NUM_GPUS))
REMAINDER=$((TOTAL_SAMPLES % NUM_GPUS))

echo "=== VQA-SA 数据并行推理开始 ==="
echo "GPU数量: $NUM_GPUS"
echo "总样本数: $TOTAL_SAMPLES"
echo "每GPU样本数: $SAMPLES_PER_GPU"
echo "余数样本: $REMAINDER"
echo "输出目录: $OUTPUT_DIR"
echo "批处理大小: $BATCH_SIZE"
echo ""

# 记录开始时间
START_TIME=$(date +%s)

# 启动并行推理进程
PIDS=()
for ((i=0; i<NUM_GPUS; i++)); do
    # 计算当前GPU的样本范围
    START_IDX=$((i * SAMPLES_PER_GPU))
    if [[ $i -eq $((NUM_GPUS - 1)) ]]; then
        # 最后一个GPU处理剩余的样本
        CURRENT_SAMPLES=$((SAMPLES_PER_GPU + REMAINDER))
    else
        CURRENT_SAMPLES=$SAMPLES_PER_GPU
    fi
    
    # 输出文件名
    OUTPUT_FILE="$OUTPUT_DIR/results_gpu${i}.json"
    LOG_FILE="$OUTPUT_DIR/logs/gpu${i}.log"
    
    echo "启动GPU $i: 处理 $CURRENT_SAMPLES 个样本 (从第 $START_IDX 个开始)"
    
    # 启动推理进程
    (
        export CUDA_VISIBLE_DEVICES=$i
        # source /opt/conda/etc/profile.d/conda.sh
        # conda activate qch_llama
        python vqa_sa_inference.py \
            --model_path "$MODEL_PATH" \
            --data_path "$DATA_PATH" \
            --image_dir "$IMAGE_DIR" \
            --num_samples $CURRENT_SAMPLES \
            --start_idx $START_IDX \
            --output_file "$OUTPUT_FILE" \
            --batch_size $BATCH_SIZE \
            --gpu_id $i \
            --image_max_pixels $image_max_pixels \
            --image_min_pixels $image_min_pixels \
            2>&1 | tee "$LOG_FILE"
    ) &
    
    PIDS+=($!)
    
    # 稍微延迟启动，避免同时初始化冲突
    sleep 5
done

echo ""
echo "所有GPU进程已启动，等待完成..."
echo "进程ID: ${PIDS[*]}"
echo ""

# 等待所有进程完成
FAILED_GPUS=()
for ((i=0; i<NUM_GPUS; i++)); do
    echo "等待GPU $i (PID: ${PIDS[$i]}) 完成..."
    if wait ${PIDS[$i]}; then
        echo "✅ GPU $i 完成"
    else
        echo "❌ GPU $i 失败"
        FAILED_GPUS+=($i)
    fi
done

echo ""
echo "=== 推理完成，开始汇总结果 ==="

# 检查是否有失败的GPU
if [[ ${#FAILED_GPUS[@]} -gt 0 ]]; then
    echo "警告: 以下GPU推理失败: ${FAILED_GPUS[*]}"
fi

# 汇总结果
python3 << EOF
import json
import os
from datetime import datetime

def merge_results():
    output_dir = "$OUTPUT_DIR"
    num_gpus = $NUM_GPUS
    failed_gpus = [${FAILED_GPUS[*]}] if "${FAILED_GPUS[*]}" else []
    
    all_results = []
    total_success = 0
    total_error = 0
    total_length_errors = 0
    
    print("开始汇总结果...")
    
    for i in range(num_gpus):
        if i in failed_gpus:
            print(f"跳过失败的GPU {i}")
            continue
            
        result_file = os.path.join(output_dir, f"results_gpu{i}.json")
        
        if os.path.exists(result_file):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    gpu_results = json.load(f)
                
                print(f"GPU {i}: 加载了 {len(gpu_results)} 个结果")
                all_results.extend(gpu_results)
                
                # 统计成功和错误数量
                gpu_success = sum(1 for r in gpu_results if not r.get('error', False))
                gpu_error = len(gpu_results) - gpu_success
                gpu_length_errors = sum(1 for r in gpu_results if r.get('error', False) and 'longer than the maximum model length' in r.get('answer', ''))
                
                total_success += gpu_success
                total_error += gpu_error
                total_length_errors += gpu_length_errors
                
                print(f"  - 成功: {gpu_success}, 错误: {gpu_error}, 长度错误: {gpu_length_errors}")
                
            except Exception as e:
                print(f"读取GPU {i}结果文件失败: {e}")
        else:
            print(f"GPU {i}结果文件不存在: {result_file}")
    
    # 保存汇总结果
    final_output = os.path.join(output_dir, "final_results.json")
    with open(final_output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # 生成统计报告
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_samples": len(all_results),
        "successful_samples": total_success,
        "failed_samples": total_error,
        "length_error_samples": total_length_errors,
        "success_rate": total_success / len(all_results) * 100 if all_results else 0,
        "num_gpus_used": num_gpus,
        "failed_gpus": failed_gpus
    }
    
    report_file = os.path.join(output_dir, "summary_report.json")
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n=== 汇总完成 ===")
    print(f"总样本数: {len(all_results)}")
    print(f"成功处理: {total_success}")
    print(f"失败数量: {total_error}")
    print(f"  - 其中长度超限: {total_length_errors}")
    print(f"成功率: {report['success_rate']:.1f}%")
    print(f"结果保存至: {final_output}")
    print(f"统计报告: {report_file}")
    
    return len(all_results), total_success, total_error

merge_results()
EOF

# 计算总用时
END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))
HOURS=$((TOTAL_TIME / 3600))
MINUTES=$(((TOTAL_TIME % 3600) / 60))
SECONDS=$((TOTAL_TIME % 60))

echo ""
echo "=== 并行推理完成 ==="
echo "总用时: ${HOURS}小时 ${MINUTES}分钟 ${SECONDS}秒"
echo "输出目录: $OUTPUT_DIR"
echo "  - final_results.json: 最终汇总结果"
echo "  - summary_report.json: 统计报告"
echo "  - logs/: 各GPU的日志文件"


echo "脚本执行完成！"
!/bin/bash


