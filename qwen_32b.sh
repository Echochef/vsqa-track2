#!/bin/bash

# VQA-SA 混合并行推理脚本
# 支持数据并行 + Tensor Parallel: 8GPU = 4个TP组 × 2GPU/组
# 每个TP组处理不同的数据分片，实现4倍数据并行加速

set -e
# 默认参数
NUM_TP_GROUPS=4    # TP组数量（数据并行度）
TP_SIZE=2          # 每个TP组的GPU数量
TOTAL_SAMPLES=0    # 0表示处理全部数据
OUTPUT_DIR="./qwen_32b_results"
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/OpenGVLab/InternVL3-38B-hf"
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/full_model/internvl_38b_chat"
# MODEL_PATH="/mnt/cfs/shanhai/qiuchenhao/model/full_model/internvl_38b_stage2_final_best_chat"
MODEL_PATH="Wisdom-math/qwen2_5_32b_spatial_reasoning"
# DATA_PATH="/mnt/cfs/shanhai/qiuchenhao/data/VSQA/indomain_rewrite/internvl_14b_rewrite.questions.jsonl"

DATA_PATH="/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-question.json"
IMAGE_DIR="/mnt/cfs/shanhai/qiuchenhao/data/VSQA/VQA-SA-images"
image_max_pixels=1048576
image_min_pixels=1024
# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --num_tp_groups)
            NUM_TP_GROUPS="$2"
            shift 2
            ;;
        --tp_size)
            TP_SIZE="$2"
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
            echo "VQA-SA 混合并行推理脚本 (数据并行 + Tensor Parallel)"
            echo ""
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --num_tp_groups NUM   TP组数量/数据并行度 (默认: 4)"
            echo "  --tp_size SIZE        每个TP组的GPU数量 (默认: 2)"
            echo "  --total_samples NUM   总样本数量 (默认: 0，表示全部数据)"
            echo "  --output_dir DIR      输出目录 (默认: ./results)"
            echo "  --model_path PATH     模型路径"
            echo "  --data_path PATH      数据文件路径"
            echo "  --image_dir DIR       图像目录路径"
            echo "  -h, --help            显示帮助信息"
            echo ""
            echo "示例:"
            echo "  $0 --num_tp_groups 4 --tp_size 2     # 8GPU: 4组×2GPU"
            echo "  $0 --num_tp_groups 2 --tp_size 4     # 8GPU: 2组×4GPU"
            echo "  $0 --num_tp_groups 1 --tp_size 8     # 8GPU: 1组×8GPU"
            echo ""
            echo "总GPU使用量 = num_tp_groups × tp_size"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 -h 或 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

# 计算总GPU使用量
TOTAL_GPUS=$((NUM_TP_GROUPS * TP_SIZE))

# 检查GPU数量
AVAILABLE_GPUS=$(nvidia-smi --list-gpus | wc -l)
if [[ $TOTAL_GPUS -gt $AVAILABLE_GPUS ]]; then
    echo "错误: 需要的GPU数量 ($TOTAL_GPUS = $NUM_TP_GROUPS × $TP_SIZE) 超过可用GPU数量 ($AVAILABLE_GPUS)"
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

# 计算每个TP组的样本数量
SAMPLES_PER_GROUP=$((TOTAL_SAMPLES / NUM_TP_GROUPS))
REMAINDER=$((TOTAL_SAMPLES % NUM_TP_GROUPS))

echo "=== VQA-SA 混合并行推理开始 ==="
echo "TP组数量 (数据并行度): $NUM_TP_GROUPS"
echo "每组TP大小: $TP_SIZE"
echo "总GPU使用量: $TOTAL_GPUS"
echo "总样本数: $TOTAL_SAMPLES"
echo "每组样本数: $SAMPLES_PER_GROUP"
echo "余数样本: $REMAINDER"
echo "输出目录: $OUTPUT_DIR"
echo ""

# 记录开始时间
START_TIME=$(date +%s)

# 启动并行推理进程
PIDS=()
for ((i=0; i<NUM_TP_GROUPS; i++)); do
    # 计算当前TP组的样本范围
    START_IDX=$((i * SAMPLES_PER_GROUP))
    if [[ $i -eq $((NUM_TP_GROUPS - 1)) ]]; then
        # 最后一个TP组处理剩余的样本
        CURRENT_SAMPLES=$((SAMPLES_PER_GROUP + REMAINDER))
    else
        CURRENT_SAMPLES=$SAMPLES_PER_GROUP
    fi
    
    # 计算当前TP组使用的GPU
    GPU_START=$((i * TP_SIZE))
    GPU_END=$((GPU_START + TP_SIZE - 1))
    GPU_LIST=""
    for ((j=GPU_START; j<=GPU_END; j++)); do
        if [[ -z "$GPU_LIST" ]]; then
            GPU_LIST="$j"
        else
            GPU_LIST="$GPU_LIST,$j"
        fi
    done
    
    # 输出文件名
    OUTPUT_FILE="$OUTPUT_DIR/results_tp_group_${i}.json"
    LOG_FILE="$OUTPUT_DIR/logs/tp_group_${i}.log"
    
    echo "启动TP组 $i: 处理 $CURRENT_SAMPLES 个样本 (从第 $START_IDX 个开始)"
    echo "  使用GPU: $GPU_LIST (TP大小: $TP_SIZE)"
    
    # 启动推理进程
    (
        # 设置GPU可见性
        export CUDA_VISIBLE_DEVICES=$GPU_LIST
        
        # 设置环境变量避免冲突
        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export RAY_DEDUP_LOGS=0
        
        # 为每个TP组设置不同的临时目录
        UNIQUE_ID="$$_tp_group_$i"
        export TMPDIR="/tmp/vllm_tp_group_${UNIQUE_ID}"
        mkdir -p "$TMPDIR"
        
        echo "TP组 $i 配置:"
        echo "  GPU列表: $GPU_LIST"
        echo "  临时目录: $TMPDIR"
        echo "  TP大小: $TP_SIZE"
        echo "  数据范围: $START_IDX - $((START_IDX + CURRENT_SAMPLES - 1))"
        
        # 验证GPU可见性
        python3 -c "
import torch
print(f'TP组 $i 可见GPU数量: {torch.cuda.device_count()}')
for j in range(torch.cuda.device_count()):
    print(f'  GPU {j}: {torch.cuda.get_device_name(j)}')
"
        
        # 运行推理
        python vqa_sa_single_tp.py \
            --model_path "$MODEL_PATH" \
            --data_path "$DATA_PATH" \
            --image_dir "$IMAGE_DIR" \
            --total_samples $CURRENT_SAMPLES \
            --start_idx $START_IDX \
            --output_file "$OUTPUT_FILE" \
            --tp_size $TP_SIZE \
            --image_max_pixels $image_max_pixels \
            --image_min_pixels $image_min_pixels \
            2>&1 | tee "$LOG_FILE"
        
        # 清理临时目录
        rm -rf "$TMPDIR" 2>/dev/null || true
        
    ) &
    
    PIDS+=($!)
    
    # 短暂延迟，避免同时初始化冲突
    sleep 5
done

echo ""
echo "所有TP组已启动，等待完成..."
echo "进程ID: ${PIDS[*]}"
echo ""

# 等待所有进程完成
FAILED_GROUPS=()
for ((i=0; i<NUM_TP_GROUPS; i++)); do
    echo "等待TP组 $i (PID: ${PIDS[$i]}) 完成..."
    if wait ${PIDS[$i]}; then
        echo "✅ TP组 $i 完成"
    else
        echo "❌ TP组 $i 失败"
        FAILED_GROUPS+=($i)
    fi
done

echo ""
echo "=== 推理完成，开始汇总结果 ==="

# 检查是否有失败的TP组
if [[ ${#FAILED_GROUPS[@]} -gt 0 ]]; then
    echo "警告: 以下TP组推理失败: ${FAILED_GROUPS[*]}"
fi

# 汇总结果
python3 << EOF
import json
import os
from datetime import datetime

def merge_results():
    output_dir = "$OUTPUT_DIR"
    num_tp_groups = $NUM_TP_GROUPS
    failed_groups = [${FAILED_GROUPS[*]}] if "${FAILED_GROUPS[*]}" else []
    
    all_results = []
    total_success = 0
    total_error = 0
    
    print("开始汇总结果...")
    
    for i in range(num_tp_groups):
        if i in failed_groups:
            print(f"跳过失败的TP组 {i}")
            continue
            
        result_file = os.path.join(output_dir, f"results_tp_group_{i}.json")
        
        if os.path.exists(result_file):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    group_results = json.load(f)
                
                print(f"TP组 {i}: 加载了 {len(group_results)} 个结果")
                all_results.extend(group_results)
                
                # 统计成功和错误数量
                group_success = sum(1 for r in group_results if not r.get('error', False))
                group_error = len(group_results) - group_success
                
                total_success += group_success
                total_error += group_error
                
                print(f"  - 成功: {group_success}, 错误: {group_error}")
                
            except Exception as e:
                print(f"读取TP组 {i}结果文件失败: {e}")
        else:
            print(f"TP组 {i}结果文件不存在: {result_file}")
    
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
        "success_rate": total_success / len(all_results) * 100 if all_results else 0,
        "num_tp_groups": $NUM_TP_GROUPS,
        "tp_size": $TP_SIZE,
        "total_gpus": $TOTAL_GPUS,
        "data_parallel_speedup": f"{$NUM_TP_GROUPS}x",
        "failed_groups": failed_groups
    }
    
    report_file = os.path.join(output_dir, "summary_report.json")
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n=== 汇总完成 ===")
    print(f"总样本数: {len(all_results)}")
    print(f"成功处理: {total_success}")
    print(f"失败数量: {total_error}")
    print(f"成功率: {report['success_rate']:.1f}%")
    print(f"数据并行加速: {$NUM_TP_GROUPS}x")
    print(f"结果保存至: {final_output}")
    print(f"统计报告: {report_file}")

merge_results()
EOF

# 计算总用时和加速比
END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))
HOURS=$((TOTAL_TIME / 3600))
MINUTES=$(((TOTAL_TIME % 3600) / 60))
SECONDS=$((TOTAL_TIME % 60))

# 估算单GPU时间 (假设线性扩展)
ESTIMATED_SINGLE_TIME=$((TOTAL_TIME * NUM_TP_GROUPS))
SPEEDUP_RATIO=$(python3 -c "print(f'{$NUM_TP_GROUPS:.1f}')")

echo ""
echo "=== 混合并行推理完成 ==="
echo "总用时: ${HOURS}小时 ${MINUTES}分钟 ${SECONDS}秒"
echo "配置: $NUM_TP_GROUPS 个TP组 × $TP_SIZE 张GPU = $TOTAL_GPUS 张GPU"
echo "数据并行加速: ${NUM_TP_GROUPS}x"
echo "理论加速比: 相比单TP组约快 ${SPEEDUP_RATIO} 倍"
echo "输出目录: $OUTPUT_DIR"
echo "  - final_results.json: 最终汇总结果"
echo "  - summary_report.json: 统计报告"
echo "  - logs/: 各TP组的日志文件"

# 清理中间文件（可选）
read -p "是否删除中间结果文件? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "清理中间文件..."
    for ((i=0; i<NUM_TP_GROUPS; i++)); do
        rm -f "$OUTPUT_DIR/results_tp_group_${i}.json"
    done
    echo "清理完成"
fi

echo "脚本执行完成！"