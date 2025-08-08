bash internvl3_38b.sh
bash internvl3_14b.sh
bash qwen_32b.sh
mv ./qwen_32b_results/final_results.json ./final_submit/qwen_32b.json
mv ./internvl3_38b_results/final_results.json ./final_submit/internvl3_38b.json
mv ./internvl3_14b_results/final_results.json ./final_submit/internvl3_14b.json
python fusion.py