from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import Gemma3Processor  # 최신 transformers 기준

sft_ckpt = "/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-45315"
base_model = "google/gemma-3-12b-it"  # 네가 원래 쓴 base 모델 이름
save_dir   = "/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-45315-merged"

# 1) SFT 체크포인트에서 모델 로드
model = AutoModelForCausalLM.from_pretrained(
    sft_ckpt,
    torch_dtype="bfloat16",
    trust_remote_code=True,
)

# 2) tokenizer / processor는 base 모델에서 가져오기 (혹은 이미 sft_ckpt에 있으면 거기서)
tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
processor = Gemma3Processor.from_pretrained(base_model)

# 3) 모두 새 디렉토리에 저장
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
processor.save_pretrained(save_dir)

print("Exported SFT model to:", save_dir)