.PHONY: upload demo

MODEL=model/qwen2.5-3b-instruct-q4_k_m.gguf
MODEL_URL=https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf

download:
	@if [ ! -f $(MODEL) ]; then \
		mkdir -p ./model; \
		wget -O $(MODEL) $(MODEL_URL); \
	else \
		echo "Model already exists: $(MODEL)"; \
	fi

demo: download
	go run cmd/cli/* --model-file-name=$(MODEL) --max-new-tokens=10 "2+13="

start: download
	go run cmd/service/*

gen: genapi genclient

genapi:
	go run github.com/oapi-codegen/oapi-codegen/v2/cmd/oapi-codegen@latest --config=api/oapi-codegen.yaml  api/openapi/llmgo.spec.yaml

genclient:
	go run github.com/oapi-codegen/oapi-codegen/v2/cmd/oapi-codegen@latest --config=api/oapi-codegen-client.yaml  api/openapi/llmgo.spec.yaml