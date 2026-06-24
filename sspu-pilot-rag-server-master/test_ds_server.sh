curl -s 10.100.1.97:30642/v1/completions \
            -H "Content-Type: application/json" \
            -d '{"model":"/share/fshare/common/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
                "prompt":"第二工业大学热门专业",
                "temperature":0.0,
                "max_tokens":256,
                "stream":"false"}'