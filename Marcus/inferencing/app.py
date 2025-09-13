from langchain_community.llms import VLLM


llm = VLLM(
    model="gpt-oss:20b ",
    trust_remote_code=True,  # mandatory for hf models
    max_new_tokens=128,
    top_k=10,
    top_p=0.95,
    temperature=0.8,
)

print(llm.invoke("What is the capital of France ?"))