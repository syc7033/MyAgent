import os
import time

from openai import OpenAI


MODEL = "deepseek-v4-flash"
BASE_URL = "https://api.deepseek.com"

SYSTEM_PROMPT = (
    "你是一个python领域的专家，你需要给python领域的小白讲解内容，输出格式采用markdown格式，字数控制在300字以内"
)

USER_MESSAGE = (
    "pyproject.toml 和 uv.lock 的区别是什么？"
    "输出内容必须包括：两个文件各自负责什么、两个文件之间是什么关系、哪个通常由开发者修改，哪个通常由工具生成、给出一个误删 uv.lock 的潜在影响"
)


def main():
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError(
            "没有找到 DEEPSEEK_API_KEY，请先从钥匙串加载环境变量。"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": USER_MESSAGE,
        },
    ]

    print("=== 请求信息 ===")
    print(f"模型：{MODEL}")
    print(f"System Prompt：{SYSTEM_PROMPT}")
    print(f"User Message：{USER_MESSAGE}")

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=False,
        max_tokens=600,
        extra_body={
            "thinking": {
                "type": "disabled",
            }
        },
    )

    elapsed_seconds = time.perf_counter() - start_time

    print("\n=== 完整响应 ===")
    print(response.model_dump_json(indent=2))

    print("\n=== 调用耗时 ===")
    print(f"{elapsed_seconds:.2f} 秒")


if __name__ == "__main__":
    main()