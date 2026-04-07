# RAG 项目

一个基于 Python 的检索增强生成（RAG）系统实现。

## 项目简介

本项目实现了一个完整的 RAG 流程，包括文档处理、向量存储、语义检索和答案生成。系统使用开源的中文嵌入模型和向量数据库，结合大语言模型提供智能问答服务。

## 功能特性

- 📄 **文档处理**：自动将文档分割成语义完整的文本块
- 🔍 **语义检索**：基于向量相似度的智能文档检索
- 💾 **向量存储**：使用 ChromaDB 高效存储和查询向量
- 🤖 **智能问答**：基于检索到的上下文生成准确答案
- 🌏 **中文优化**：使用专门针对中文优化的嵌入模型

## 技术栈

- **嵌入模型**: `shibing624/text2vec-base-chinese` - 中文文本嵌入模型
- **向量数据库**: ChromaDB - 轻量级向量数据库
- **大语言模型**: Google GenAI - 答案生成
- **开发环境**: Python 3.11+, Jupyter Notebook

## 安装步骤

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd RAG
```

### 2. 创建虚拟环境

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
```

### 3. 安装依赖

使用 uv（推荐）：
```bash
uv sync
```

或使用 pip：
```bash
pip install -r requirements.txt
```

## 配置

1. 创建 `.env` 文件：
```bash
cp .env.example .env
```

2. 在 `.env` 文件中配置你的 API 密钥：
```env
GOOGLE_API_KEY=your_google_api_key_here
```

## 使用方法

### 1. 准备文档

将你的文档放置在项目目录中，例如 `doc.md`。

### 2. 运行 Jupyter Notebook

```bash
jupyter notebook main.ipynb
```

### 3. 执行以下步骤

#### 步骤 1: 文档分块

```python
from typing import List

def split_into_chunks(doc_file: str) -> List[str]:
    """将文档分割成文本块"""
    with open(doc_file, 'r', encoding='utf-8') as file:
        content = file.read()
    return [chunk for chunk in content.split('\n\n') if chunk.strip()]

chunks = split_into_chunks("doc.md")
```

#### 步骤 2: 创建向量数据库

```python
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# 初始化嵌入模型
embedding_model = SentenceTransformer('shibing624/text2vec-base-chinese')

# 创建向量数据库客户端
chromadb_client = chromadb.Client(Settings())

# 创建集合
chromadb_collection = chromadb_client.create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)

# 添加文档到数据库
chromadb_collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)
```

#### 步骤 3: 检索相关内容

```python
def embed_chunk(text: str) -> list:
    """将文本转换为向量"""
    return embedding_model.encode(text).tolist()

def retrieve(query: str, top_k: int) -> List[str]:
    """检索与查询最相关的文档片段"""
    query_embedding = embed_chunk(query)
    results = chromadb_collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results['documents'][0]

# 使用示例
query = "Vadim 做了什么？"
retrieved_chunks = retrieve(query, top_k=5)

for i, chunk in enumerate(retrieved_chunks):
    print(f"[{i}] {chunk}\n")
```

#### 步骤 4: 生成答案

```python
import google.generativeai as genai
import os

# 配置 API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel('gemini-pro')

# 构建提示词
context = "\n\n".join(retrieved_chunks)
prompt = f"""基于以下上下文信息回答问题：

{context}

问题：{query}

请基于上述内容作答，不要编造信息。"""

# 生成答案
response = model.generate_content(prompt)
print(response.text)
```

## 项目结构

```
RAG/
├── main.ipynb          # 主要的 Jupyter Notebook
├── doc.md             # 示例文档
├── pyproject.toml     # 项目配置文件
├── uv.lock            # 依赖锁定文件
├── .env               # 环境变量配置（需要自行创建）
├── .gitignore         # Git 忽略文件
└── README.md          # 项目说明文档
```

## 注意事项

1. **编码问题**: 读取中文文档时，务必指定 `encoding='utf-8'`
2. **向量维度**: 确保创建数据库和检索时使用同一个嵌入模型，避免维度不匹配
3. **f-string 限制**: 在 f-string 的表达式中不能使用反斜杠
4. **API 密钥**: 请妥善保管你的 API 密钥，不要提交到版本控制系统

## 常见问题

### Q: 如何更换嵌入模型？

A: 修改 `embedding_model` 的初始化代码，例如：
```python
# 使用 BGE 模型
embedding_model = SentenceTransformer('BAAI/bge-large-zh-v1.5')
```

### Q: 如何提高检索效果？

A: 可以尝试以下方法：
- 使用更强的嵌入模型（如 BGE 系列）
- 调整 `top_k` 参数
- 优化文档分块策略
- 使用混合检索（关键词 + 向量）

### Q: 支持哪些文档格式？

A: 目前支持纯文本格式。如需支持 PDF、Word 等格式，需要添加相应的文档解析库。

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 Issue
- 发送邮件至 [ahsagiii@gmai.com]
