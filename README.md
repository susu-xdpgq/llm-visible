# 看得见的大模型

**👉 在线体验：https://susu-xdpgq.github.io/llm-visible/** （打开就能玩，手机也行）

一个中文的互动网页：大模型怎么读懂你的话、怎么写出回答、怎么学会说话、怎么帮你干活、跑起来要花多少钱。12 个能动手玩的模块，外加一份 54 个词的 AI 术语表。

| 章 | 模块 | 能玩什么 | 用的是真数据吗 |
|---|---|---|---|
| 读 | ① Token（词元） | 输入任意文字，对比 GPT-2 和 GPT-4o 怎么切分、各要多少 token | ✅ 两个模型的真实词表，在浏览器里实时分词 |
| 读 | ② 向量 Embedding | 点地图上的句子，看它和谁最像；"两个苹果""喜欢/不喜欢"揭示向量的长处和弱点 | ✅ bge-base-zh 真实计算的相似度（预先算好） |
| 读 | ③ 注意力 Attention | 点"她"，看注意力落在"小红"上；换成"他吃饱了"，注意力转到"小明" | ⚠️ 注意力权重是示意 |
| 写 | ④ 温度与 Top-p | 拖滑块看候选词概率怎么变，让模型抽 20 次 | ⚠️ 候选词分数是示意；softmax、Top-p、抽样算法是真的 |
| 写 | ⑤ 上下文窗口 | 缩小窗口，"我对花生过敏"被挤出去，模型就推荐了宫保鸡丁 | ✅ token 数用 GPT-4o 词表实时计算；对话内容是示意 |
| 写 | ⑥ 幻觉与 RAG | 同一个问题，不给资料时模型自信地编；先检索资料后答对并标出处 | ✅ 检索相似度真实计算；资料（虚构）和回答文字是示意 |
| 学 | ⑦ 训练 = 梯度下降 | 在浏览器里真的训练一个小神经网络，看损失下降、分界线长出来；学习率拉满看训练崩掉 | ✅ 全部真实计算（手写反向传播） |
| 学 | ⑧ 预训练 → 微调 → RLHF | 同一个问题，看三个阶段的模型分别怎么回答 | ⚠️ 回答是示意 |
| 干活 | ⑨ 工具调用与 Agent | 一步步播放"想 → 调工具 → 看结果 → 回答"的循环，顺带讲 MCP | ⚠️ 流程是示意 |
| 干活 | ⑩ 多模态 | 图片被切成小方块，每块一个 token；可以上传自己的图（只在本地处理） | ✅ 切块计数真实计算（按 ViT 常见规则） |
| 跑起来 | ⑪ 显存与量化 | 选模型大小和精度，算要多少显存、哪些设备放得下；看量化到 2–8 位的误差 | ✅ 公式和量化误差真实计算 |
| 跑起来 | ⑫ 成本与缓存 | 调输入输出量、调用次数、缓存命中率，算每月花多少、缓存省多少 | ✅ 公式真实；单价是示意 |
| 附 | 术语表 | 54 个常见 AI 名词，可搜索、按章筛选，能跳到对应模块 | 文字 |

纯前端，没有后端、不需要 API key，所有计算都在浏览器里完成。

## 本地运行

```bash
python3 -m http.server 8766
```

打开 http://127.0.0.1:8766 。直接双击 `index.html` 也能打开，但浏览器会拦截本地文件加载分词器，① Token 模块要用上面这种方式打开才能用。

## 部署到 GitHub Pages

推到 GitHub 后，在仓库 Settings → Pages 里选 `main` 分支根目录即可，无需构建。

## 重新生成向量数据

向量数据由 `scripts/build-embeddings.mjs` 生成并直接注入 `index.html`，改了句子、资料或问题后重跑：

```bash
npm install
npm run build:data
```

## 第三方文件

| 文件 | 来源 | 许可 |
|---|---|---|
| `vendor/transformers.min.js` | [@huggingface/transformers](https://github.com/huggingface/transformers.js) 3.7.1 | Apache-2.0 |
| `vendor/tokenizers/Xenova/gpt2/` | [Xenova/gpt2](https://huggingface.co/Xenova/gpt2) | MIT |
| `vendor/tokenizers/Xenova/gpt-4o/` | [Xenova/gpt-4o](https://huggingface.co/Xenova/gpt-4o)（o200k 词表） | MIT |
| 向量模型（仅构建时使用） | [Xenova/bge-base-zh-v1.5](https://huggingface.co/Xenova/bge-base-zh-v1.5) | MIT |

## 背景

模拟参加黑客松的作品，参照 OpenAI Build Week 教育赛道的规则：一个人、纯前端。3 分钟演示视频建议只挑 ①、⑤、⑦、⑥ 四个最直观的模块，网页本身是完整版。
